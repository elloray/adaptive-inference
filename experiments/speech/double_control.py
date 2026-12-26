"""Repeat a completed speech energy comparison with two copies of each direct control."""

import argparse
import csv
import itertools
import os
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

from host import environment, exclusive, load, meter, run_guarded, store
from librispeech import split
from protocol import checked_windows, rotated, route, windows
from recheck import digest, require

LABELS = ("reference-A", "manual-A", "dynamic", "reference-B", "manual-B")
CONTROLS = ("reference", "manual")


def orders():
    """Balance each position and each ordered pair of adjacent submissions."""
    result = []
    for i in range(len(LABELS)):
        order = [LABELS[(j + i) % len(LABELS)] for j in (0, 1, 4, 2, 3)]
        result.extend([order, order[::-1]])
    positions = Counter((i, label) for row in result for i, label in enumerate(row))
    edges = Counter(pair for row in result for pair in itertools.pairwise(row))
    require(
        len(positions) == 25 and len(edges) == 20 and set(positions.values()) == set(edges.values()) == {2},
        "unbalanced controls",
    )
    return result


def design(parent):
    table = load(parent / "plan.json")["table"]
    spec = load(parent / "protocol.json")
    previous = load(parent / "audit.json")
    cohort = load(parent / "split.json")
    scores = load(parent / "accuracy.json")
    vectors = load(parent / "numerics.json")
    ref = table["baseline"]
    manual = spec["fixed"]["energy"]
    allowed = {r["route"] for r in table["observations"] if r["correct"]}
    units = sorted({name.split("/")[0] for name in allowed})
    require(
        spec["inputDigest"] == cohort["inputDigest"]
        and spec["plan"] == previous["plan"] == digest(parent / "plan.json")
        and previous["windows"] == 30
        and previous["mismatches"] == 0
        and not scores["failures"]
        and scores["reference"] == spec["baseline"] == ref
        and ref in allowed
        and manual in allowed
        and all(vectors[u]["above"] == 0 and vectors[u]["count"] == cohort["speakers"] for u in units),
        "parent was not qualified",
    )
    clips = cohort["groups"]["evaluation"]
    truth = {r["clip"]: r for r in load(parent / "probe.json")["rows"] if route(r) == ref}
    require(sorted(truth) == sorted(clips) and len(clips) >= 20, "incomplete parent truth")
    manifest = {
        "source": digest(parent / "audit.json"),
        "probe": digest(parent / "probe.json"),
        "input": cohort["inputDigest"],
        "plan": spec["plan"],
        "worker": load(parent / "environment.json")["worker"],
        "labels": orders(),
        "reference": ref,
        "manual": manual,
        "units": units,
    }
    trials = []
    for i, order in enumerate(manifest["labels"]):
        for label in order:
            arm = label.split("-")[0]
            trials.append(
                {
                    "arm": arm,
                    "route": manifest.get(arm),
                    "goal": "energy",
                    "round": i,
                    "clips": rotated(clips, 7 * i),
                    "cycles": 1,
                }
            )
    job = {
        "baseline": ref,
        "plan": "plan.json",
        "minimumWarmups": 12,
        "minimumWarmMS": 450,
        "nativeQualification": True,
        "trials": trials,
    }
    return table, cohort, truth, manifest, job


def comparison(data, arm):
    """Treat the round, rather than each correlated request, as the unit."""
    pairs = []
    for i in range(10):
        current = data[i, "dynamic"]
        left, right = data[i, arm + "-A"], data[i, arm + "-B"]
        avg = {k: (left[k] + right[k]) / 2 for k in ("ms", "mj")}
        pairs.append(
            {
                "round": i,
                "a": left["mj"],
                "b": right["mj"],
                "actual": current["mj"],
                "noise": 100 * abs(left["mj"] - right["mj"]) / avg["mj"],
                "saving": 100 * (1 - current["mj"] / avg["mj"]),
                "latency": 100 * (1 - current["ms"] / avg["ms"]),
            }
        )
    values = [r["saving"] for r in pairs]
    effect = median(values)
    mad = median(abs(v - effect) for v in values)
    noise = median(r["noise"] for r in pairs)
    latency = median(r["latency"] for r in pairs)
    wins = sum(v > 0 for v in values)
    return {
        "pairs": pairs,
        "saving": effect,
        "minimum": min(values),
        "maximum": max(values),
        "latency": latency,
        "noise": noise,
        "mad": mad,
        "wins": wins,
        "clearGain": effect > max(3, mad, noise) and latency >= -3 and wins >= 8,
    }


def audit(args):
    out = args.output
    table, cohort, truth, manifest, job = design(args.release)
    batch = load(out / "evaluation.json")
    require(
        manifest == load(out / "protocol.json")
        and job == load(out / "evaluation-schedule.json")
        and batch["identity"] == table["identity"]
        and batch["planDigest"] == manifest["plan"] == digest(out / "plan.json")
        and load(out / "environment.json")["worker"] == manifest["worker"],
        "control design changed",
    )
    if args.binary:
        subprocess.run([args.binary, "decisions", out / "evaluation.json", out / "plan.json"], check=True)
    data, rows, choices = {}, [], Counter()
    warmed, switches = 0, 0
    eligible = {
        (r["route"], r["request"]["shape"][0])
        for r in table["observations"]
        if r["correct"]
        and r["route"] not in table["failures"]
        and not any(
            x["route"] == r["route"] and x["request"] == r["request"] for x in table.get("rejections", [])
        )
    }
    for i, (window, observation, bad) in enumerate(checked_windows(out, "evaluation", truth)):
        trial = window["trial"]
        round_id, slot = divmod(i, 5)
        label = manifest["labels"][round_id][slot]
        warm, formal = window["warmResults"], window["results"]
        require(
            not bad
            and len(warm) == window["warmup"]
            and [r["clip"] for r in warm]
            == [trial["clips"][j % len(trial["clips"])] for j in range(len(warm))],
            "control output or warmup order changed",
        )
        warmed += len(warm)
        for row in warm + formal:
            clip = row["clip"]
            length = windows(cohort["seconds"][clip])
            require(
                row["ids"] == truth[clip]["ids"]
                and row["tokens"] == truth[clip]["tokens"]
                and (row["route"], length) in eligible,
                "different control tokens or ineligible route",
            )
            if label == "dynamic":
                decision = row["decision"]
                require(
                    decision["route"] == row["route"]
                    and decision["calibrated"]
                    and decision["objective"] == decision["requested"] == "energy"
                    and row["request"] == {"phase": "speech", "shape": [length], "expectedSteps": 0},
                    "control decision changed",
                )
            else:
                require("decision" not in row and row["route"] == trial["route"], "wrong direct control")
        if label == "dynamic":
            choices.update(r["route"] for r in formal)
            switches += sum(r["decision"]["switched"] for r in formal)
        rows.append(dict(round=round_id, position=slot, label=label, **observation))
        data[round_id, label] = observation
    require(len(data) == 50, "missing control window")
    with (out / "windows.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "windows": len(data),
        "warmups": warmed,
        "calls": sum(r["requests"] for r in rows),
        "samples": sum(r["samples"] for r in rows),
        "choices": dict(choices),
        "switches": switches,
        "plan": manifest["plan"],
        "source": manifest["source"],
        "controls": {arm: comparison(data, arm) for arm in CONTROLS},
    }
    store(out / "audit.json", summary)
    for arm, score in summary["controls"].items():
        print(arm, {k: v for k, v in score.items() if k != "pairs"})


def run(args):
    out = args.output
    table, cohort, _, manifest, job = design(args.release)
    audio = args.audio / "manifest.json"
    require(
        split(load(args.previous), load(audio), confirm=True) == cohort
        and digest(args.binary) == manifest["worker"]
        and args.pin == table["identity"]["model"],
        "use the same recordings, model and worker as the original release",
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_bytes((args.release / "plan.json").read_bytes())
    store(out / "protocol.json", manifest)
    store(out / "evaluation-schedule.json", job)
    store(out / "environment.json", dict(environment(), worker=digest(args.binary)))
    env = dict(os.environ, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
    for key in ("USE_OS_COREAI", "USE_LOCAL_COREAI", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    os.chdir(out)
    with meter(out, "evaluation-power"):
        run_guarded(
            out,
            "evaluation",
            [
                args.binary,
                "batch",
                args.model,
                args.pin,
                args.audio,
                audio,
                out / "evaluation.json",
                table["baseline"].split("/")[1],
                ",".join(manifest["units"]),
                out / "evaluation-schedule.json",
            ],
            max_rss=3200,
            max_swap=1200,
            env=env,
        )
    audit(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=lambda s: Path(s).resolve())
    cli.add_argument("--audit", action="store_true")
    for name in ("model", "previous", "audio", "binary", "release"):
        cli.add_argument("--" + name, required=name == "release", type=lambda s: Path(s).resolve())
    cli.add_argument("--pin")
    options = cli.parse_args()
    if options.audit:
        audit(options)
    else:
        if not (options.model and options.pin and options.previous and options.audio and options.binary):
            cli.error("specify model, pin, previous manifest, audio and binary")
        with exclusive():
            run(options)
