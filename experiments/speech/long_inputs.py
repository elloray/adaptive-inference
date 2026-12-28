"""Supplementary coverage experiment with its own qualification gate. Never mix concatenated recordings with natural speech."""

import argparse
import statistics
import subprocess
import wave
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from host import environment, exclusive, load, meter, run_guarded, store
from protocol import checked_windows, fit, partition, qualify, rotated, windows


def build(args):
    """Select solely from duration and split membership. No transcript or previous model output."""
    out = args.output
    target = args.private
    target.mkdir(parents=True, exist_ok=False)
    files = load(args.manifest)
    original = partition(files)
    if original != load(args.parent / "split.json"):
        raise ValueError("use the same source corpus and split")
    keys = sorted(files)
    sessions, groups, manifest = [], {}, {}
    for split in ("calibration", "qualification", "evaluation"):
        candidates = sorted(original["groups"][split])
        # Do not reuse the original long cases as components of the new trials.
        candidates = [i for i in candidates if windows(original["seconds"][i]) <= 2]
        pairs = [p for n in (2, 3) for p in combinations(candidates, n)]
        seconds = {p: sum(original["seconds"][i] for i in p) + 0.2 * (len(p) - 1) for p in pairs}
        used = Counter()
        groups[split] = []
        for desired in [17.2, 20.0, 22.0, 23.2, 24.9, 26.0, 27.1, 28.5]:
            choices = [
                p
                for p in pairs
                if abs(seconds[p] - desired) < 0.4 and windows(seconds[p]) == windows(desired)
            ]
            if not choices:
                raise ValueError("insufficient duration coverage")
            parts = min(
                choices,
                key=lambda p: (
                    max(used[i] for i in p),
                    sum(used[i] for i in p),
                    abs(seconds[p] - desired),
                    p,
                ),
            )
            used.update(parts)
            index = len(sessions)
            filename = f"joined-{index:02}.wav"
            pcm = []
            for item in parts:
                basename = keys[item]
                path = args.audio / basename
                if (
                    Path(basename).name != basename
                    or path.is_symlink()
                    or sha256(path.read_bytes()).hexdigest() != files[basename]["sha256"]
                ):
                    raise ValueError("invalid input")
                with wave.open(str(path), "rb") as wav:
                    if wav.getparams()[:3] != (1, 2, 16000):
                        raise ValueError("mono PCM16 expected")
                    pcm.append(wav.readframes(wav.getnframes()))
            data = bytes(6400).join(pcm)
            dest = target / filename
            with wave.open(str(dest), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                w.writeframes(data)
            duration = len(data) / 32000
            manifest[filename] = {"seconds": duration, "sha256": sha256(dest.read_bytes()).hexdigest()}
            sessions.append(
                {
                    "clip": index,
                    "split": split,
                    "parts": list(parts),
                    "seconds": duration,
                    "bucket": windows(duration),
                }
            )
            groups[split].append(index)
    store(out / "joined.json", manifest)
    store(
        out / "split.json",
        {
            "groups": groups,
            "sessions": sessions,
            "seconds": [s["seconds"] for s in sessions],
            "sourceDigest": original["inputDigest"],
            "pauseMS": 200,
        },
    )
    print("New concatenated input counts", {k: len(v) for k, v in groups.items()})


def trials(split, baseline, manual, phase, eligible=None):
    trials = []
    if phase == "extension":
        batches = [
            [i for i in split["groups"]["calibration"] if windows(split["seconds"][i]) == b] for b in (3, 4)
        ]
        arms = [("fit", name, "performance") for name in eligible]
        plan = None
    else:
        batches = [split["groups"]["evaluation"]]
        plan = "plan.json"
        arms = [
            (
                arm,
                baseline if arm == "reference" else manual[goal] if arm in ("manual", "fixed") else None,
                goal,
            )
            for goal in ("performance", "energy")
            for arm in ("reference", "manual", "fixed", "frozen", "dynamic")
        ]
    for r in range(3):
        for j, ids in enumerate(rotated(batches, r)):
            for arm, name, goal in rotated(arms, r * 3 + j):
                trials.append(
                    {
                        "arm": arm,
                        "route": name,
                        "goal": goal,
                        "round": r,
                        "clips": rotated(ids, r),
                        "cycles": 1,
                    }
                )
    return {
        "baseline": baseline,
        "plan": plan,
        "trials": trials,
        "minimumWarmups": 12,
        "minimumWarmMS": 450,
    }


def worker(args, name, config=None):
    out = args.output
    store(out / f"{name}-environment.json", environment())
    command = [
        args.binary,
        "batch" if config else "probe",
        args.model,
        args.pin,
        args.private,
        out / "joined.json",
        out / f"{name}.json",
        args.decoder,
        "cpu,gpu,system",
    ]
    print("Begin", name, flush=True)
    if config is None:
        run_guarded(out, name, command, max_rss=3200, max_swap=1200)
    else:
        path = out / f"{name}-schedule.json"
        store(path, config)
        command.append(path)
        with meter(out, name + "-power"):
            run_guarded(out, name, command, max_rss=3200, max_swap=1200)


def data(out, original, baseline):
    split = load(out / "split.json")
    probe = load(out / "probe.json")
    if probe["model"] != original["identity"]["model"] or load(out / "probe-guard.json")["rc"] != 0:
        raise ValueError("bad probe")
    eligible, failures, reference = qualify(probe, split, baseline, expected_routes=6)
    if baseline not in eligible or len(eligible) < 2:
        raise ValueError("no eligible comparison")
    return split, eligible, failures, reference


def extend(args, base, split, failures, reference):
    out = args.output
    if load(out / "training.json")["identity"] != base["identity"]:
        raise ValueError("environment changed")
    fit(out, split, base["baseline"], failures, reference)
    # A numerical rejection in this independent length study must never
    # create an observation for that route and these shapes. Existing shorter
    # classes remain tied to their own separately qualified evidence.
    extension = load(out / "observations.json")
    verified = [r for r in extension["observations"] if r["route"] not in extension["failures"]]
    if {r["request"]["shape"][0] for r in verified} != {3, 4}:
        raise ValueError("long shape coverage incomplete")
    store(out / "combined.json", {**base, "observations": base["observations"] + verified})
    with (out / "fit.log").open("xb") as f:
        subprocess.run(
            [args.binary, "fit", out / "combined.json", out / "plan.json"], check=True, stdout=f, stderr=f
        )


def main(args):
    import os

    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    os.chdir(out)
    info = environment()
    base = load(args.parent / "observations.json")
    fixed = load(args.parent / "fixed.json")["choices"]
    baseline = base["baseline"]
    if args.pin != base["identity"]["model"] or args.decoder != baseline.split("/")[1]:
        raise ValueError("model or decoder changed")
    if args.phase in ("all", "inputs"):
        build(args)
        store(
            out / "protocol.json",
            {
                "environment": info,
                "baseline": baseline,
                "manual": fixed,
                "parent": sha256((args.parent / "plan.json").read_bytes()).hexdigest(),
                "description": "long inputs, recalibrate all eligible parent routes, independent fixed comparator",
            },
        )
        if args.phase == "inputs":
            return
    if args.phase in ("all", "probe"):
        worker(args, "probe")
        if args.phase == "probe":
            return
    split, eligible, failures, reference = data(out, base, baseline)
    if args.phase in ("all", "extension"):
        store(
            out / "qualification.json", {"baseline": baseline, "eligible": eligible, "failures": failures}
        )
        worker(args, "training", trials(split, baseline, None, "extension", eligible))
        extend(args, base, split, failures, reference)
        print((out / "fit.log").read_text(), flush=True)
        if args.phase == "extension":
            return
    fixed = load(out / "fixed.json")["choices"]
    if args.phase in ("all", "evaluation"):
        worker(args, "evaluation", trials(split, baseline, fixed, "evaluation"))
    run = load(out / "evaluation.json")
    if (
        run["planDigest"] != sha256((out / "plan.json").read_bytes()).hexdigest()
        or run["identity"] != base["identity"]
    ):
        raise ValueError("different plan, machine or model")
    metrics = []
    for win, metric, bad in checked_windows(out, "evaluation", reference):
        t = win["trial"]
        if bad:
            raise ValueError(f"independent output mismatch on {bad}")
        calibrated = sum(r.get("decision", {}).get("calibrated", False) for r in win["results"])
        if t["arm"] in ("frozen", "dynamic") and calibrated != len(win["results"]):
            raise ValueError("coverage incomplete")
        metrics.append(
            dict(
                arm=t["arm"],
                goal=t["goal"],
                round=t["round"],
                **metric,
                routes=Counter(r["route"] for r in win["results"]),
                calibrated=calibrated,
            )
        )
    store(out / "joined-metrics.json", metrics)
    for goal in ["performance", "energy"]:
        for arm in ["reference", "manual", "fixed", "frozen", "dynamic"]:
            rows = [r for r in metrics if r["goal"] == goal and r["arm"] == arm]
            print(goal, arm, *[round(statistics.median(r[k] for r in rows), 3) for k in ("ms", "mj")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["all", "inputs", "probe", "extension", "evaluation", "audit"])
    for key in ["binary", "audio", "model", "manifest", "output", "private", "parent"]:
        cli.add_argument("--" + key, required=True, type=lambda s: Path(s).resolve())
    cli.add_argument("--pin", required=True)
    cli.add_argument("--decoder", default="ane")
    args = cli.parse_args()
    with exclusive():
        main(args)
