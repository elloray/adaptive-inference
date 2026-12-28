"""Time complete recurrent requests through the Swift controller and re-audit them offline."""

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median

from speech.host import (
    Meter,
    environment,
    exclusive,
    load,
    measured,
    meter,
    run_guarded,
    store,
)

SEEDS = {"training": [2901, 2902], "evaluation": [3901, 3902]}
STEPS = (1, 16)
GOALS = {"performance": "ms", "energy": "mj"}
MODES = ("frozen", "dynamic")
# Fixed confirmation protocol. New seeds and longer, balanced windows.
CONFIRM = {"training": [5201, 5202], "evaluation": [6301, 6302]}


def seeds(spec):
    return CONFIRM if spec.get("confirmation") else SEEDS


def rounds(spec):
    return 5 if spec.get("confirmation") else 3


def minimum_ms(spec):
    return 6000 if spec.get("confirmation") else 2000


PROGRAMS = {"full", "explicit", "gated", "slice", "shift", "reduce", "prefix", "pages"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(candidate):
    return candidate["kind"] + "/" + candidate["unit"]


def rotate(items, shift):
    shift %= len(items)
    return items[shift:] + items[:shift]


def enroll(records, length, baseline, confirmation=False):
    by_variant = defaultdict(list)
    for row in records:
        name, unit = row["kind"], row["device"]
        require(
            row["length"] == length
            and name in PROGRAMS
            and unit in {"gpu", "ane"}
            and (name != "slice" or unit == "gpu"),
            "invalid recurrent variant",
        )
        by_variant[name, unit].append(row)
    variants, failures = [], {}
    for (name, unit), attempts in sorted(by_variant.items()):
        asset = attempts[0]["asset"]
        if not all(
            r["status"] == "passed"
            and r["asset"] == asset
            and r["checks"] >= 38
            and r["exitCode"] == 0
            and 0 <= r["worst"] < 0.005
            for r in attempts
        ):
            failures[name + "/" + unit] = [r["status"] for r in attempts]
            continue
        variants.append({"kind": name, "unit": unit, "digest": asset})
    require(
        baseline in map(key, variants) and {v["unit"] for v in variants} == {"ane", "gpu"},
        "missing reference or device",
    )
    protocol = {"variants": variants, "excluded": failures, "length": length, "baseline": baseline}
    if confirmation:
        protocol["confirmation"] = True
    return protocol


def schedule(spec, phase):
    trials = []
    batch = seeds(spec)[phase]
    arms = [{"arm": "fixed", "goal": "performance", "route": key(v)} for v in spec["variants"]]
    if phase == "evaluation":
        arms += [{"arm": mode, "goal": goal} for goal in GOALS for mode in MODES]
    for r in range(rounds(spec)):
        for i, steps in enumerate(rotate(list(STEPS), r)):
            for arm in rotate(arms, r * max(1, len(arms) // rounds(spec)) + i):
                trials.append(dict(**arm, steps=steps, round=r, clips=rotate(batch, r)))
    job = {
        "length": spec["length"],
        "variants": spec["variants"],
        "baseline": spec["baseline"],
        "seeds": batch,
        "trials": trials,
    }
    if spec.get("confirmation"):
        job["minimumMS"] = minimum_ms(spec)
    return job


def summarize_series(values):
    return {"min": min(values), "median": median(values), "max": max(values)}


def measurement(out, spec, phase, costs=None):
    batch = load(out / (phase + ".json"))
    job = schedule(spec, phase)
    routes = [key(v) for v in spec["variants"]]
    require(job == load(out / (phase + "-job.json")), "changed protocol")
    require([w["trial"] for w in batch["windows"]] == job["trials"], "incomplete worker")
    require(
        sorted(batch["loading"]) == routes == [x["id"] for x in batch["identity"]["routes"]],
        "unexpected participants",
    )
    require(
        [(r["route"], r["seed"]) for r in batch["validation"]]
        == [(name, seed) for name in routes for seed in seeds(spec)[phase]],
        "missing preflight",
    )
    for row in batch["validation"]:
        require(len(row["errors"]) == 17 and all(0 <= v < 0.005 for v in row["errors"]), "bad step")
    worst = max(v for row in batch["validation"] for v in row["errors"])
    if phase == "evaluation":
        require(batch.get("planDigest") == digest(out / "plan.json"), "plan was not reloaded")
    else:
        require("planDigest" not in batch, "unexpected measurements")
    last = 0
    readings = Meter(out / (phase + "-power.jsonl"))
    records = []
    for w in batch["windows"]:
        trial = w["trial"]
        steps = trial["steps"]
        values = measured(dict(w, trial=dict(trial, cycles=w["cycles"])), readings)
        require(w["start"] > last and w["ms"] >= minimum_ms(spec), "overlapping or short windows")
        last = w["end"]
        rows = w["results"]
        counts = Counter()
        for r in rows:
            require(
                0 <= r["relativeL2"] < 0.005
                and len(r["decodeMS"]) == steps
                and r["prefillMS"] > 0
                and all(v > 0 for v in r["decodeMS"]),
                "bad output or phase",
            )
            d = r["decision"]
            name = d["route"]
            counts[name] += 1
            if trial["arm"] == "fixed":
                require(name == trial["route"] and not d["calibrated"], "forced route changed")
            else:
                require(
                    d["calibrated"]
                    and d["objective"] == d["requested"] == trial["goal"]
                    and name in routes,
                    "automatic fallback",
                )
                for k in ("ms", "mj"):
                    require(
                        math.isclose(d["estimated" + k.upper()], costs[steps, name][k], rel_tol=1e-8),
                        "decision disagrees with plan",
                    )
        mean_first = fmean(r["decodeMS"][0] for r in rows)
        mean_prefill = fmean(r["prefillMS"] for r in rows)
        worst = max(worst, max(r["relativeL2"] for r in rows))
        records.append(
            dict(
                phase=phase,
                steps=steps,
                round=trial["round"],
                arm=trial["arm"],
                goal=trial["goal"],
                route=trial.get("route", ""),
                choices=json.dumps(counts, sort_keys=True),
                start=w["start"],
                end=w["end"],
                warmups=w["warmup"],
                warmMS=w["warmMS"],
                firstMS=mean_first,
                prefillMS=mean_prefill,
                decodeMS=fmean(sum(r["decodeMS"]) for r in rows),
                estimateMS=mean_prefill + steps * mean_first,
                **values,
            )
        )
    return records, batch["identity"], worst


def training(out, spec):
    rows, identity, worst = measurement(out, spec, "training")
    observations = []
    series = defaultdict(list)
    for r in rows:
        n, steps = r["round"], r["steps"]
        sequence = sha256(
            json.dumps([spec["length"], steps, n, rotate(seeds(spec)["training"], n)]).encode()
        ).hexdigest()
        observations.append(
            {
                "route": r["route"],
                "request": {"phase": "layer", "shape": [spec["length"]], "expectedSteps": steps},
                "round": n,
                "sequence": sequence,
                "ms": r["ms"],
                "mj": r["mj"],
                "samples": r["samples"],
                "correct": True,
                "loadMS": 0,
                "requestCount": r["requests"],
                "timing": {k: r[k] for k in ("start", "end", "warmups", "warmMS")},
            }
        )
        series[steps, r["route"]].append(r)
    table = {
        "identity": identity,
        "baseline": spec["baseline"],
        "observations": observations,
        "failures": {},
        "rounds": rounds(spec),
    }
    costs = {
        k: {field: median(v[field] for v in values) for field in GOALS.values()}
        for k, values in series.items()
    }
    return table, costs, rows, worst


def audit(out):
    spec = load(out / "protocol.json")
    records = [json.loads(r) for r in (out / "isolated.jsonl").read_text().splitlines()]
    require(
        enroll(records, spec["length"], spec["baseline"], spec.get("confirmation", False)) == spec,
        "invalid screening",
    )
    table, costs, rows, worst = training(out, spec)
    require(table == load(out / "observations.json") == load(out / "plan.json")["table"], "altered plan")
    evaluation, identity, error = measurement(out, spec, "evaluation", costs)
    require(
        identity == table["identity"] and rows[-1]["end"] < evaluation[0]["start"], "incompatible phases"
    )
    with (out / "windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows + evaluation)
    by_group = defaultdict(list)
    for row in evaluation:
        label = row["route"] or row["arm"] + "/" + row["goal"]
        by_group[row["steps"], label].append(row)
    for group in by_group.values():
        require([v["round"] for v in group] == list(range(rounds(spec))), "unpaired rounds")
    results = []
    for (steps, label), group in by_group.items():
        choices = Counter()
        for row in group:
            choices.update(json.loads(row["choices"]))
        view = {
            k: summarize_series([v[k] for v in group])
            for k in (
                "ms",
                "mj",
                "p95",
                "chip",
                "cpu",
                "ane",
                "gpu",
                "prefillMS",
                "firstMS",
                "decodeMS",
                "estimateMS",
                "throughput",
            )
        }
        gains, forced = {}, {}
        comparators = {spec["baseline"]}
        for goal, field in GOALS.items():
            for unit in ("gpu", "ane"):
                best = min(
                    (name for n, name in costs if n == steps and name.endswith("/" + unit)),
                    key=lambda name: costs[steps, name][field],
                )
                forced[goal + "/" + unit] = best
                comparators.add(best)
        for name in sorted(comparators):
            control = by_group[steps, name]
            gains[name] = {
                k: summarize_series([100 * (1 - a[k] / b[k]) for a, b in zip(group, control)])
                for k in ("ms", "mj")
            }
        results.append(
            dict(label=label, steps=steps, choices=dict(choices), forced=forced, gains=gains, **view)
        )
    result = {
        "length": spec["length"],
        "baseline": spec["baseline"],
        "windows": len(rows) + len(evaluation),
        "samples": sum(r["samples"] for r in rows + evaluation),
        "plan": digest(out / "plan.json"),
        "calls": sum(r["requests"] for r in rows + evaluation),
        "relativeL2": max(worst, error),
        "perStepChecks": len(spec["variants"]) * sum(map(len, seeds(spec).values())) * 17,
        "groups": sorted(results, key=lambda g: (g["steps"], g["label"])),
    }
    store(out / "audit.json", result)
    print({k: v for k, v in result.items() if k != "groups"})
    for g in result["groups"]:
        if g["label"].startswith("dynamic/"):
            print(
                g["steps"],
                g["label"],
                g["choices"],
                g["ms"]["median"],
                g["mj"]["median"],
                g["gains"][spec["baseline"]],
            )


def validate_contention(out):
    status = load(out / "contention-guard.json")
    data = load(out / "contention.json")
    rows = data["results"]
    require(status["rc"] == 0 and not status["reason"] and data["enforced"], "explicit budget failed")
    require(len(rows) == 7 and all(0 <= r["worst"] < 0.005 for r in rows), "incomplete contention check")
    require([r["reserved"] for r in rows] == [0, data["budget"], 0, 0, 0, 0, 0], "state leak")
    require(data["slots"][rows[1]["route"]] == 0, "unfunded state")
    if data["slots"][rows[0]["route"]]:
        require(
            rows[0]["route"] in rows[1]["declined"] and rows[-1]["route"] == rows[0]["route"],
            "no re-admission",
        )
    print("Competing session bytes", data["budget"], "observed", [r["route"] for r in rows])


def run_contention(args):
    out = args.output
    require(all([args.study, args.assets, args.binary, args.work]), "missing contention inputs")
    out.mkdir(exist_ok=False, parents=True)
    job = args.study / "evaluation-job.json"
    plan = args.study / "plan.json"
    require(digest(plan) == load(args.study / "audit.json")["plan"], "plan changed")
    env = dict(os.environ, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
    for k in ("USE_OS_COREAI", "USE_LOCAL_COREAI", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    run_guarded(
        out,
        "contention",
        [args.binary, "contention", args.assets, args.work, job, out / "contention.json", plan],
        env=env,
    )
    require(digest(plan) == load(out / "contention.json")["plan"], "study changed")
    validate_contention(out)


def run(args):
    from fixtures import asset_hash
    from oracles import reference

    out, work = args.output, args.work
    require(1 <= args.length <= 4096, "invalid length")
    out.mkdir(exist_ok=False, parents=True)
    work.mkdir(exist_ok=False, parents=True)
    store(out / "environment.json", environment())
    records = [json.loads(line) for path in args.attempts for line in path.read_text().splitlines()]
    spec = enroll(records, args.length, args.baseline, args.confirmation)
    for candidate in spec["variants"]:
        asset = args.assets / (candidate["kind"] + ".aimodel")
        require(asset_hash(asset) == candidate["digest"], "changed asset")
    (out / "isolated.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    store(out / "protocol.json", spec)
    env = dict(os.environ, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
    for k in ("USE_OS_COREAI", "USE_LOCAL_COREAI", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    for phase in seeds(spec):
        for seed in seeds(spec)[phase]:
            x = reference.inputs(args.length + 16, seed)
            (work / f"s{seed}-x.f16").write_bytes(x.tobytes())
            (work / f"s{seed}-y.f32").write_bytes(reference.forward(x, causal=True).tobytes())
        job = schedule(spec, phase)
        if args.probe:
            job["trials"] = []
        path = out / (phase + "-job.json")
        store(path, job)
        cmd = [args.binary, args.assets, work, path, out / (phase + ".json")]
        if phase == "evaluation":
            cmd.append(out / "plan.json")
        if args.probe:
            run_guarded(out, phase, cmd, env=env)
            result = load(out / (phase + ".json"))
            print("all steps", max(max(row["errors"]) for row in result["validation"]))
            return
        with meter(out, phase + "-power"):
            run_guarded(out, phase, cmd, env=env)
        if phase == "training":
            table, _, _, _ = training(out, spec)
            store(out / "observations.json", table)
            run_guarded(
                out,
                "fit",
                [args.cli, "plan", out / "observations.json", "--save", out / "plan.json"],
                env=env,
            )
    audit(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=lambda s: Path(s).resolve())
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--probe", action="store_true")
    cli.add_argument("--confirmation", action="store_true", help="new seeds, 5 rotations and 6 s windows")
    cli.add_argument("--study", type=Path, help="run a session-budget check using an already audited study")
    for field in ("assets", "work", "binary", "cli"):
        cli.add_argument("--" + field, type=lambda s: Path(s).resolve())
    cli.add_argument("--length", type=int, default=2048)
    cli.add_argument("--attempts", type=Path, nargs="+")
    cli.add_argument("--baseline", default="full/gpu")
    args = cli.parse_args()
    if args.audit:
        if (args.output / "contention.json").is_file():
            validate_contention(args.output)
        else:
            audit(args.output)
    elif args.study:
        with exclusive():
            run_contention(args)
    else:
        if not all([args.binary, args.cli, args.work, args.assets, args.attempts]):
            cli.error("specify --binary --cli --work --assets --attempts")
        with exclusive():
            run(args)
