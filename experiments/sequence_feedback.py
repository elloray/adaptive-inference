"""Compare frozen and window-level energy feedback with two independently fitted plans."""

import argparse
import csv
import math
import os
import subprocess
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from statistics import median

from sequence import (
    STEPS,
    Meter,
    digest,
    environment,
    exclusive,
    load,
    measured,
    meter,
    require,
    rotate,
    run_guarded,
    store,
    summarize_series,
)

# Both controllers see the same inputs. Neither controller sees the meter
# samples for the other arm. Each arm gets twelve sequential observations.
SEEDS = [7401, 7402]
CONTROL_SEEDS = [8501, 8502]
SHARED_SEEDS = [9601, 9602]
ROUNDS = 12
MINIMUM_MS = 5000


def order(idx, steps, r, control, shared=False):
    if shared:
        # Each submitted position and ordered adjacency repeats three times.
        names = ("frozen", "live", "repeat", "shared")
        return [names[(k + r + 2 * idx + (steps == 16)) % 4] for k in (0, 1, 3, 2)]
    if not control:
        return rotate(["frozen", "live"], r % 2)
    orders = list(permutations(("frozen", "repeat", "live")))
    return orders[(r + 2 * idx + (steps == 16)) % len(orders)]


def schedule(first, second, *, control=False, shared=False):
    require(second == dict(first, confirmation=True), "unmatched study enrollment")
    pairs = [(idx, steps) for idx in (0, 1) for steps in STEPS]
    seeds = SHARED_SEEDS if shared else CONTROL_SEEDS if control else SEEDS
    trials = []
    for r in range(ROUNDS):
        for idx, steps in rotate(pairs, r % 4):
            for arm in order(idx, steps, r, control, shared):
                trials.append(
                    {
                        # Two physically identical frozen submissions. Only the
                        # offline reader knows which serves as the repeat.
                        "arm": "frozen" if arm == "repeat" else arm,
                        "source": idx,
                        "steps": steps,
                        "goal": "energy",
                        "round": r,
                        "clips": rotate(seeds, r % 2),
                    }
                )
    return {
        "length": first["length"],
        "baseline": first["baseline"],
        "variants": first["variants"],
        "seeds": seeds,
        "minimumMS": MINIMUM_MS,
        "trials": trials,
    }


def enrollment(args):
    parents = (args.first, args.second)
    expected = schedule(
        *(load(p / "protocol.json") for p in parents), control=args.control, shared=args.shared
    )
    keys = [digest(p / "plan.json") for p in parents]
    require(
        keys == [load(p / "audit.json")["plan"] for p in parents] and keys[0] != keys[1], "replaced plan"
    )
    seen = set()
    for parent in parents:
        for phase in ("training", "evaluation"):
            seen.update(load(parent / (phase + "-job.json"))["seeds"])
    if args.control or args.shared:
        seen.update(SEEDS)
    if args.shared:
        seen.update(CONTROL_SEEDS)
    require(seen.isdisjoint(expected["seeds"]), "not an independent run")
    identities = [load(p / "plan.json")["table"]["identity"] for p in parents]
    require(identities[0] == identities[1], "inconsistent execution contract")
    return expected, keys, identities[0]


def replay(args):
    subprocess.run(
        [
            args.binary,
            "replay",
            args.output / "result.json",
            args.first / "plan.json",
            args.second / "plan.json",
        ],
        check=True,
    )


def compare_repeats(first, second, live):
    require(
        len(second) == ROUNDS
        and all(r["route"] == first[0]["route"] and not r["switched"] for r in second),
        "different duplicate route",
    )
    pairs = []
    for a, b, y in zip(first, second, live, strict=True):
        require(a["round"] == b["round"] == y["round"], "unmatched control rounds")
        base = (a["mj"] + b["mj"]) / 2
        pairs.append(
            {
                "a": a["mj"],
                "b": b["mj"],
                "live": y["mj"],
                "round": a["round"],
                "route": y["route"],
                "gap": 100 * abs(a["mj"] - b["mj"]) / base,
                "saving": 100 * (1 - y["mj"] / base),
                "latency": 100 * (1 - 2 * y["ms"] / (a["ms"] + b["ms"])),
            }
        )
    m = median(r["saving"] for r in pairs)
    spread = median(abs(r["saving"] - m) for r in pairs)
    noise = median(r["gap"] for r in pairs)
    latency = median(r["latency"] for r in pairs)
    wins = sum(r["saving"] > 0 for r in pairs)
    changed = any(r["route"] != first[0]["route"] for r in pairs)
    return {
        "pairs": pairs,
        "changed": changed,
        "wins": wins,
        "noise": noise,
        "mad": spread,
        "saving": m,
        "latency": latency,
        "clearGain": changed and wins >= 10 and m > max(3, noise, spread) and latency >= -3,
    }


def compare_shared(first, second, live, filtered):
    """Test the additional safeguard, retaining both raw and frozen comparisons."""
    require(
        len(filtered) == ROUNDS and filtered[0]["route"] == first[0]["route"],
        "invalid shared start",
    )
    reference = compare_repeats(first, second, filtered)
    pairs = []
    for current, candidate in zip(live, filtered, strict=True):
        require(current["round"] == candidate["round"], "unmatched guard round")
        pairs.append(
            {
                "round": current["round"],
                "current": current["route"],
                "candidate": candidate["route"],
                "feedback": candidate["update"],
                "saving": 100 * (1 - candidate["mj"] / current["mj"]),
                "latency": 100 * (1 - candidate["ms"] / current["ms"]),
            }
        )
    effect = median(x["saving"] for x in pairs)
    latency = median(x["latency"] for x in pairs)
    scatter = median(abs(x["saving"] - effect) for x in pairs)
    different = sum(x["current"] != x["candidate"] for x in pairs)
    wins = sum(x["saving"] > 0 for x in pairs)
    return {
        "pairs": pairs,
        "vsFrozen": reference,
        "saving": effect,
        "latency": latency,
        "mad": scatter,
        "wins": wins,
        "different": different,
        "updates": dict(Counter(x["feedback"] for x in pairs)),
        "switches": sum(r["switched"] for r in filtered),
        "clearGain": different > 0
        and wins >= 10
        and effect > max(3, scatter, reference["noise"])
        and latency >= -3,
    }


def audit(args):
    out = args.output
    spec, plans, identity = enrollment(args)
    require(spec == load(out / "job.json"), "feedback protocol changed")
    result = load(out / "result.json")
    guard = load(out / "feedback-guard.json")
    require(
        result["identity"] == identity and guard["rc"] == 0 and not guard["reason"], "failed experiment"
    )
    routes = sorted(r["id"] for r in identity["routes"])
    require(
        [(r["route"], r["seed"]) for r in result["validation"]]
        == [(r, k) for r in routes for k in spec["seeds"]],
        "missing preflight",
    )
    for row in result["validation"]:
        require(len(row["errors"]) == 17 and all(0 <= v < 0.005 for v in row["errors"]), "bad step")
    worst = max(v for r in result["validation"] for v in r["errors"])
    previous = {}
    last = 0
    trace = []
    supply = set()
    groups = defaultdict(list)
    samples = Meter(out / "power.jsonl")
    for index, (trial, w) in enumerate(zip(spec["trials"], result["windows"], strict=True)):
        steps, idx, arm = trial["steps"], trial["source"], trial["arm"]
        if args.control or args.shared:
            labels = order(idx, steps, trial["round"], args.control, args.shared)
            arm = labels[index % len(labels)]
        require(trial == w["trial"] and w["start"] > last and w["ms"] >= MINIMUM_MS, "changed trial")
        last = w["end"]
        m = measured(dict(w, trial=dict(trial, cycles=w["cycles"])), samples)
        observed = w["observation"]
        require(
            m["samples"] == observed["samples"]
            and math.isclose(observed["meanWatts"], m["chip"], rel_tol=1e-8)
            and all(math.isclose(m[k], observed[k], rel_tol=1e-8) for k in ("ms", "mj")),
            "native online sample differs from raw log",
        )
        choice = observed["choice"]
        d = choice["decision"]
        name = d["route"]
        resources = choice["resources"]
        supply.add((resources["powerSource"], resources["lowPower"]))
        group = (idx, steps, arm)
        require(
            choice["plan"] == plans[idx]
            and choice["live"] == (arm in ("live", "shared"))
            and choice.get("shared", False) == (arm == "shared")
            and choice["request"] == {"phase": "layer", "shape": [spec["length"]], "expectedSteps": steps}
            and d["calibrated"]
            and d["objective"] == d["requested"] == "energy"
            and name in routes
            and d["switched"] == (previous.get(group, name) != name),
            "incorrect choice trace",
        )
        previous[group] = name
        for row in w["results"]:
            require(
                0 <= row["relativeL2"] < 0.005
                and len(row["decodeMS"]) == steps
                and row["prefillMS"] > 0
                and all(v > 0 for v in row["decodeMS"])
                and row["decision"]["route"] == name
                and not row["decision"]["calibrated"],
                "mixed arms or wrong output",
            )
            worst = max(worst, row["relativeL2"])
        entry = dict(
            m,
            source=idx,
            steps=steps,
            arm=arm,
            round=trial["round"],
            route=name,
            switched=d["switched"],
            reason=d["reason"],
            estimate=d["estimatedMJ"],
            warmup=w["warmup"],
        )
        if args.shared:
            entry["update"] = observed.get("update", "")
            if arm == "shared":
                require(entry["update"] in ("observed", "uncorroborated"), "invalid shared reading")
                if entry["update"] == "uncorroborated":
                    require(
                        m["ms"] <= d["estimatedMS"] * 1.12 and m["mj"] > d["estimatedMJ"] * 1.12,
                        "shared reading does not meet the filter",
                    )
            else:
                require(not entry["update"], "unexpected filter")
        trace.append(entry)
        groups[group].append(entry)
    require(len(supply) == 1, "power conditions changed")
    with (out / "windows.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=trace[0].keys())
        writer.writeheader()
        writer.writerows(trace)
    comparisons = []
    for idx in (0, 1):
        for steps in STEPS:
            a, b = (groups[idx, steps, arm] for arm in ("frozen", "live"))
            require(
                len(a) == len(b) == ROUNDS
                and len({r["route"] for r in a}) == 1
                and a[0]["route"] == b[0]["route"],
                "unmatched initial conditions",
            )
            arms = {}
            for arm, values in (("frozen", a), ("live", b)):
                arms[arm] = {
                    "counts": dict(Counter(r["route"] for r in values)),
                    "reasons": dict(Counter(r["reason"] for r in values)),
                    "switches": sum(r["switched"] for r in values),
                    **{k: summarize_series([r[k] for r in values]) for k in ("ms", "mj", "p95", "chip")},
                }
            paired = {k: [100 * (1 - y[k] / x[k]) for x, y in zip(a, b)] for k in ("ms", "mj")}
            m = median(paired["mj"])
            comparisons.append(
                {
                    "source": idx,
                    "steps": steps,
                    "initial": a[0]["route"],
                    **arms,
                    "wins": sum(x > 0 for x in paired["mj"]),
                    "mad": median(abs(x - m) for x in paired["mj"]),
                    "gains": {k: summarize_series(v) for k, v in paired.items()},
                }
            )
            if args.control or args.shared:
                repeats = groups[idx, steps, "repeat"]
                comparisons[-1]["repeat"] = compare_repeats(a, repeats, b)
                if args.shared:
                    comparisons[-1]["shared"] = compare_shared(a, repeats, b, groups[idx, steps, "shared"])
    summary = {
        "plans": plans,
        "relativeL2": worst,
        "length": spec["length"],
        "pairedRounds": ROUNDS,
        "windows": len(trace),
        "preflight": 17 * len(result["validation"]),
        "comparisons": comparisons,
        "supply": list(next(iter(supply))),
        **{f: sum(r[f] for r in trace) for f in ("requests", "samples", "warmup")},
    }
    if args.binary:
        replay(args)
    store(out / "audit.json", summary)
    print(
        "Validated", summary["windows"], "online windows,", summary["samples"], "samples, worst L2", worst
    )
    for row in comparisons:
        print(
            row["source"],
            row["steps"],
            row["live"]["counts"],
            row["live"]["switches"],
            "switches",
            round(row["gains"]["mj"]["median"], 3),
            "% median energy reduction",
        )


def run(args):
    from fixtures import asset_hash
    from oracles import reference

    out, work = args.output, args.work
    spec, _, _ = enrollment(args)
    out.mkdir(exist_ok=False, parents=True)
    work.mkdir(exist_ok=False, parents=True)
    for candidate in spec["variants"]:
        asset = args.assets / (candidate["kind"] + ".aimodel")
        require(asset_hash(asset) == candidate["digest"], "changed asset")
    store(out / "environment.json", dict(environment(), worker=digest(args.binary)))
    store(out / "job.json", spec)
    for seed in spec["seeds"]:
        x = reference.inputs(spec["length"] + 16, seed)
        (work / f"s{seed}-x.f16").write_bytes(x.tobytes())
        (work / f"s{seed}-y.f32").write_bytes(reference.forward(x, causal=True).tobytes())
    cmd = [
        args.binary,
        "feedback",
        args.assets,
        work,
        out / "job.json",
        out / "result.json",
        args.first / "plan.json",
        args.second / "plan.json",
        out / "power.jsonl",
    ]
    env = dict(os.environ, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
    for k in ("USE_OS_COREAI", "USE_LOCAL_COREAI", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    with meter(out, "power"):
        run_guarded(out, "feedback", cmd, env=env)
    audit(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--audit", action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--shared",
        action="store_true",
        help="compare system power feedback with raw energy and two identical references",
    )
    mode.add_argument(
        "--control", action="store_true", help="repeat each frozen measurement as a negative control"
    )
    for name in ("first", "second", "binary", "assets", "work"):
        cli.add_argument("--" + name, type=Path, required=name in ("first", "second"))
    args = cli.parse_args()
    if args.audit:
        audit(args)
    else:
        if not (args.binary and args.assets and args.work):
            cli.error("specify binary, assets and work")
        with exclusive():
            run(args)
