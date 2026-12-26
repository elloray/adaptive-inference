"""Post-study checks. Replay existing held-out speakers without refitting on them."""

import argparse
import csv
import math
import os
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

from host import environment, exclusive, load, meter, run_guarded, store
from protocol import (
    ARMS,
    GOALS,
    ROUNDS,
    checked_windows,
    partition,
    qualify,
    rotated,
    schedule,
    windows,
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def design(primary, extended, scenario, deployed=None):
    """Use only split membership, durations and previously sealed development observations."""
    source = deployed if scenario == "strict" else extended if scenario == "coverage" else primary
    summary = load(source / "plan.json")["table"]
    reference = summary["baseline"]
    split = load(primary / "split.json")
    rows = summary["observations"]
    original = load(primary / "plan.json")["table"]
    expected_identity = (
        dict(original["identity"], revision="speech-v2") if scenario == "strict" else original["identity"]
    )
    require(
        expected_identity == summary["identity"]
        and (scenario == "strict" or rows[: len(original["observations"])] == original["observations"]),
        "inconsistent calibration",
    )
    common = {
        "scenario": scenario,
        "baseline": reference,
        "inputDigest": split["inputDigest"],
        "parent": digest(primary / "plan.json"),
        "plan": digest(source / "plan.json"),
    }
    if scenario in ("drift", "feedback"):
        # Same request class throughout. The only intervention is order and
        # repetition. No injected clock, wait, artificial load, or route denial.
        ordered = sorted(
            (i for i in split["groups"]["evaluation"] if windows(split["seconds"][i]) == 1),
            key=lambda i: (split["seconds"][i], i),
        )
        require(len(ordered) >= 9, "insufficient duration spread")
        short, long = ordered[:6], ordered[-3:]
        trials = []
        for r in range(ROUNDS):
            first = rotated(short, r)
            clips = first * 2 + [i for i in rotated(long, r) for _ in range(6)] + first
            arms = ["frozen", "dynamic"] if scenario == "drift" else ["frozen", "raw", "dynamic"]
            for arm in rotated(arms, r):
                trials.append(
                    {
                        "arm": arm,
                        "route": None,
                        "goal": "performance",
                        "round": r,
                        "clips": clips,
                        "cycles": 1,
                    }
                )
        spec = {
            "baseline": reference,
            "plan": "plan.json",
            "trials": trials,
            "minimumWarmups": 12,
            "minimumWarmMS": 450,
        }
        if scenario == "feedback":
            spec["comparison"] = "raw.json"
        return dict(**common, shortest=short, longest=long, repetitions=6), spec

    # Static control must now qualify for *all* four lengths. Apply natural
    # development frequencies to the two sources. Never use evaluation costs.
    require(load(extended / "protocol.json")["parent"] == common["parent"], "invalid extension")
    if scenario == "strict":
        longer = summary
        common["profile"] = digest(deployed / "selection.json")
    else:
        longer = load(extended / "observations.json")
        require(rows[len(original["observations"]) :] == longer["observations"], "extension changed")
    weight = Counter(windows(split["seconds"][i]) for i in split["groups"]["calibration"])
    require(set(weight) == {1, 2, 3, 4}, "missing development length")
    available = {r["route"] for r in rows} - set(summary["failures"]) - set(longer["failures"])
    totals = {}
    for route in sorted(available):
        values = [r for r in rows if r["route"] == route]
        if len(values) != ROUNDS * len(weight):
            continue
        by_round = {k: [] for k in GOALS}
        for j in range(ROUNDS):
            trial = [r for r in values if r["round"] == j]
            require(
                sorted(r["request"]["shape"][0] for r in trial) == sorted(weight)
                and all(r["correct"] and r["samples"] >= 10 for r in trial),
                "invalid enrollment",
            )
            for goal, field in zip(GOALS, ("ms", "mj")):
                by_round[goal].append(sum(r[field] * weight[r["request"]["shape"][0]] for r in trial))
        totals[route] = {k: median(v) for k, v in by_round.items()}
    require(reference in totals, "unqualified fixed reference")
    fixed = {goal: min(totals, key=lambda k: totals[k][goal]) for goal in GOALS}
    require(len(totals) > 1, "no qualified manual comparator")
    spec = schedule(split, reference, sorted(available), fixed, "plan.json")
    if scenario == "strict":
        spec["nativeQualification"] = True
    return dict(**common, fixed=fixed, weights={str(k): v for k, v in weight.items()}, totals=totals), spec


def normalizer(primary):
    """The output length of a future request is never an input to a decision."""
    table = load(primary / "plan.json")["table"]
    baseline = table["baseline"]
    training = load(primary / "training.json")["windows"]
    split = load(primary / "split.json")
    means = {}
    require(len(training) == len(table["observations"]), "wrong enrollment")
    for record, w in zip(table["observations"], training):
        require(
            (w["trial"]["route"], w["trial"]["round"]) == (record["route"], record["round"]),
            "route or round mismatch",
        )
        if record["route"] == baseline:
            steps = [v["tokens"] for v in w["results"]]
            length = record["request"]["shape"][0]
            require(
                all(
                    r["clip"] in split["groups"]["calibration"]
                    and windows(split["seconds"][r["clip"]]) == length
                    for r in w["results"]
                ),
                "wrong calibration mix",
            )
            avg = sum(steps) / len(steps)
            require(avg > 0 and means.setdefault(length, avg) == avg, "inconsistent work units")
    for row in table["observations"]:
        row["meanUnits"] = means[row["request"]["shape"][0]]
    return table, means


def audit(out, primary, extended):
    saved = load(out / "protocol.json")
    scenario = saved["scenario"]
    expected, spec = design(primary, extended, scenario, out)
    batch = load(out / "evaluation.json")
    plan = load(out / "plan.json")["table"]
    if scenario == "feedback":
        compare, _ = normalizer(primary)
        require(
            plan == compare and batch["comparisonDigest"] == digest(out / "raw.json") == expected["parent"],
            "feedback changed a cost or preceding plan",
        )
        expected["plan"] = digest(out / "plan.json")
    require(expected == saved and spec == load(out / "evaluation-schedule.json"), "protocol changed")
    require(
        batch["identity"] == plan["identity"]
        and batch["planDigest"] == digest(out / "plan.json") == saved["plan"],
        "wrong program or plan",
    )
    split = load(primary / "split.json")
    _, _, truth = qualify(load(primary / "probe.json"), split, saved["baseline"])
    summarize(out, saved, split, plan, truth)


def independently_rank(plan, shape, objective, allowed, *, unanimous=False):
    """The native comparison is warm and resident with all routes available."""
    field = "ms" if objective == "performance" else "mj"
    curves = {}
    for variant in plan["identity"]["routes"]:
        name = variant["id"]
        if name not in allowed:
            continue
        tests = sorted(
            (r for r in plan["observations"] if r["route"] == name and r["request"]["shape"] == [shape]),
            key=lambda r: r["round"],
        )
        require(
            [r["round"] for r in tests] == list(range(ROUNDS))
            and all(r["correct"] and r["samples"] >= 10 for r in tests),
            "incomplete series",
        )
        curves[name] = [r[field] for r in tests]
    reference = curves[plan["baseline"]]
    eligible = {}
    for name, curve in curves.items():
        paired = [(old - new) / old for old, new in zip(reference, curve)]
        middle = median(paired)
        scatter = median(abs(g - middle) for g in paired)
        if (
            median(curve) < median(reference)
            and (median(curve) < 0.97 * median(reference) or (unanimous and all(x > 0 for x in paired)))
            and middle > max(0.03, scatter)
            and sum(g > 0 for g in paired) > len(paired) // 2
        ):
            eligible[name] = median(curve)
    return min(eligible, key=eligible.get, default=plan["baseline"])


def summarize(out, saved, split, plan, truth):
    scenario = saved["scenario"]
    if scenario in ("strict", "transfer", "feedback"):
        means = {r["request"]["shape"][0]: r["meanUnits"] for r in plan["observations"]}
    choices = defaultdict(set)
    for row in plan["observations"]:
        denied = any(
            r["route"] == row["route"] and r["request"] == row["request"]
            for r in plan.get("rejections", [])
        )
        if row["correct"] and not denied and row["route"] not in plan["failures"]:
            choices[row["request"]["shape"][0]].add(row["route"])
    raw = []
    changes = []
    ranks = {}
    by_group = defaultdict(list)
    for window, observed, bad in checked_windows(out, "evaluation", truth):
        trial = window["trial"]
        t = trial["round"]
        arm = trial["arm"]
        goal = trial["goal"]
        require(not bad, "different tokens during replay")
        if "warmResults" in window:
            require(len(window["warmResults"]) == window["warmup"], "incomplete warmup")
            for j, row in enumerate(window["warmResults"]):
                index = trial["clips"][j % len(trial["clips"])]
                require(row["clip"] == index and row["ids"] == truth[index]["ids"], "warmup changed output")
        transitions = 0
        previous = {}
        for step, row in enumerate(window["results"]):
            i = row["clip"]
            length = windows(split["seconds"][i])
            name = row["route"]
            require(
                i in split["groups"]["evaluation"] and name in choices[length], "route or split changed"
            )
            if arm in ("frozen", "dynamic", "raw"):
                d = row["decision"]
                require(d["route"] == name and d["calibrated"] and d["objective"] == goal, "bad decision")
                if arm == "frozen" and "warmResults" in window:
                    if (length, goal) not in ranks:
                        ranks[length, goal] = independently_rank(
                            plan,
                            length,
                            goal,
                            choices[length],
                            unanimous=saved.get("confirmation", {}).get("unanimous", False),
                        )
                    require(
                        name == ranks[length, goal], "controller differs from independent paired selection"
                    )
                if scenario in ("strict", "transfer", "feedback"):
                    if arm == "frozen" or goal == "energy":
                        require("feedbackMS" not in row, "frozen feedback")
                    else:
                        expected_feedback = row["requestMS"]
                        if arm == "dynamic":
                            expected_feedback += row["decodeMS"] * (means[length] / row["tokens"] - 1)
                        require(
                            math.isclose(expected_feedback, row["feedbackMS"], rel_tol=1e-8), "bad feedback"
                        )
                if length in previous:
                    require(d["switched"] == (name != previous[length]), "missing transition")
                previous[length] = name
                if d["switched"]:
                    transitions += 1
                    changes.append(
                        {
                            "goal": goal,
                            "arm": arm,
                            "round": t,
                            "step": step,
                            "route": name,
                            "reason": d["reason"],
                        }
                    )
            else:
                require(trial.get("route") == name, "wrong forced control")
        record = dict(round=t, arm=arm, goal=goal, changes=transitions, **observed)
        by_group[goal, arm].append(record)
        raw.append(record)
    with (out / "windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw[0]))
        writer.writeheader()
        writer.writerows(raw)
    results = []
    for (goal, arm), rows in by_group.items():
        require([r["round"] for r in rows] == list(range(ROUNDS)), "unpaired recheck")
        comparator = {
            "coverage": "reference",
            "strict": "reference",
            "transfer": "reference",
            "drift": "frozen",
            "feedback": "raw",
        }[scenario]
        series = {}
        for key in ["ms", "mj", "p95", "chip", "cpu", "ane", "gpu"]:
            values = [r[key] for r in rows]
            series[key] = {"min": min(values), "median": median(values), "max": max(values)}
        gains = {}
        for other in (
            ["frozen", "raw", "dynamic"]
            if scenario == "feedback"
            else ["frozen"]
            if scenario == "drift"
            else ARMS
        ):
            paired = by_group[goal, other]
            for key in ["ms", "mj"]:
                values = [100 * (1 - v[key] / r[key]) for r, v in zip(paired, rows)]
                gains.setdefault(other, {})[key] = {
                    "min": min(values),
                    "median": median(values),
                    "max": max(values),
                }
        results.append(dict(goal=goal, arm=arm, vs=comparator, gains=gains, **series))
    result = {
        "scenario": scenario,
        "plan": saved["plan"],
        "windows": len(raw),
        "samples": sum(r["samples"] for r in raw),
        "calls": sum(r["requests"] for r in raw),
        "mismatches": 0,
        "transitions": changes,
        "groups": results,
    }
    store(out / "audit.json", result)
    print(
        scenario,
        "windows",
        len(raw),
        "requests",
        result["calls"],
        "samples",
        result["samples"],
        "changes",
        len(changes),
    )
    for group in results:
        if group["arm"] == "dynamic":
            print(group["goal"], group["gains"][group["vs"]])


def run(args):
    out = args.output
    src = args.extended if args.scenario == "coverage" else args.primary
    document, schedule = design(args.primary, args.extended, args.scenario)
    require(load(args.primary / "split.json") == partition(load(args.manifest)), "changed corpus")
    plan = load(src / "plan.json")["table"]
    require(args.pin == plan["identity"]["model"], "wrong model")
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    store(out / "environment.json", environment())
    store(out / "evaluation-schedule.json", schedule)
    # No shell callbacks, no transcript output. The target process has the
    # same binary as an ordinary SwiftPM build and no Python on PATH.
    env = dict(os.environ, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
    for key in ("USE_OS_COREAI", "USE_LOCAL_COREAI", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    if args.scenario == "feedback":
        (out / "raw.json").write_bytes((src / "plan.json").read_bytes())
        adjusted, _ = normalizer(args.primary)
        store(out / "observations.json", adjusted)
        run_guarded(out, "fit", [args.binary, "fit", out / "observations.json", out / "plan.json"], env=env)
        document["plan"] = digest(out / "plan.json")
    else:
        (out / "plan.json").write_bytes((src / "plan.json").read_bytes())
    store(out / "protocol.json", document)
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
                args.manifest,
                out / "evaluation.json",
                document["baseline"].split("/")[1],
                "cpu,gpu,system",
                out / "evaluation-schedule.json",
            ],
            max_rss=3200,
            max_swap=1200,
            env=env,
        )
    audit(out, args.primary, args.extended)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scenario", choices=["drift", "coverage", "feedback", "audit"])
    cli.add_argument("output", type=lambda s: Path(s).resolve())
    for name in ("binary", "manifest", "model", "audio", "primary", "extended"):
        cli.add_argument("--" + name, required=name == "primary", type=lambda s: Path(s).resolve())
    cli.add_argument("--pin")
    args = cli.parse_args()
    if args.scenario == "audit":
        audit(args.output, args.primary, args.extended)
    else:
        if not (
            args.binary
            and args.manifest
            and args.model
            and args.pin
            and args.audio
            and (args.scenario != "coverage" or args.extended)
        ):
            cli.error("provide the local assets and parent studies")
        with exclusive():
            run(args)
