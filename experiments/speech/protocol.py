"""Frozen split, correctness gate and balanced trials for the local 83-clip corpus."""

import collections
import hashlib
import math
import statistics

from host import Meter, load, measured, store

ROUNDS = 3
GOALS = ("performance", "energy")
ARMS = ("reference", "manual", "fixed", "frozen", "dynamic")
SPLITS = ("evaluation", "qualification", "calibration")


def route(row):
    return "/".join(row[key] for key in ("encoder", "decoder", "prefill"))


def windows(seconds):
    return math.ceil(max(100, round(seconds * 16000) // 160) / 800)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def partition(files):
    """No sample or transcript is supplied to the scheduler. Group by speaker before splitting."""
    speakers = {}
    groups = {k: [] for k in SPLITS}
    for i, name in enumerate(sorted(files)):
        who = name.split("-")[1].split("_")[0]
        key = speakers.setdefault(who, len(speakers))
        groups[SPLITS[key % 3]].append(i)
    if len(files) != 83 or len(speakers) != 42 or list(map(len, groups.values())) != [28, 27, 28]:
        raise ValueError("unexpected corpus, set a new preregistered split")
    return {
        "speakers": len(speakers),
        "groups": groups,
        "seconds": [files[n]["seconds"] for n in sorted(files)],
        "inputDigest": digest("".join(files[n]["sha256"] for n in sorted(files))),
    }


def qualify(probe, split, baseline, expected_routes=8):
    n = len(split["seconds"])
    inputs = split["groups"]["calibration"] + split["groups"]["qualification"]
    rows = collections.defaultdict(dict)
    for row in probe["rows"]:
        key, clip = route(row), row["clip"]
        if not (0 <= clip < n) or clip in rows[key] or abs(row["seconds"] - split["seconds"][clip]) > 0.001:
            raise ValueError("invalid or duplicate probe row")
        rows[key][clip] = row
    if len(rows) != expected_routes or any(len(r) != n for r in rows.values()):
        raise ValueError("incomplete probe")
    reference = rows[baseline]
    failures = {}
    for key, items in rows.items():
        mismatches = [i for i in inputs if items[i]["ids"] != reference[i]["ids"]]
        if mismatches:
            failures[key] = f"{len(mismatches)} / {len(inputs)} token mismatches before evaluation"
    return sorted(set(rows) - set(failures)), failures, reference


def rotated(items, offset):
    offset %= len(items)
    return list(items[offset:]) + list(items[:offset])


def schedule(split, baseline, eligible, manual=None, plan=None):
    """Only calibrate classes represented in both development splits. Others use the baseline."""
    groups = split["groups"]
    creation = manual is None
    if creation:
        common = set.intersection(
            *(
                {windows(split["seconds"][i]) for i in groups[name]}
                for name in ("calibration", "qualification")
            )
        )
        batches = [
            [i for i in groups["calibration"] if windows(split["seconds"][i]) == b] for b in sorted(common)
        ]
        arms = [("fit", name, "performance") for name in eligible]
    else:
        batches = [groups["evaluation"]]
        arms = [
            (
                arm,
                baseline if arm == "reference" else manual[goal] if arm in ("fixed", "manual") else None,
                goal,
            )
            for goal in GOALS
            for arm in ARMS
        ]
    trials = []
    for r in range(ROUNDS):
        for j, ids in enumerate(rotated(batches, r)):
            clips = rotated(ids, r * 5)
            # Each arm sees exactly the same order within a paired round.
            for arm, name, goal in rotated(arms, r * (3 if len(arms) == 10 else 1) + j):
                trials.append(
                    {
                        "arm": arm,
                        "route": name,
                        "goal": goal,
                        "round": r,
                        "clips": clips,
                        "cycles": math.ceil(20 / len(ids)),
                    }
                )
    return {
        "baseline": baseline,
        "plan": plan,
        "trials": trials,
        "minimumWarmups": 12,
        "minimumWarmMS": 450,
    }


def checked_windows(root, phase, reference):
    schedule = load(root / f"{phase}-schedule.json")
    batch = load(root / f"{phase}.json")
    if len(batch["windows"]) != len(schedule["trials"]):
        raise ValueError("incomplete run")
    samples = Meter(root / f"{phase}-power.jsonl")
    status = load(root / f"{phase}-guard.json")
    if status["rc"] != 0 or status["reason"]:
        raise ValueError("worker failed")
    last = -math.inf
    for w, expected in zip(batch["windows"], schedule["trials"]):
        trial = w["trial"]
        if w["start"] <= last or trial != {k: v for k, v in expected.items() if v is not None}:
            raise ValueError("timing windows overlap or trial mismatch")
        last = w["end"]
        if [row["clip"] for row in w["results"]] != trial["clips"] * trial["cycles"]:
            raise ValueError("wrong input order or partial cycle")
        metric = measured(w, samples)
        for end in ("before", "after"):
            if any(
                w[end][key] != batch["identity"]["hardware"][key] for key in ("powerSource", "lowPower")
            ):
                raise ValueError("power mode changed")
        bad = [row["clip"] for row in w["results"] if row["ids"] != reference[row["clip"]]["ids"]]
        yield w, metric, bad


def fit(root, split, baseline, failures, reference):
    observations = []
    buckets = collections.Counter(windows(split["seconds"][i]) for i in split["groups"]["calibration"])
    for w, metric, bad in checked_windows(root, "training", reference):
        trial = w["trial"]
        sequence = trial["clips"] * trial["cycles"]
        b = windows(split["seconds"][sequence[0]])
        assert all(windows(split["seconds"][i]) == b for i in sequence)
        if bad:
            failures[trial["route"]] = f"{len(bad)} changed outputs during calibration"
        observations.append(
            dict(
                route=trial["route"],
                round=trial["round"],
                request={"phase": "speech", "shape": [b], "expectedSteps": 0},
                sequence=digest(",".join(map(str, sequence))),
                loadMS=0,
                correct=not bad,
                **{k: metric[k] for k in ("ms", "mj", "samples")},
            )
        )
    if baseline in failures:
        raise ValueError("reference unstable")
    spec = {
        "identity": load(root / "training.json")["identity"],
        "rounds": ROUNDS,
        "baseline": baseline,
        "observations": observations,
        "failures": failures,
    }
    store(root / "observations.json", spec)

    costs = {}
    for name in sorted({o["route"] for o in observations} - set(failures)):
        totals = {k: [] for k in GOALS}
        for r in range(ROUNDS):
            same = [o for o in observations if o["route"] == name and o["round"] == r]
            for goal, field in zip(GOALS, ("ms", "mj")):
                totals[goal].append(sum(o[field] * buckets[o["request"]["shape"][0]] for o in same))
        costs[name] = {k: statistics.median(v) for k, v in totals.items()}
    choices = {goal: min(costs, key=lambda route: costs[route][goal]) for goal in GOALS}
    store(root / "fixed.json", {"choices": choices, "calibrationTotals": costs})
    return choices
