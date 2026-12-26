"""Recompute the cost of enrollment and shape-specific latency from recorded windows."""

import csv
import itertools
from collections import Counter
from math import ceil, fsum
from statistics import median

from host import load, store
from protocol import windows


def require(value, message):
    if not value:
        raise ValueError(message)


def summarize(values):
    return {"min": min(values), "median": median(values), "max": max(values)}


def preparation(meter, guard, records):
    """The enclosing timestamp span includes the short meter lead and tail.

    Formal comparisons use trimmed, arithmetic means instead. This integration
    deliberately includes preparation, reference calls and all warmups.
    """
    t, samples = meter.times, meter.rows
    require(len(t) >= 10 and guard["samples"], "missing setup measurements")
    elapsed = guard["samples"][-1][0]
    span = t[-1] - t[0]
    dt = [b - a for a, b in itertools.pairwise(t)]
    require(
        t[0] <= records[0]["timing"]["start"] and records[-1]["timing"]["end"] <= t[-1],
        "meter missed enrollment",
    )
    # Keep useful enrollment results even when a gap *outside* a formal
    # window or a truncated log prevents a reliable whole-run estimate.
    reliable = elapsed <= span <= elapsed + 5 and max(dt) <= 0.55
    energy = fsum(delta * (a["chip"] + b["chip"]) * 500 for delta, a, b in zip(dt, samples, samples[1:]))
    return {
        "samples": len(t),
        "bracketMS": span * 1000,
        "guardMS": elapsed * 1000,
        "maxGapMS": max(dt) * 1000,
        "bracketMJ": energy if reliable else None,
        "peakMiB": max(s[1] for s in guard["samples"]) / 2**20,
        "warmMS": fsum(r["timing"]["warmMS"] for r in records),
        "warmCalls": sum(r["timing"]["warmups"] for r in records),
    }


def analysis(study, primary, fit=None):
    enrollment = load((fit or study) / "calibration-audit.json")
    setup = enrollment["preparation"]
    result = load(study / "audit.json")
    require(result["plan"] == enrollment["plan"], "wrong enrollment")
    with (study / "windows.csv").open(newline="") as stream:
        measured = list(csv.DictReader(stream))
    batch = load(study / "evaluation.json")
    reference = load(study / "protocol.json")["baseline"]
    costs = {}
    for goal, field in (("performance", "ms"), ("energy", "mj")):
        total = setup["bracketMS" if field == "ms" else "bracketMJ"]
        values = {(int(r["round"]), r["arm"]): float(r[field]) for r in measured if r["goal"] == goal}
        costs[goal] = {}
        for arm in ("frozen", "dynamic"):
            saved = [values[i, "reference"] - values[i, arm] for i in range(3)]
            reduction = median(saved)
            different = any(
                row["route"] != reference
                for w in batch["windows"]
                if w["trial"]["goal"] == goal and w["trial"]["arm"] == arm
                for row in w["results"]
            )
            # Do not extrapolate a change of sign, or assign a benefit to an
            # identical path because of random differences between windows.
            stable = different and min(saved) > 0
            costs[goal][arm] = {
                "saved": summarize(saved),
                "allPositive": min(saved) > 0,
                "changedRoute": different,
                "requests": ceil(total / reduction) if total and stable else None,
            }
    split = load(primary / "split.json")
    index = {i: windows(split["seconds"][i]) for i in split["groups"]["evaluation"]}
    cohorts = sorted(set(index.values()))
    shapes = []
    for window in batch["windows"]:
        trial = window["trial"]
        for n in cohorts:
            records = [r for r in window["results"] if index[r["clip"]] == n]
            require(
                records
                and Counter(r["clip"] for r in records)
                == Counter(i for i, size in index.items() if size == n),
                "unequal class exposure",
            )
            times = [r["elapsedMS"] for r in records]
            # Windows contain mixed classes. Never assign per-clip energy from a group mean.
            shapes.append(
                {
                    "arm": trial["arm"],
                    "goal": trial["goal"],
                    "round": trial["round"],
                    "windows": n,
                    "requests": len(times),
                    "routes": dict(Counter(r["route"] for r in records)),
                    "ms": fsum(times) / len(times),
                }
            )
    store(
        study / "costs.json",
        {"plan": result["plan"], "preparation": setup, "breakEven": costs, "classes": shapes},
    )
