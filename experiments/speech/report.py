"""Turn a qualified raw run into a portable, offline report. Never substitute missing rounds."""

import argparse
import csv
import functools
import itertools
import json
import math
import operator
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median

from host import CHANNELS, Meter, load, store
from protocol import (
    ARMS,
    GOALS,
    ROUNDS,
    checked_windows,
    qualify,
    route,
    schedule,
    windows,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def band(values):
    values = list(values)
    require(values and all(math.isfinite(v) for v in values), "empty or invalid series")
    return {"min": min(values), "max": max(values), "median": median(values)}


def write_csv(path, rows):
    def flat(v):
        return json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows({k: flat(v) for k, v in row.items()} for row in rows)


def accuracy(probe, split, reference, eligible):
    series = defaultdict(list)
    for result in probe["rows"]:
        series[route(result)].append(result)
    rows = []
    for key in sorted(series):
        for name, ids in [("all", range(len(reference))), *split["groups"].items()]:
            selected = [r for r in series[key] if r["clip"] in ids]
            mismatches = sum(r["ids"] != reference[r["clip"]]["ids"] for r in selected)
            labeled = [r for r in selected if "words" in r]
            words = sum(r["words"] for r in labeled)
            errors = sum(r["errors"] for r in labeled)
            rows.append(
                {
                    "route": key,
                    "qualified": key in eligible,
                    "split": name,
                    "clips": len(selected),
                    "mismatches": mismatches,
                    "labeled": len(labeled),
                    "words": words,
                    "errors": errors,
                    "wer": errors / words if words else None,
                }
            )
    return rows


def system_guard(guard):
    samples = guard["samples"]
    require(samples, "missing guard samples")
    return {
        "code": guard["rc"],
        "reason": guard.get("reason"),
        "seconds": samples[-1][0],
        "peakMiB": max(s[1] for s in samples) / 2**20,
        "swapMiB": max(s[2] for s in samples) / 2**20,
        "minFreeMiB": min(s[3] for s in samples) / 2**20,
    }


def validate_extension(root, parent, split, plan, failures):
    """Tie each joined clip to the same parent speaker split and seal the inherited evidence."""
    source = load(parent / "split.json")
    details = load(root / "protocol.json")
    require(details["parent"] == digest(parent / "plan.json"), "parent mismatch")
    if "probeDigest" in details:
        require(details["probeDigest"] == digest(root / "probe.json"), "changed supplementary probe")
    require(split["sourceDigest"] == source["inputDigest"], "source inventory changed")
    inherited = load(parent / "plan.json")["table"]
    extra = load(root / "observations.json")["observations"]
    require(
        plan["identity"] == inherited["identity"]
        and plan["observations"] == inherited["observations"] + extra,
        "different inherited observations",
    )
    require(
        all(row["request"]["shape"] in ([3], [4]) and row["route"] not in failures for row in extra),
        "unqualified extension",
    )
    require(len(split["sessions"]) == len(split["seconds"]), "missing composite session")
    for s in split["sessions"]:
        require(
            s["clip"] in split["groups"][s["split"]]
            and set(s["parts"]).issubset(source["groups"][s["split"]]),
            "source leakage",
        )
        duration = sum(source["seconds"][i] for i in s["parts"]) + 0.2 * (len(s["parts"]) - 1)
        require(abs(duration - s["seconds"]) < 0.005, "duration mismatch")
    return {
        "parent": details["parent"],
        "rejected": details.get("initialRejection"),
        "pauseMS": split["pauseMS"],
    }


def workload_cost(root, training, summary, windows):
    # Estimate only the observed first-warmup to final measured interval.
    # Includes between-window overhead but excludes model loading and probe costs.
    first, last = training["windows"][0], training["windows"][-1]
    start, end = first["start"] - first["warmMS"] / 1000, last["end"]
    reading = Meter(root / "training-power.jsonl").range(start, end)
    ms = (end - start) * 1000
    mj = ms * reading["chip"]
    cost = {
        "ms": ms,
        "mj": mj,
        "samples": reading["samples"],
        "meanW": reading["chip"],
        "maxGap": reading["maxGap"],
    }
    for goal in GOALS:
        metric = "ms" if goal == "performance" else "mj"
        group = {r["arm"]: r for r in summary if r["phase"] == "evaluation" and r["goal"] == goal}
        ref = group["reference"]
        for arm in ("frozen", "dynamic"):
            target = group[arm]
            # Always pair the same round first. Separate medians can suggest
            # positive payback even when a majority of trials got slower.
            paired = [
                windows[a][metric] - windows[b][metric] for a, b in zip(ref["indices"], target["indices"])
            ]
            saving = median(paired)
            target["pairedSaving"] = band(paired)
            target["paybackRequests"] = (
                math.ceil(cost[metric] / saving)
                if min(paired) > 0 and not (target["mismatch"] or ref["mismatch"])
                else None
            )
    return cost


def analyze(root, parent=None):
    split = load(root / "split.json")
    probe = load(root / "probe.json")
    baseline = load(root / "qualification.json")["baseline"]
    eligible, failures, ref = qualify(probe, split, baseline, expected_routes=6 if parent else 8)
    require(
        load(root / "qualification.json")
        == {"baseline": baseline, "failures": failures, "eligible": eligible},
        "qualification changed",
    )
    groups = split["groups"]
    require(
        sorted(functools.reduce(operator.iadd, groups.values(), [])) == list(range(len(ref))),
        "split overlap or gaps",
    )
    fixed = load(root / "fixed.json")["choices"]
    plan = load(root / "plan.json")["table"]
    training = load(root / "training.json")
    evaluation = load(root / "evaluation.json")
    identity = plan["identity"]
    require(
        training["identity"] == evaluation["identity"] == identity and identity["model"] == probe["model"],
        "different model, device or routes",
    )
    require(baseline == plan["baseline"] and plan["rounds"] == ROUNDS, "unexpected reference or rounds")
    extension = None
    if parent:
        extension = validate_extension(root, parent, split, plan, failures)
    else:
        require(plan["observations"] == load(root / "observations.json")["observations"], "plan changed")
    require(digest(root / "plan.json") == evaluation["planDigest"], "plan was not reloaded")
    output, series = [], defaultdict(list)
    cold = {}
    guards = {}
    requests = []
    for phase, batch in (("probe", probe), ("training", training), ("evaluation", evaluation)):
        guards[phase] = system_guard(load(root / f"{phase}-guard.json"))
        if phase == "probe":
            first = batch["rows"][0]["ms"]
        else:
            first = None
        cold[phase] = {
            "loadMS": batch["loadMS"],
            "verificationMS": batch["verificationMS"],
            "firstMS": first,
        }
    for phase, configuration in (("training", ()), ("evaluation", (fixed, "plan.json"))):
        if parent:
            from long_inputs import trials

            expected = trials(
                split, baseline, fixed, "extension" if phase == "training" else phase, eligible
            )
        else:
            expected = schedule(split, baseline, eligible, *configuration)
        require(load(root / f"{phase}-schedule.json") == expected, "schedule does not match split or order")
        for idx, (window, metric, bad) in enumerate(checked_windows(root, phase, ref)):
            trial = window["trial"]
            arm, goal, batch = trial["arm"], trial["goal"], window["results"]
            bucket = windows(split["seconds"][batch[0]["clip"]]) if phase == "training" else 0
            name = trial.get("route") if phase == "training" else arm
            audio = sum(split["seconds"][r["clip"]] for r in batch)
            stats = dict(
                phase=phase,
                index=idx,
                goal=goal,
                arm=name,
                round=trial["round"],
                bucket=bucket,
                warmups=window["warmup"],
                warmMS=window["warmMS"],
                windowMS=window["ms"],
                mismatch=len(bad),
                audioSeconds=audio,
                rtf=window["ms"] / 1000 / audio,
                tokens=sum(r["tokens"] for r in batch),
                **metric,
            )
            require(
                abs(window["ms"] - sum(r["elapsedMS"] for r in batch)) <= max(100, 0.01 * window["ms"]),
                "excess unattributed request time",
            )
            for key in ("featureMS", "encoderMS", "prefillMS", "decodeMS", "schedulerMS"):
                stats[key] = fmean(r.get(key, 0) for r in batch)
            stats["routes"] = dict(Counter(r["route"] for r in batch))
            stats["adjacent"] = sum(a["route"] != b["route"] for a, b in itertools.pairwise(batch))
            stats["classChanges"] = sum(
                windows(split["seconds"][a["clip"]]) != windows(split["seconds"][b["clip"]])
                for a, b in itertools.pairwise(batch)
            )
            stats["reasons"] = dict(Counter(r["decision"]["reason"] for r in batch if "decision" in r))
            stats["switched"] = sum(r["decision"]["switched"] for r in batch if "decision" in r)
            stats["calibrated"] = sum(r["decision"]["calibrated"] for r in batch if "decision" in r)
            for key in ("thermal", "pressure", "load", "available"):
                stats[key] = [window[t][key] for t in ("before", "after")]
            for r in batch:
                require(r["route"] in eligible, "unqualified route")
                decision = r.get("decision")
                require(
                    (decision is not None) == (arm in ("fixed", "frozen", "dynamic")), "wrong call path"
                )
                if decision is not None:
                    require(
                        decision["route"] == r["route"] and decision["requested"] == goal, "decision drift"
                    )
                if "route" in trial:
                    require(r["route"] == trial["route"], "route override")
                requests.append(
                    {
                        "phase": phase,
                        "index": idx,
                        "goal": goal,
                        "arm": name,
                        "round": trial["round"],
                        "clip": r["clip"],
                        "bucket": windows(split["seconds"][r["clip"]]),
                        "route": r["route"],
                        "tokens": r["tokens"],
                        "elapsedMS": r["elapsedMS"],
                        "encoderMS": r["encoderMS"],
                        "featureMS": r["featureMS"],
                        "prefillMS": r["prefillMS"],
                        "decodeMS": r["decodeMS"],
                        "schedulerMS": r.get("schedulerMS"),
                        "decision": decision,
                        "match": r["ids"] == ref[r["clip"]]["ids"],
                    }
                )
            output.append(stats)
            series[phase, bucket, goal, name].append(stats)
    measures = (
        "ms",
        "mj",
        "p95",
        "throughput",
        "rtf",
        "schedulerMS",
        "featureMS",
        "encoderMS",
        "prefillMS",
        "decodeMS",
        *CHANNELS,
    )
    summary = []
    for (phase, bucket, goal, name), rounds in series.items():
        require([r["round"] for r in rounds] == list(range(ROUNDS)), "rounds out of order")

        def total(key, batch=rounds):
            return sum(r[key] for r in batch)

        gains = {}
        for compare in (baseline,) if phase == "training" else ARMS:
            base = series[phase, bucket, goal, compare]
            gains[compare] = {
                k: band(100 * (1 - r[k] / b[k]) for b, r in zip(base, rounds)) for k in ("ms", "mj")
            }

        def counts(key, batch=rounds):
            return dict(sum((Counter(r[key]) for r in batch), Counter()))

        summary.append(
            dict(
                phase=phase,
                bucket=bucket,
                arm=name,
                goal=goal,
                indices=[r["index"] for r in rounds],
                requests=total("requests"),
                mismatch=total("mismatch"),
                calibrated=total("calibrated"),
                switched=total("switched"),
                adjacent=total("adjacent"),
                classChanges=total("classChanges"),
                routes=counts("routes"),
                reasons=counts("reasons"),
                gains=gains,
                **{k: band(r[k] for r in rounds) for k in measures},
            )
        )
    require(
        len([s for s in summary if s["phase"] == "evaluation"]) == len(GOALS) * len(ARMS), "missing arm"
    )
    cost = workload_cost(
        root, training, summary, {r["index"]: r for r in output if r["phase"] == "evaluation"}
    )
    return {
        "identity": identity,
        "split": split,
        "fixed": fixed,
        "baseline": baseline,
        "failures": failures,
        "calibrationCost": cost,
        "extension": extension,
        "plan": evaluation["planDigest"],
        "probe": accuracy(probe, split, ref, eligible),
        "environment": load(root / "evaluation-environment.json"),
        "cold": cold,
        "guards": guards,
        "windows": output,
        "summary": summary,
        "defaultGuard": system_guard(load(root / "default-guard.json"))
        if (root / "default-guard.json").is_file()
        else None,
    }, requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--parent", type=Path, help="Natural speech raw data for the length supplement only"
    )
    parser.add_argument("--supplement", action="store_true", help="Link a generated report in long/")
    args = parser.parse_args()
    result, requests = analyze(args.raw, args.parent)
    if args.supplement:
        require(args.parent is None, "only the primary report can link a supplement")
        result["supplement"] = True
    out = args.report
    out.mkdir(parents=True, exist_ok=True)
    store(out / "results.json", result)
    for key in ("windows", "summary", "probe"):
        write_csv(out / f"{key}.csv", result[key])
    write_csv(out / "requests.csv", requests)
    data = json.dumps(result, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    html = Path(__file__).with_name("report.html").read_text()
    (out / "index.html").write_text(html.replace("/*DATA*/null", data))
    for row in result["summary"]:
        if row["phase"] == "evaluation":
            print(
                f"{row['goal']:12} {row['arm']:10} {row['ms']['median']:8.2f} ms "
                f"{row['mj']['median']:9.1f} mJ {row['mismatch']} mismatches {row['routes']}"
            )


if __name__ == "__main__":
    main()
