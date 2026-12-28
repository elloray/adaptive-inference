"""Independent offline replay of measured timing, power, pairing, token and plan evidence."""

import argparse
import csv
import functools
import hashlib
import itertools
import json
import math
import operator
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median


def load(file):
    return json.loads(file.read_text())


def check(test, why):
    if not test:
        raise ValueError(why)


def near(a, b):
    check(math.isclose(float(a), float(b), abs_tol=1e-8, rel_tol=1e-10), f"{a} != {b}")


def audit(raw, report, parent=None):
    result = load(report / "results.json")
    with (report / "windows.csv").open(newline="") as file:
        csv_rows = list(csv.DictReader(file))
    with (report / "requests.csv").open(newline="") as file:
        request_rows = list(csv.DictReader(file))
    baseline = result["baseline"]
    labels = {
        s["clip"]: s["ids"]
        for s in load(raw / "probe.json")["rows"]
        if "/".join([s["encoder"], s["decoder"], s["prefill"]]) == baseline
    }
    all_names = {"reference", "manual", "fixed", "frozen", "dynamic"}
    split = load(raw / "split.json")["groups"]
    check(
        len(labels)
        == len(set(functools.reduce(operator.iadd, split.values(), [])))
        == sum(map(len, split.values())),
        "split changed",
    )
    plan = load(raw / "plan.json")["table"]
    fingerprint = hashlib.sha256((raw / "plan.json").read_bytes()).hexdigest()
    check(result["plan"] == fingerprint, "wrong plan digest")
    stats = defaultdict(dict)
    counts, matched, power_counts = Counter(), Counter(), Counter()
    trained = plan["observations"]
    if result.get("extension"):
        check(parent is not None, "provide original measurements for an extension")
        digest = hashlib.sha256((parent / "plan.json").read_bytes()).hexdigest()
        check(result["extension"]["parent"] == digest, "extension parent changed")
        inherited = load(parent / "plan.json")["table"]["observations"]
        check(trained[: len(inherited)] == inherited, "inherited measurements changed")
        trained = trained[len(inherited) :]
    training = {(r["request"]["shape"][0], r["route"], r["round"]): r for r in trained}
    check(len(training) == len(trained), "duplicate training key")
    qualified = set(training)
    dataset = load(raw / "split.json")
    request_index = record_index = 0
    for phase in ("training", "evaluation"):
        payload = load(raw / f"{phase}.json")
        check(payload["identity"] == plan["identity"], "different model identity")
        if phase == "evaluation":
            check(payload["planDigest"] == fingerprint, "wrong plan used")
        paired = {}
        # Stream once, assigning every sample at most once to disjoint trimmed windows.
        windows = payload["windows"]
        by_time = [[] for _ in windows]
        idx = 0
        stamp = -1
        costs = []
        first = windows[0]["start"] - windows[0]["warmMS"] / 1000
        last = windows[-1]["end"]
        with (raw / f"{phase}-power.jsonl").open() as meter:
            for line in meter:
                r = json.loads(line)
                previous = stamp
                stamp = datetime.fromisoformat(r["timestamp"]).timestamp()
                check(stamp > previous, "non-monotonic sampling")
                if phase == "training" and first + 0.3 <= stamp <= last - 0.1:
                    costs.append(r["chip_power"])
                while idx < len(windows) and stamp > windows[idx]["end"] - 0.1:
                    idx += 1
                if idx < len(windows) and stamp >= windows[idx]["start"] + 0.3:
                    by_time[idx].append(r)
        if phase == "training":
            counted = result["calibrationCost"]
            check(len(costs) == counted["samples"], "calibration sample mismatch")
            near(counted["ms"], (last - first) * 1000)
            near(counted["mj"], sum(costs) / len(costs) * (last - first) * 1000)
        for i, win in enumerate(windows):
            row = result["windows"][record_index]
            file_row = csv_rows[record_index]
            record_index += 1
            rows = by_time[i]
            check(row["index"] == i and row["phase"] == phase, "window index mismatch")
            check(row["samples"] == len(rows) >= 10, "missing power samples")
            power_counts[phase] += len(rows)
            check(win["ms"] >= 2000 and win["warmup"] >= 12 and win["warmMS"] >= 450, "short window")
            check(abs(1000 * (win["end"] - win["start"]) - win["ms"]) < 20, "timing mismatch")
            req = win["results"]
            t = win["trial"]
            check(len(req) == row["requests"] and row["round"] == t["round"], "inconsistent round")
            ids = [r["clip"] for r in req]
            routes = [r["route"] for r in req]
            check(
                row["adjacent"] == sum(a != b for a, b in itertools.pairwise(routes)),
                "route transition audit",
            )
            changed = sum(r.get("decision", {}).get("switched", False) for r in req)
            check(row["switched"] == changed, "feedback audit")
            key = t["round"], row["bucket"]
            check(paired.setdefault(key, ids) == ids, "unpaired order")
            if phase == "evaluation":
                check(sorted(ids) == sorted(split["evaluation"]), "invalid held-out order")
                check(row["arm"] == t["arm"] and row["goal"] == t["goal"], "arm mismatch")
            else:
                check(set(ids).issubset(split["calibration"]), "evaluation leakage")
                check(row["arm"] == t["route"], "route mismatch")
            ms = win["ms"] / len(req)
            power = {
                k: sum(s[k + "_power"] for s in rows) / len(rows) for k in ("chip", "cpu", "gpu", "ane")
            }
            values = dict(
                ms=ms,
                mj=ms * power["chip"],
                throughput=1000 / ms,
                p95=sorted(r["elapsedMS"] for r in req)[math.ceil(0.95 * len(req)) - 1],
                **power,
            )
            for k, v in values.items():
                near(row[k], v)
                near(file_row[k], v)
            g = phase, row["bucket"], row["goal"], row["arm"]
            check(row["round"] not in stats[g], "duplicate round")
            stats[g][row["round"]] = values
            if phase == "training":
                observed = training.pop((row["bucket"], row["arm"], row["round"]))
                near(observed["ms"], ms)
                near(observed["mj"], values["mj"])
                seq = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
                check(observed["samples"] == len(rows) and observed["sequence"] == seq, "observation drift")
            for r in req:
                logged = request_rows[request_index]
                request_index += 1
                match = r["ids"] == labels[r["clip"]]
                counts[phase] += 1
                matched[phase] += int(match)
                check(
                    str(match) == logged["match"]
                    and logged["route"] == r["route"]
                    and int(logged["clip"]) == r["clip"],
                    "request CSV drift",
                )
                near(logged["elapsedMS"], r["elapsedMS"])
                if phase == "evaluation":
                    check(r["route"] not in plan["failures"], "unqualified route")
                    if t["arm"] in ("frozen", "dynamic"):
                        duration = dataset["seconds"][r["clip"]]
                        bucket = (max(100, int(duration * 16000 + 0.5) // 160) + 799) // 800
                        has_plan = (bucket, r["route"], t["round"]) in qualified
                        check(has_plan == r["decision"]["calibrated"], "wrong coverage status")
                        check(has_plan or r["route"] == baseline, "unverified automatic route")
    check(
        not training and len(request_rows) == request_index and len(csv_rows) == record_index,
        "unmatched evidence",
    )
    check(len(stats) == len(result["summary"]), "unexpected number of groups")
    for group in result["summary"]:
        phase, bucket, goal, arm = [group[k] for k in ("phase", "bucket", "goal", "arm")]
        observations = stats[phase, bucket, goal, arm]
        check(set(observations) == {0, 1, 2}, "missing round")
        for key in observations[0]:
            rows = [r[key] for r in observations.values()]
            for f in (min, median, max):
                near(group[key][f.__name__], f(rows))
        if phase == "evaluation" and arm in {"frozen", "dynamic"}:
            metric = "ms" if goal == "performance" else "mj"
            direct = stats[phase, bucket, goal, "reference"]
            savings = [direct[i][metric] - observations[i][metric] for i in range(3)]
            for f in (min, median, max):
                near(group["pairedSaving"][f.__name__], f(savings))
            estimate = (
                math.ceil(result["calibrationCost"][metric] / median(savings)) if min(savings) > 0 else None
            )
            check(estimate == group["paybackRequests"], "amortization estimate changed")
        compared = {baseline} if phase == "training" else all_names
        check(set(group["gains"]) == compared, "missing control")
        for other in compared:
            base = stats[phase, bucket, goal, other]
            for k in ["ms", "mj"]:
                gains = [(base[i][k] - observations[i][k]) * 100 / base[i][k] for i in range(3)]
                for f in (min, median, max):
                    near(group["gains"][other][k][f.__name__], f(gains))
    check(counts == matched, f"accuracy gate failed {matched} / {counts}")
    return {"windows": record_index, "samples": power_counts, "matched": matched, "sha256": fingerprint}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--parent", type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(args.raw, args.report, args.parent), indent=2))
