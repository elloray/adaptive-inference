"""Rebuild the routing study from raw logs. No model or power service is needed."""

import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import fmean, median

from host import Meter, load, store
from routing_calibration import combine
from routing_host import digest, require, verify_host
from routing_native import UNITS
from routing_sensitivity import spreadsheet, study
from routing_study import (
    ARMS,
    GOALS,
    LEGACY,
    ROUNDS,
    RULES,
    audit_batch,
    check_panel,
    design,
    qualified,
    trial_key,
)

PHASES = ("featureMS", "encoderMS", "prefillMS", "decodeMS")
COLUMNS = ("ms", "mj", "p95", "throughput", "chip", "cpu", "gpu", "ane", "mjPerToken", "edp")
TRACE = (*PHASES, "elapsedMS", "schedulerMS", "feedbackMS", "prefillCalls", "overlapMS", "tokens")


def stats(values):
    values = list(values)
    return {"median": median(values), "min": min(values), "max": max(values), "mean": fmean(values)}


def phases(rows):
    summary = {k: fmean(r.get(k, 0) for r in rows) for k in TRACE}
    summary.update(
        msPerToken=summary["decodeMS"] / summary["tokens"],
        otherMS=summary["elapsedMS"] - sum(summary[k] for k in PHASES),
        routes=dict(Counter(r["route"] for r in rows)),
        switches=sum(r.get("decision", {}).get("switched", False) for r in rows),
        n=len(rows),
    )
    return summary


def gains(control, subject):
    require(len(control) == len(subject) and all(t > 0 for t in control), "unpaired comparison")
    return [100 * (a - b) / a for a, b in zip(control, subject)]


def score(change, noise, different):
    """The unit of replication is one paired round, never a request or power sample."""
    require(len(change) == ROUNDS, "incomplete rounds")
    middle = median(change)
    mad = median(abs(x - middle) for x in change)
    floor = max(RULES["minimumPercent"], noise, mad)
    wins = sum(d > 0 for d in change)
    ordered = sorted(change)
    return {
        **stats(change),
        "rounds": change,
        "wins": wins,
        "noise": noise,
        "mad": mad,
        "threshold": floor,
        "range": [ordered[2], ordered[-3]],
        "differentRequests": different,
        "passes": bool(wins >= RULES["minimumWins"] and middle > floor and different),
    }


def compare(windows, traces):
    result = {}
    for control in RULES["comparisons"]:
        changed = sum(
            a["route"] != b["route"] for a, b in zip(traces[control], traces["dynamic"], strict=True)
        )
        result[control] = {}
        for label in ("ms", "mj", "p95"):
            values = {arm: [w[label] for w in rows] for arm, rows in windows.items()}
            floor = median(abs(v) for v in gains(values["manual"], values["fixed"]))
            result[control][label] = score(gains(values[control], values["dynamic"]), floor, changed)
    return result


def energy_factors(control, dynamic):
    """Split each W × ms difference at the midpoint. This is descriptive only."""
    duration, power, total = [], [], []
    for a, b in zip(control, dynamic, strict=True):
        require((a["round"], a["requests"]) == (b["round"], b["requests"]), "unpaired costs")
        duration.append((a["chip"] + b["chip"]) * (a["ms"] - b["ms"]) / 2)
        power.append((a["ms"] + b["ms"]) * (a["chip"] - b["chip"]) / 2)
        total.append(a["mj"] - b["mj"])
        require(math.isclose(total[-1], duration[-1] + power[-1], abs_tol=1e-8), "energy mismatch")
    return {"durationMJ": fmean(duration), "powerMJ": fmean(power), "savedMJ": fmean(total)}


def vector_evidence(root, panel, units, observed):
    entries = load(root / "vectors.json")
    inputs = load(root / "inputs.json")
    require([r["sha256"] for r in inputs] == panel["audio"], "changed vector inputs")
    require(len(entries) == len(inputs) and len(units) == len(entries), "missing vectors")
    for i, (row, item) in enumerate(zip(entries, inputs)):
        require(
            item["collection"] == row["collection"] == panel["cohort"]
            and row["clip"] == item["clip"] == i
            and row["windows"] == panel["classes"][i]
            and set(row["errors"]) == set(UNITS),
            "incorrect class or preference",
        )
        require(all(math.isfinite(v) and v >= 0 for v in row["errors"].values()), "invalid L2")
        require(
            all(row["errors"][u] < RULES["maxEncoderErrorExclusive"] for u in units[i]),
            "executed unqualified encoder",
        )
    raw = []
    for path in sorted(root.glob("vectors-*/verified.json")):
        file = path.parent / "errors.json"
        require(
            load(path)["results"] == digest(file)
            and load(path.parent / "vectors-guard.json")["rc"] == 0,
            "changed vector record",
        )
        raw.extend(load(file))
    require(raw == entries, "encoder summary changed")
    return {
        "checked": len(entries),
        "executed": sorted(observed),
        "maxError": {u: max(v["errors"][u] for v in entries) for u in UNITS},
        "maxUsedError": max(e["errors"][u] for i, e in enumerate(entries) for u in units[i]),
    }


def reference(root, panel, pin):
    link = load(root / "reference-index.json")
    folder = root / link["folder"]
    require(folder.parent == root and folder.name.startswith("truth-"), "invalid reference folder")
    verify_host(folder, "reference")
    source = folder / "reference.json"
    rec = load(source)
    truths = rec["rows"]
    require(
        rec["model"] == pin
        and digest(source) == link["sha256"]
        and [r["clip"] for r in truths] == list(range(len(panel["classes"])))
        and all(
            r["encoder"] == "system"
            and r["decoder"] == "ane"
            and r["prefill"] == "greedy"
            and r["tokens"] > 0
            and len(r["ids"]) == len(r["sequenceDigest"]) == 64
            and math.isclose(r["seconds"], panel["seconds"][r["clip"]])
            for r in truths
        ),
        "invalid reference",
    )
    edits = sum(r["errors"] for r in truths)
    words = sum(r["words"] for r in truths)
    require(edits == link["edits"] and words == link["words"] > 0, "WER mismatch")
    return truths, {"edits": edits, "words": words, "wer": 100 * edits / words}


def recorded(root, key):
    files = list(root.glob(key + "-*/verified.json"))
    require(len(files) == 1, f"expected a single verified window for {key}")
    require(not (files[0].parent / "discarded.json").exists(), "result was discarded")
    return files[0].parent


def feedback_trace(window):
    """Describe the latency observations. Native decision replay is authoritative."""
    state = {}
    seen = late = longest = revisits = 0
    for row in window["warmResults"] + window["results"]:
        decision = row.get("decision")
        if not decision:
            continue
        key = tuple(row["request"]["shape"])
        prior, streak = state.get(key, (None, 0))
        # Count only opportunities where the same class actually returned.
        revisits += streak >= 3
        if prior != row["route"]:
            streak = 0
        value = row.get("feedbackMS")
        if value is not None:
            require(
                decision["objective"] == "performance" and value > 0 and math.isfinite(value),
                "unexpected latency feedback",
            )
            slow = value > 1.12 * decision["estimatedMS"]
            seen += 1
            late += slow
            streak = streak + 1 if slow else 0
        else:
            streak = 0
        longest = max(longest, streak)
        state[key] = row["route"], streak
    return {
        "latencyObservations": seen,
        "aboveMargin": late,
        "longestStreak": longest,
        "afterStreak": revisits,
    }


def host_evidence(folder, hardware, window):
    """Report the original resource samples without selecting windows on cost."""
    machine = load(folder / "environment.json")
    require(
        machine["chip"] == hardware["chip"]
        and machine["memory"] == hardware["memory"]
        and machine["build"] == hardware["systemBuild"]
        and machine["arch"] == hardware["architecture"]
        and machine["intervalMS"] == 100
        and not machine["idleSubtracted"]
        and machine["warmTrimMS"] == RULES["headTrimMS"]
        and machine["tailTrimMS"] == RULES["tailTrimMS"]
        and machine["minimumSamples"] == RULES["minimumSamples"],
        "inconsistent host or meter",
    )
    for reading in (window["before"], window["after"]):
        require(
            all(reading[k] == hardware[k] for k in ("lowPower", "powerSource")),
            "power conditions changed",
        )
    guard = load(folder / "evaluation-guard.json")
    require(
        guard["fields"] == ["seconds", "rss", "swapGrowth", "available", "pressure"]
        and guard["samples"],
        "incomplete resource samples",
    )
    _, rss, swap, free, pressure = zip(*guard["samples"], strict=True)
    return {
        "hostCPU": median(x["cpu"] for x in load(folder / "background.json")),
        "peakMiB": max(rss) / 2**20,
        "maxSwapGrowthMiB": max(0, max(swap)) / 2**20,
        "minimumAvailableMiB": min(free) / 2**20,
        "maxPressure": max(pressure),
        "thermalBefore": window["before"]["thermal"],
        "thermalAfter": window["after"]["thermal"],
    }


def enrollment_cost(observations):
    """Timing and energy accounting here covers accepted formal calibration intervals only."""
    return {
        "windows": len(observations),
        "requests": sum(x["requestCount"] for x in observations),
        "samples": sum(x["samples"] for x in observations),
        "seconds": math.fsum(x["ms"] * x["requestCount"] / 1000 for x in observations),
        "joules": math.fsum(x["mj"] * x["requestCount"] / 1000 for x in observations),
    }


def read_window(root, trial, truths, spec, plan, classes, binary):
    key = trial_key([trial]) + "-" + trial["arm"]
    folder = recorded(root, key)
    source = folder / "evaluation.json"
    batch = load(source)
    metrics = audit_batch(folder, batch, [trial], truths, spec, plan, classes)
    require(len(metrics) == 1, "expected exactly one window")
    replay = None
    w = batch["windows"][0]
    if trial["arm"] in ("frozen", "dynamic"):
        replay = (folder / "decisions.log").read_text()
        expected = f"Verified {len(w['results'])} automatic decisions and {w['warmup']} warmup decisions"
        require(replay.strip() == expected, "missing or truncated replay")
        if binary:
            rechecked = subprocess.check_output(
                [binary, "decisions", source, root / "plan.json"], text=True, timeout=60
            )
            require(rechecked == replay, "decision replay changed")
    require(
        load(folder / "verified.json")
        == {
            "observed": metrics,
            "batch": digest(source),
            "power": digest(folder / "power.jsonl"),
            "replay": replay,
        },
        "evidence changed",
    )
    metric = metrics[0]
    metric.update(
        folder=folder.name,
        warmups=w["warmup"],
        warmMS=w["warmMS"],
        start=w["start"],
        end=w["end"],
        loadMS=batch["loadMS"],
        verificationMS=batch["verificationMS"],
        mjPerToken=metric["mj"] * metric["requests"] / sum(x["tokens"] for x in w["results"]),
        edp=metric["mj"] * metric["ms"],
        warmSwitches=phases(w["warmResults"])["switches"],
        **host_evidence(folder, plan["identity"]["hardware"], w),
        **feedback_trace(w),
    )
    return w, metric


def training_room(table, classes, registered):
    """What can picking a different route per class buy under the training medians alone?"""
    groups = {k: qualified(table, k) for k in sorted(set(classes))}
    summary = {}
    for goal, field in RULES["metrics"].items():
        costs = {
            k: {name: median(row[field] for row in records) for name, records in group.items()}
            for k, group in groups.items()
        }
        floor = fmean(min(costs[k].values()) for k in classes)
        fixed = registered["eligibleFixed"][goal]
        chosen = registered["bestFixed"][goal]
        summary[goal] = {
            "metric": field,
            "perClass": {k: min(c, key=c.get) for k, c in costs.items()},
            "lowest": floor,
            "comparisons": {
                arm: {"cost": fixed[name], "percent": gains([fixed[name]], [floor])[0]}
                for arm, name in (
                    ("reference", table["baseline"]),
                    ("manual", LEGACY),
                    ("challenger", chosen),
                )
            },
        }
    return summary


def evaluate(root, vectors, training, table, index, binary, *, registered_worker=None):
    panel = load(root / "panel.json")
    check_panel(panel)
    plan_file = root / "plan.json"
    require(digest(plan_file) == digest(training / "plan.json"), "changed plan")
    registered = load(root / "design.json")
    # A separately pinned follow-up may test new code with the unchanged training table.
    require((registered_worker is not None) == (panel["cohort"] == "transfer"), "worker scope")
    worker = index["binary"] if registered_worker is None else registered_worker
    require(registered == {**design(plan_file, panel), "binary": worker}, "changed design")
    truths, accuracy = reference(root, panel, index["pin"])
    logs = defaultdict(lambda: defaultdict(list))
    traces = defaultdict(lambda: defaultdict(list))
    all_rows = []
    observed = set()
    units = defaultdict(set)
    last = max(x["timing"]["end"] for x in table["observations"])
    for group in registered["calls"]:
        for position, trial in enumerate(group):
            w, cost = read_window(root, trial, truths, registered, table, panel["classes"], binary)
            require(last < w["start"], "window overlap or order changed")
            cost["gapSeconds"] = w["start"] - last
            last = w["end"]
            goal, arm = trial["goal"], trial["arm"]
            logs[goal][arm].append(cost)
            all_rows.append({"panel": panel["cohort"], "order": position, **cost})
            for item in w["warmResults"] + w["results"]:
                unit = item["route"].split("/")[0]
                units[item["clip"]].add(unit)
                observed.add(unit)
            traces[goal][arm].extend(w["results"])
    require(
        {p.parent for p in root.glob("*/evaluation.json") if (p.parent / "verified.json").exists()}
        == {root / row["folder"] for row in all_rows},
        "unexpected extra measurement",
    )
    gate = vector_evidence(vectors, panel, units, observed)
    summary = {}
    detail = []
    for goal in GOALS:
        require(set(logs[goal]) == set(ARMS), "missing arm")
        arms = {}
        for arm in ARMS:
            records = logs[goal][arm]
            require([r["round"] for r in records] == list(range(ROUNDS)), "rounds changed")
            trace = traces[goal][arm]
            classes = {}
            for size in sorted(set(panel["classes"])):
                local = [r for r in trace if panel["classes"][r["clip"]] == size]
                classes[str(size)] = phases(local)
            detail += [
                {
                    "panel": panel["cohort"],
                    "goal": goal,
                    "arm": arm,
                    "class": panel["classes"][r["clip"]],
                    "round": i // len(truths),
                    "clip": r["clip"],
                    "route": r["route"],
                    "switched": r.get("decision", {}).get("switched", False),
                    **{k: r.get(k) for k in TRACE},
                }
                for i, r in enumerate(trace)
            ]
            arms[arm] = {
                "stats": {key: stats(r[key] for r in records) for key in COLUMNS},
                "p95All": sorted(x["elapsedMS"] for x in trace)[math.ceil(len(trace) * 0.95) - 1],
                "phases": phases(trace),
                "classes": classes,
                "warmSwitches": sum(w["warmSwitches"] for w in records),
                "reasons": dict(Counter(r["decision"]["reason"] for r in trace if "decision" in r)),
                "windows": records,
            }
        summary[goal] = {
            "arms": arms,
            "paired": compare(logs[goal], traces[goal]),
            "energyFactors": {
                k: energy_factors(logs[goal][k], logs[goal]["dynamic"]) for k in RULES["comparisons"]
            },
        }
    return (
        {
            "panel": panel["cohort"],
            "clips": len(truths),
            "classes": dict(Counter(panel["classes"])),
            "totalSeconds": sum(panel["seconds"]),
            "tokens": sum(r["tokens"] for r in truths),
            "requests": sum(x["requests"] for x in all_rows),
            "warmups": sum(x["warmups"] for x in all_rows),
            "samples": sum(x["samples"] for x in all_rows),
            "windows": len(all_rows),
            "qualification": gate,
            "reference": accuracy,
            "fixed": registered["bestFixed"],
            "trainingRoom": training_room(table, panel["classes"], registered),
            "goals": summary,
        },
        all_rows,
        detail,
    )


def qualification(gates, training):
    for name in ("inputs", "vectors"):
        require(load(training / f"{name}.json") == load(gates / f"{name}.json"), "changed qualification")
    raw = []
    for f in sorted(gates.glob("vectors-*/verified.json")):
        require(load(f)["results"] == digest(f.parent / "errors.json"), "changed encoder evidence")
        raw.extend(load(f.parent / "errors.json"))
    require(raw == load(training / "vectors.json"), "changed vector evidence")
    groups = {}
    for which in load(training / "selection.json")["sets"]:
        key = str(which["length"])
        data = load(training / f"gate-{key}.json")
        raw = []
        n = len(which["examples"]) + len(which["qualification"])
        for f in sorted(gates.glob(f"probe-{key}-*/verified.json")):
            require(load(f)["results"] == digest(f.parent / "probe.json"), "changed probes")
            batch = load(f.parent / "probe.json")
            require(batch["model"] == load(training / "sources.json")["pin"], "changed model")
            offset = int(f.parent.name.split("-")[2])
            raw.extend({**r, "clip": r["clip"] + offset} for r in batch["rows"])
        require(
            raw == load(training / f"probes-{key}.json") and n == len(data["truth"]),
            "changed output gate",
        )
        vectors = [r for r in load(gates / "vectors.json") if r["collection"] == key]
        groups[key] = {
            "examples": len(which["examples"]),
            "reserved": len(which["qualification"]),
            "checks": len(raw),
            "rejected": data["rejected"],
            "maxError": {u: max(r["errors"][u] for r in vectors) for u in UNITS},
        }
    return groups


def render_report(report, path):
    template = Path(__file__).with_name("routing.html").read_text()
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    require(template.count("__DATA__") == 1, "missing template marker")
    path.write_text(template.replace("__DATA__", encoded))


def exclusions(source):
    """Keep aborted and contaminated attempts outside every objective summary."""
    failures = []
    for path in sorted(source.glob("*/discarded.json")):
        folder = path.parent
        require(not (folder / "verified.json").exists(), "ambiguous attempt")
        guard = next(folder.glob("*-guard.json"), None)
        status = load(guard) if guard else {}
        raw = folder / "evaluation.json"
        power = folder / "power.jsonl"
        row = {
            "stage": source.name,
            "attempt": folder.name,
            "reason": load(path)["reason"],
            "guard": status.get("reason"),
            "exitCode": status.get("rc"),
            "chip": None,
            "cpu": None,
            "gpu": None,
            "ane": None,
            "samples": None,
        }
        if raw.exists() and power.exists():
            windows = load(raw)["windows"]
            if len(windows) == 1:
                try:
                    readings = Meter(power).range(windows[0]["start"], windows[0]["end"])
                except ValueError:
                    row["samples"] = 0
                else:
                    for key in ("chip", "cpu", "gpu", "ane", "samples"):
                        row[key] = readings[key]
        failures.append(row)
    return failures


def check_schedule(windows, calibration):
    """The repeat can diagnose selection drift only after the held-out comparison."""
    require(
        all(a["end"] < b["start"] for a, b in pairwise(windows)),
        "changed evaluation order",
    )
    repeat = [w for w in calibration if w["study"] == "repeat"]
    require(windows and repeat and windows[-1]["end"] < repeat[0]["start"], "premature calibration")


def analyze(args):
    source = args.training
    index = load(source / "sources.json")
    table = combine(source, index, load(source / "selection.json"), index["pin"])
    require(
        table == load(source / "observations.json") == load(source / "plan.json")["table"],
        "unverified plan",
    )
    calibration = qualification(args.gates, source)
    report = {
        "hardware": table["identity"]["hardware"],
        "asset": index["pin"],
        "worker": index["binary"],
        "protocol": RULES,
        "training": calibration,
        "plan": digest(source / "plan.json"),
        "observations": table["observations"],
        "enrollment": enrollment_cost(table["observations"]),
        "panels": {},
        "failures": {},
    }
    used_readers = set()
    sources = [args.gates, source]
    used_items = {r["sha256"] for r in load(source / "inputs.json")}
    windows, traces = [], []
    require(len(args.results) == len(args.vectors), "missing validation data")
    for root, embeddings in zip(args.results, args.vectors):
        meta = load(root / "panel.json")
        cohort = meta["cohort"]
        require(
            cohort not in report["panels"]
            and not used_readers.intersection(meta["readers"])
            and not used_items.intersection(meta["audio"]),
            "overlapping split",
        )
        used_readers.update(meta["readers"])
        used_items.update(meta["audio"])
        sources.extend((root, embeddings))
        data, rows, details = evaluate(root, embeddings, source, table, index, args.replay)
        report["panels"][cohort] = data
        windows.extend(rows)
        traces.extend(details)
        print(
            cohort,
            data["requests"],
            "requests,",
            data["warmups"],
            "warmups,",
            data["samples"],
            "power samples",
        )
    if args.sensitivity:
        repeat, logs = args.sensitivity
        panel, calibration_rows = study(source, repeat, logs)
        check_schedule(windows, calibration_rows)
        require(panel == load(logs / "sensitivity.json"), "second calibration changed")
        report["repeatability"] = panel
        sources.append(repeat)
    rejected = []
    for folder in sources:
        rejected.extend(exclusions(folder))
        report["failures"][folder.name] = dict(
            Counter(load(f)["reason"] for f in folder.glob("*/discarded.json"))
        )
    outputs = args.output
    outputs.mkdir(exist_ok=True, parents=True)
    store(outputs / "study.json", report)
    if rejected:
        spreadsheet(outputs / "excluded.csv", rejected)
    spreadsheet(outputs / "windows.csv", windows)
    spreadsheet(outputs / "requests.csv", traces)
    render_report(report, outputs / "index.html")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("training", "gates", "output"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--results", type=Path, nargs="+", required=True)
    cli.add_argument("--vectors", type=Path, nargs="+", required=True)
    cli.add_argument("--replay", type=Path, help="also replay the decisions using SpeechLab")
    cli.add_argument("--sensitivity", type=Path, nargs=2, metavar=("REPEAT", "DIAGNOSTICS"))
    analyze(cli.parse_args())
