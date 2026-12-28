"""An explicitly separate worker and speaker panel for the placement follow-up."""

import argparse
import re
from collections import Counter
from pathlib import Path
from statistics import median

from host import load, store
from routing_calibration import combine
from routing_host import digest, require
from routing_report import (
    enrollment_cost,
    evaluate,
    exclusions,
    qualification,
    recorded,
    render_report,
)
from routing_sensitivity import spreadsheet
from routing_study import (
    ARMS,
    GOALS,
    RULES,
    check_panel,
    collect,
    design,
    reference,
    trial_key,
)


def contract(training, panel, earlier, worker):
    source = load(training / "sources.json")
    plan = training / "plan.json"
    frozen = combine(training, source, load(training / "selection.json"), source["pin"])
    require(frozen == load(plan)["table"] == load(training / "observations.json"), "calibration changed")
    require(
        re.fullmatch("[a-f0-9]{64}", worker) and worker != source["binary"], "expected a distinct release"
    )
    require([p["cohort"] for p in earlier] == ["primary", "replication"], "missing original panels")
    require(
        panel["cohort"] == "transfer" and Counter(panel["classes"]) == {i: 5 for i in range(1, 5)},
        "panel mix",
    )
    require(Counter(panel["sources"]) == {"dev-clean": 10, "dev-other": 5, "test-other": 5}, "archive mix")
    people, recordings = set(), {r["sha256"] for r in load(training / "inputs.json")}
    for p in [*earlier, panel]:
        check_panel(p)
        require(
            p["archives"] == panel["archives"]
            and p["trainingReaders"] == panel["trainingReaders"]
            and p["excludedAudio"] == panel["excludedAudio"]
            and not people.intersection(p["readers"])
            and not recordings.intersection(p["audio"]),
            "overlap or source change",
        )
        people.update(p["readers"])
        recordings.update(p["audio"])
    return {
        "version": 1,
        "pin": source["pin"],
        "calibrationWorker": source["binary"],
        "plan": digest(plan),
        "earlier": [p["inputDigest"] for p in earlier],
        "method": digest(Path(__file__).with_name("PLACEMENT.md")),
        "panel": panel,
        "design": {**design(plan, panel), "binary": worker},
    }


def experiment(args):
    chosen = load(args.panel)
    record = contract(args.training, chosen, list(map(load, args.earlier)), digest(args.binary))
    require(record["pin"] == args.pin, "different model")
    if args.action == "register":
        require(not args.registration.exists(), "already registered")
        args.registration.parent.mkdir(parents=True, exist_ok=True)
        store(args.registration, record)
        print("Registered", len(chosen["audio"]), "independent readers", digest(args.registration))
        return
    require(record == load(args.registration), "changed protocol, program, model or plan")
    manifest = load(args.audio / "manifest.json")
    require([manifest[k]["sha256"] for k in sorted(manifest)] == chosen["audio"], "recordings changed")
    args.output.mkdir(parents=True, exist_ok=True)
    spec = args.output / "design.json"
    if not spec.exists():
        store(args.output / "panel.json", chosen)
        (args.output / "plan.json").write_bytes((args.training / "plan.json").read_bytes())
        store(spec, record["design"])
    require(
        load(spec) == record["design"]
        and load(args.output / "panel.json") == chosen
        and digest(args.output / "plan.json") == record["plan"],
        "registered study changed",
    )
    truths = reference(args, chosen)
    collect(args, record["design"], chosen, truths)


def transitions(window):
    """Adjacent observations include the last warm request, never a previous process."""

    def preference(row):
        return row["route"].split("/", 1)[0]

    prior = preference(window["warmResults"][-1])
    moves = long_same = long_move = retained = switched = 0
    maximum = 0
    for item in window["results"]:
        current = preference(item)
        changed = current != prior
        moves += int(changed)
        prior = current
        ms = item["encoderMS"]
        maximum = max(maximum, ms)
        if ms > 1000:
            if changed:
                long_move += 1
            else:
                long_same += 1
        decision = item.get("decision", {})
        retained += int(decision.get("reason") == "retained placement across request classes")
        switched += int(decision.get("switched", False))
    return {
        "requests": len(window["results"]),
        "changes": moves,
        "unchanged": len(window["results"]) - moves,
        "longAfter": long_move,
        "longSame": long_same,
        "retained": retained,
        "withinClass": switched,
        "maxEncoderMS": maximum,
    }


def movement_summary(folder):
    panel = load(folder / "panel.json")
    outputs = []
    for group in load(folder / "design.json")["calls"]:
        for trial in group:
            data = recorded(folder, trial_key([trial]) + "-" + trial["arm"])
            batch = load(data / "evaluation.json")
            require(
                digest(data / "evaluation.json") == load(data / "verified.json")["batch"], "trace changed"
            )
            require(
                (batch.get("tracksPlacement") is True) == (panel["cohort"] == "transfer"), "policy mismatch"
            )
            [w] = batch["windows"]
            require(w["trial"] == {k: v for k, v in trial.items() if v is not None}, "schedule mismatch")
            outputs.append(
                dict(
                    panel=panel["cohort"],
                    goal=trial["goal"],
                    arm=trial["arm"],
                    round=trial["round"],
                    **transitions(w),
                )
            )
    summary = {}
    for objective in GOALS:
        summary[objective] = {}
        for arm in ARMS:
            rows = [r for r in outputs if r["goal"] == objective and r["arm"] == arm]
            require([r["round"] for r in rows] == list(range(RULES["pairedRounds"])), "missing rounds")
            summary[objective][arm] = {
                key: sum(r[key] for r in rows)
                for key in (
                    "requests",
                    "changes",
                    "unchanged",
                    "longAfter",
                    "longSame",
                    "retained",
                    "withinClass",
                )
            }
            summary[objective][arm].update(
                maxEncoderMS=max(r["maxEncoderMS"] for r in rows),
                medianChanges=median(r["changes"] for r in rows),
            )
    return outputs, summary


def analyze(args):
    pin = load(args.registration)
    source = args.training
    root = args.results
    originals = [load(o / "panel.json") for o in args.earlier]
    name = pin["design"]["binary"]
    record = contract(source, load(root / "panel.json"), originals, name)
    require(record == pin, "changed preregistration")
    for folder in args.earlier:
        require(
            digest(folder / "plan.json") == pin["plan"]
            and load(folder / "design.json")
            == {
                **design(folder / "plan.json", load(folder / "panel.json")),
                "binary": pin["calibrationWorker"],
            },
            "different original study",
        )
    table = load(source / "observations.json")
    data, rows, details = evaluate(
        root, args.vectors, source, table, load(source / "sources.json"), args.replay, registered_worker=name
    )
    excluded = []
    report = {
        "training": qualification(args.gates, source),
        "hardware": table["identity"]["hardware"],
        "protocol": RULES,
        "worker": name,
        "asset": pin["pin"],
        "calibrationWorker": pin["calibrationWorker"],
        "plan": pin["plan"],
        "observations": table["observations"],
        "enrollment": enrollment_cost(table["observations"]),
        "panels": {"transfer": data},
        "failures": {},
        "movements": {},
    }
    movements = []
    for folder in [*args.earlier, root]:
        items, stats = movement_summary(folder)
        report["movements"][items[0]["panel"]] = stats
        movements.extend(items)
    for folder in (args.vectors, root):
        excluded.extend(exclusions(folder))
        report["failures"][folder.name] = dict(
            Counter(load(f)["reason"] for f in folder.glob("*/discarded.json"))
        )
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    store(out / "study.json", report)
    for file, items in [
        ("windows", rows),
        ("requests", details),
        ("transitions", movements),
        ("excluded", excluded),
    ]:
        if items:
            spreadsheet(out / (file + ".csv"), items)
    render_report(report, out / "index.html")
    print(
        "Transfer",
        data["requests"],
        "requests",
        data["samples"],
        "samples,",
        len(movements),
        "transition windows",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    for verb in ("register", "run", "report"):
        cmd = modes.add_parser(verb)
        cmd.add_argument("--earlier", nargs=2, type=Path, required=True)
        keys = ["registration", "training"]
        if verb == "report":
            keys += ["output", "gates", "vectors", "results"]
            cmd.add_argument("--replay", type=Path)
        else:
            keys += ["binary", "panel"]
            cmd.add_argument("--pin", required=True)
        if verb == "run":
            keys += ["private", "model", "audio", "output"]
            cmd.add_argument("--attempts", type=int, default=5)
            cmd.set_defaults(until=None)
        for key in keys:
            cmd.add_argument("--" + key, type=Path, required=True)
    options = cli.parse_args()
    if options.action == "report":
        analyze(options)
    else:
        experiment(options)
