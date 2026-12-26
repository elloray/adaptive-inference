"""Check whether two independent calibrations of the same routes agree, without using test data."""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path
from statistics import median

from host import Meter, exclusive, load, store
from routing_calibration import combine
from routing_host import digest, require
from routing_study import GOALS, RULES, qualified


def spreadsheet(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(path, table, binary, evidence):
    # The diagnostic fit command reads observations and global failures only.
    # Require that no class-specific rejection was ever timed in this protocol.
    groups = {r["request"]["shape"][0] for r in table["observations"]}
    qualified_by_shape = {n: qualified(table, n) for n in groups}
    require(
        all(r["route"] in qualified_by_shape[r["request"]["shape"][0]] for r in table["observations"]),
        "ineligible training row",
    )
    if binary:
        with tempfile.TemporaryDirectory() as work, exclusive():
            raw = subprocess.check_output(
                [binary, "fit", path / "observations.json", Path(work) / "diagnostic.json"],
                text=True,
                timeout=60,
            )
        if evidence.exists():
            require(raw == evidence.read_text(), "changed native decision")
        else:
            evidence.write_text(raw)
    choices = {}
    for line in evidence.read_text().splitlines():
        shape, objective, route, reason = line.split(maxsplit=3)
        n = int(shape.removeprefix("[").removesuffix("]"))
        key = (n, objective)
        require(
            n in groups
            and route in qualified_by_shape[n]
            and objective in GOALS
            and key not in choices
            and reason,
            "invalid decision",
        )
        choices[key] = (route, reason)
    require(len(choices) == len(groups) * len(GOALS), "missing initial choices")
    return choices


def audit(path, label, binary, logs):
    index = load(path / "sources.json")
    plan = load(path / "plan.json")["table"]
    rebuilt = combine(path, index, load(path / "selection.json"), index["pin"])
    require(plan == rebuilt == load(path / "observations.json"), "plan differs from measured costs")
    design = load(path / "design.json")
    if binary:
        require(digest(binary) == index["binary"], "use the original measurement executable")
    choices = replay(path, plan, binary, logs / f"{label}.log")
    last = None
    windows = []
    for (_, name, spec), r in zip(design["trials"], plan["observations"], strict=True):
        folder = path / index["windows"][name]["folder"]
        require(
            r == load(folder / "verified.json")["record"] and spec["route"] == r["route"],
            "inconsistent calibration order",
        )
        tm = r["timing"]
        power = Meter(folder / "power.jsonl").range(tm["start"], tm["end"])
        windows.append(
            {
                "study": label,
                "class": r["request"]["shape"][0],
                "round": r["round"],
                "route": r["route"],
                "start": tm["start"],
                "end": tm["end"],
                "gapSeconds": tm["start"] - last if last else 0,
                "ms": r["ms"],
                "mj": r["mj"],
                **power,
            }
        )
        last = tm["end"]
    return plan, windows, choices


def compare(first, repeat):
    a, old_windows, old = first
    b, new_windows, new = repeat
    require(
        old.keys() == new.keys() and old_windows[-1]["end"] < new_windows[0]["start"],
        "changed keys or overlapping calibration",
    )
    require(
        all(a.get(k) == b.get(k) for k in ("identity", "rounds", "failures", "rejections", "baseline")),
        "changed plan scope",
    )
    rows = []
    for shape, goal in sorted(old):
        field = RULES["metrics"][goal]
        prev, old_reason = old[shape, goal]
        now, new_reason = new[shape, goal]
        costs = {
            route: median(r[field] for r in series) for route, series in qualified(b, shape).items()
        }
        rows.append(
            {
                "class": shape,
                "goal": goal,
                "metric": field,
                "first": prev,
                "repeat": now,
                "changed": prev != now,
                "firstReason": old_reason,
                "repeatReason": new_reason,
                "firstOnRepeat": costs[prev],
                "repeatOnRepeat": costs[now],
                "differencePercent": 100 * (costs[prev] - costs[now]) / costs[prev],
            }
        )
    return rows


def study(first, repeat, logs, binary=None):
    for name in ("design", "inputs", "selection", "vectors"):
        require(load(first / f"{name}.json") == load(repeat / f"{name}.json"), f"changed {name}")
    records = [
        audit(path, label, binary, logs) for label, path in (("first", first), ("repeat", repeat))
    ]
    rows = compare(*records)
    windows = [w for record in records for w in record[1]]
    panel = {
        "choices": rows,
        "maxGapSeconds": [max(w["gapSeconds"] for w in rec[1]) for rec in records],
        "changed": sum(r["changed"] for r in rows),
        "plans": [digest(path / "plan.json") for path in (first, repeat)],
    }
    return panel, windows


def analyze(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    panel, windows = study(args.first, args.repeat, args.logs or out, args.binary)
    spreadsheet(out / "calibration.csv", windows)
    spreadsheet(out / "choices.csv", panel["choices"])
    store(out / "sensitivity.json", panel)
    print(
        len(windows),
        "windows verified.",
        panel["changed"],
        "of",
        len(panel["choices"]),
        "choices changed.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "repeat", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--binary", type=Path, help="frozen SpeechLab used for calibration")
    cli.add_argument("--logs", type=Path, help="previously saved initial decisions for offline checks")
    opts = cli.parse_args()
    if not opts.binary and not opts.logs:
        cli.error("provide the worker or archived decision logs")
    analyze(opts)
