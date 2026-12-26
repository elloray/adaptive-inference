"""Verify live window telemetry in a native Swift client, without a model download."""

import argparse
import math
import os
import statistics
from pathlib import Path

from speech.host import Meter, environment, exclusive, load, meter, run_guarded, store


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder):
    report = load(folder / "feedback.json")
    rows = load(folder / "plan.json")["table"]["observations"]
    journal = Meter(folder / "power.jsonl")
    status = report["live"]
    if (folder / "test-guard.json").exists():
        guard = load(folder / "test-guard.json")
        require(guard["rc"] == 0 and not guard["reason"] and guard["samples"], "resource stop")
    require(report["calls"] == sum(report["routes"].values()), "request count")
    require(report["finalRelativeError"] < 0.005, "numeric mismatch")
    require(len(rows) == 6 and {x["route"] for x in rows} == {"host", "mps"}, "missing alternatives")
    require(status["observed"] + status["uncorroborated"] >= 3, "too few online windows")
    samples = report["readings"]
    require(
        len(samples) == len(rows) + sum(status[k] for k in ("observed", "uncorroborated", "ignored")),
        "power update count",
    )
    previous = 0
    for i, record in enumerate(samples):
        start, end = record["start"], record["end"]
        require(start >= previous and end > start and record["requests"] > 0, "window order")
        previous = end
        require(record["ms"] >= 2000 and abs(1000 * (end - start) - record["ms"]) <= 20, "timer mismatch")
        aligned = journal.range(start, end)
        require(
            aligned["samples"] == record["samples"] and math.isclose(aligned["chip"], record["watts"]),
            "power mismatch",
        )
        if i < len(rows):
            row = rows[i]
            require(row["timing"]["start"] == start and row["timing"]["end"] == end, "calibration time")
            require(
                row["requestCount"] == record["requests"] and row["samples"] == record["samples"],
                "calibration denominator",
            )
            require(math.isclose(row["mj"], aligned["chip"] * row["ms"]), "energy mismatch")
    require(sum(s["requests"] for s in samples[len(rows) :]) <= report["calls"], "double counting")
    if "injectedRoute" in report:
        initial = report["injectedRoute"]
        require(report["switches"] == len(report["changes"]) > 0, "missing switch record")
        first = report["changes"][0]
        require(initial in report["routes"] and first["decision"]["route"] != initial, "missing switch")
        require("sustained regression" in first["decision"]["reason"], "unexpected trigger")
        coverage = [w for w in samples[len(rows) :] if w["end"] < first["date"]]
        require(len(coverage) >= 3, "not enough prior evidence")
        next_route = first["decision"]["route"]
        require(first["decision"]["objective"] == "energy", "not using measured energy")
        require(first["decision"]["calibrated"] and first["decision"]["switched"], "unqualified switch")

        def expected(route, key):
            return statistics.median(r[key] for r in rows if r["route"] == route)

        cost = [w["ms"] / w["requests"] for w in coverage[-3:]]
        energy = [w["watts"] * ms for w, ms in zip(coverage[-3:], cost)]
        require(min(cost) > 1.12 * expected(initial, "ms"), "uncorroborated slowdown")
        require(min(energy) > 1.12 * expected(initial, "mj"), "insufficient energy regression")
        require(statistics.median(energy) > 1.08 * expected(next_route, "mj"), "insufficient margin")
        require(math.isclose(first["decision"]["estimatedMJ"], expected(next_route, "mj")), "stale plan")
        require(all(c["error"] < 0.005 for c in report["changes"]), "switch correctness")
    print(
        "Validated",
        len(rows),
        "paired calibration windows and",
        len(samples) - len(rows),
        "online windows with",
        sum(s["samples"] for s in samples),
        "samples",
        status,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--inject", action="store_true")
    cli.add_argument("--scratch", type=Path)
    cli.add_argument("--cache", type=Path)
    args = cli.parse_args()
    directory = args.output.resolve()
    if not args.verify:
        directory.mkdir(parents=True, exist_ok=False)
        command = [
            "swift",
            "test",
            "--disable-sandbox",
            "-c",
            "release",
            "--skip-build",
            "--no-parallel",
            "--filter",
            "realChipFeedbackOnEditableGraph",
        ]
        if args.scratch:
            command.extend(["--scratch-path", str(args.scratch)])
        if args.cache:
            command.extend(["--cache-path", str(args.cache)])
        with exclusive(), meter(directory, "power"):
            store(directory / "environment.json", environment())
            run_guarded(
                directory,
                "test",
                command,
                env=dict(
                    os.environ,
                    ADAPTIVE_POWER_FEEDBACK_DIR=str(directory),
                    ADAPTIVE_CONTROLLED_REGRESSION="1" if args.inject else "0",
                ),
                seconds=240,
                max_swap=512,
                max_rss=1200,
            )
    verify(directory)
