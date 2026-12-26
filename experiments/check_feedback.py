"""Verify live window telemetry in a native Swift client, without a model download."""

import argparse
import math
import os
import subprocess
from pathlib import Path

from speech.host import Meter, environment, exclusive, load, meter, store


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder):
    report = load(folder / "feedback.json")
    rows = load(folder / "plan.json")["table"]["observations"]
    journal = Meter(folder / "power.jsonl")
    status = report["live"]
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
            subprocess.run(
                command,
                env=dict(os.environ, ADAPTIVE_POWER_FEEDBACK_DIR=str(directory)),
                timeout=240,
                check=True,
            )
    verify(directory)
