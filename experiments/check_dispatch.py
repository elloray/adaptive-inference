"""Use the same Swift client on multiple runtime revisions. Put experiments/speech on PYTHONPATH."""

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
from pathlib import Path

from host import Meter, load, meter, store
from routing_host import attempt, check_background, digest, measurement, require

MODELS = ("language", "function")
MODES = ("frozen", "dynamic")
REVISIONS = ("original", "timing", "current")
ARMS = tuple(f"{version}-{mode}" for mode in MODES for version in REVISIONS)
ROUNDS = len(ARMS)


def order(index):
    # Six complete rotations. The same six conditions occur once in each position.
    arms = ARMS[index:] + ARMS[:index]
    return list(arms)


def run(root, args, model, rnd):
    base = args.training / model / "bank"
    asset = args.text if model == "language" else args.fixtures / "classifier.aimodel"
    request = args.fixtures / "call.json"
    env = {
        k: os.environ[k]
        for k in ("TMPDIR", "HOME", "CFFIXED_USER_HOME", "XDG_CACHE_HOME", "COREAI_JIT_CACHE_DIR")
        if k in os.environ
    }
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
    with measurement(root):
        store(root / "order.json", order(rnd))
        with meter(root, "power"):
            for name in order(rnd):
                version, mode = name.split("-")
                command = [getattr(args, version), asset, base, request, root / (name + ".json"), mode]
                result = subprocess.run(command, env=env, capture_output=True, timeout=60, check=False)
                require(
                    not result.returncode, f"dispatch failed: {result.returncode} {result.stderr[-180:]!r}"
                )


def audit(root, model, rnd):
    samples = Meter(root / "power.jsonl")
    require(load(root / "order.json") == order(rnd), "order changed")
    result = []
    last = -math.inf
    for name in order(rnd):
        version, mode = name.split("-")
        [item] = load(root / f"{name}.json")
        n = item["count"]
        elapsed = item["ms"]
        start, end = item["started"], item["ended"]
        require(n > 0 and item["name"] == mode and start > last, "mismatched or overlapping window")
        require(item["warmMS"] >= 450 and item["warmups"] >= 12 and elapsed >= 2000, "short window")
        require(abs((end - start) * 1000 - elapsed) < 20, "timer disagreement")
        last = end
        require(sum(item["routes"].values()) == sum(item["reasons"].values()) == n, "lost decisions")
        require(0 < item["schedulingMS"] <= item["engineMS"] <= elapsed, "invalid engine costs")
        require(len(item["first"]) == 12, "missing trace")
        require(
            all(r["decision"]["calibrated"] and r["planSource"] == "cached" for r in item["first"]),
            "baseline fallback",
        )
        if mode == "frozen":
            require(item["switches"] == 0 and len(item["routes"]) == 1, "changed frozen route")
        if mode == "dynamic":
            for entry in item["first"]:
                service = entry["elapsedMS"] if version == "original" else entry["executionMS"]
                require(math.isclose(service, entry["feedbackMS"], abs_tol=1e-8), "feedback boundary")
        sample = samples.range(start, end)
        mean = elapsed / n
        result.append(
            dict(
                model=model,
                round=rnd,
                version=version,
                mode=mode,
                **sample,
                ms=mean,
                mj=sample["chip"] * mean,
                calls=n,
                switches=item["switches"],
                switchesPerK=1000 * item["switches"] / n,
                schedulingMS=item["schedulingMS"] / n,
                engineMS=item["engineMS"] / n,
            )
        )
    check_background(load(root / "background.json"))
    return result


def compare(rows):
    med = statistics.median
    output = {
        "windows": len(rows),
        "calls": sum(x["calls"] for x in rows),
        "samples": sum(x["samples"] for x in rows),
    }
    for model in MODELS:
        for mode in MODES:
            groups = {
                version: sorted(
                    (
                        r
                        for r in rows
                        if r["model"] == model and r["mode"] == mode and r["version"] == version
                    ),
                    key=lambda r: r["round"],
                )
                for version in REVISIONS
            }
            unit = {}
            output[model + "-" + mode] = unit
            for key, series in groups.items():
                require([x["round"] for x in series] == list(range(ROUNDS)), "round coverage")
                unit[key] = {
                    m: med(r[m] for r in series) for m in ("ms", "mj", "chip", "schedulingMS", "switchesPerK")
                }
            for key in ("timing", "current"):
                for m in ("ms", "mj"):
                    gains = [100 * (1 - new[m] / old[m]) for old, new in zip(groups["original"], groups[key])]
                    unit[key][m + "Savings"] = {
                        "median": med(gains),
                        "min": min(gains),
                        "max": max(gains),
                        "wins": sum(v > 0 for v in gains),
                    }
    return output


def study(args):
    dst = args.output
    if not args.verify:
        dst.mkdir(parents=True, exist_ok=True)
        inventory = {v: digest(getattr(args, v)) for v in REVISIONS}
        for name in MODELS:
            [path] = (args.training / name / "bank").glob("*.json")
            inventory[name] = digest(path)
        inventory["client"] = digest(Path(__file__).with_name("Dispatch.swift"))
        if (dst / "inputs.json").exists():
            require(inventory == load(dst / "inputs.json"), "changed clients or plans")
        else:
            store(dst / "inputs.json", inventory)
    records = []
    for rnd in range(ROUNDS):
        for model in MODELS[:: (1 if rnd % 2 == 0 else -1)]:
            label = f"{model}-{rnd:02}"
            if args.verify:
                [success] = dst.glob(label + "-*/verified.json")
                entries = audit(success.parent, model, rnd)
                require(load(success) == entries, "audit drift")
            else:

                def measure(root, model=model, rnd=rnd):
                    run(root, args, model, rnd)

                def review(root, model=model, rnd=rnd):
                    return audit(root, model, rnd)

                _, entries = attempt(dst, label, measure, review, attempts=14)
            records.extend(entries)
    result = compare(records)
    if args.verify:
        require(load(dst / "summary.json") == result, "aggregate drift")
        with (dst / "windows.csv").open(newline="") as file:
            require(
                list(csv.DictReader(file)) == [{k: str(v) for k, v in r.items()} for r in records],
                "CSV drift",
            )
    else:
        store(dst / "summary.json", result)
        with (dst / "windows.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--verify", action="store_true")
    for option in (*REVISIONS, "training", "fixtures", "text"):
        cli.add_argument("--" + option, type=Path)
    args = cli.parse_args()
    if not args.verify and not all(getattr(args, n) for n in (*REVISIONS, "training", "fixtures", "text")):
        cli.error("specify binaries, plans and synthetic fixtures")
    study(args)
