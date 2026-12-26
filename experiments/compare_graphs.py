"""Exercise graph and device selection through the shipping Swift CLI, after isolated qualification."""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
from hashlib import sha256
from pathlib import Path

from fixtures import asset_hash
from speech.host import Meter, environment, exclusive, load, meter, run_guarded, store


def audit(out):
    table = load(out / "plan.json")["table"]
    rows = table["observations"]
    if table["rounds"] != 3 or table["failures"] or table.get("rejections"):
        raise ValueError("some registered variants failed native qualification")
    readings = Meter(out / "power.jsonl")
    last, seen, summaries = 0, {}, {}
    points = []
    for row in rows:
        t, name = row["timing"], row["route"]
        if t["warmups"] < 12 or t["warmMS"] < 450 or t["start"] <= last or not row["correct"]:
            raise ValueError("uncertified measurement")
        last = t["end"]
        duration = 1000 * (last - t["start"])
        delta = abs(row["ms"] * row["requestCount"] - duration)
        if duration < 1999.9 or delta > 20:
            raise ValueError("inconsistent monotonic and wall time")
        values = readings.range(t["start"], t["end"])
        if values["samples"] != row["samples"] or not math.isclose(
            values["chip"] * row["ms"], row["mj"], rel_tol=1e-8
        ):
            raise ValueError("power or clock mismatch")
        if seen.setdefault(row["round"], row["sequence"]) != row["sequence"]:
            raise ValueError("unmatched sequence")
        summaries.setdefault(name, []).append(row)
        points.append(
            dict(
                route=name,
                round=row["round"],
                requests=row["requestCount"],
                ms=row["ms"],
                mj=row["mj"],
                **values,
                **t,
            )
        )
    if {r["id"] for r in table["identity"]["routes"]} != set(summaries):
        raise ValueError("missing calibrated variants")
    result = {}
    for name, group in summaries.items():
        if [r["round"] for r in group] != [0, 1, 2]:
            raise ValueError("missing round")
        result[name] = {field: statistics.median(r[field] for r in group) for field in ("ms", "mj")}
    with (out / "windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=points[0].keys())
        writer.writeheader()
        writer.writerows(points)
    answers = load(out / "outputs.json")
    if len(answers) != len(summaries) + 2 or any(
        not 0 <= x["relativeL2"] < 0.005 or x["route"] not in summaries for x in answers
    ):
        raise ValueError("missing or inaccurate independent outputs")
    entries = {item["id"]: item for item in answers}
    ids = {f"fixed-{i}" for i in range(len(summaries))}
    if set(entries) != ids | {"performance", "energy"} or {entries[i]["route"] for i in ids} != set(result):
        raise ValueError("unpaired held-out routes")
    for mode in ("performance", "energy"):
        d = load(out / f"{mode}.json")["decision"]
        if entries[mode]["route"] != d["route"]:
            raise ValueError("held-out route differs from the decision")
        if not d["calibrated"] or d["objective"] != mode or d["route"] not in summaries:
            raise ValueError("automatic decision did not use this plan")
        for field in ("ms", "mj"):
            if not math.isclose(result[d["route"]][field], d["estimated" + field.upper()], rel_tol=1e-8):
                raise ValueError("decision estimate does not match real observations")
    result = {
        "variants": result,
        "windows": len(points),
        "samples": sum(r["samples"] for r in points),
        "calls": sum(r["requests"] for r in points),
        "heldOut": answers,
    }
    store(out / "audit.json", result)
    print(json.dumps(result, indent=2))


def compose(root, folder, attempts, n, baseline):
    allowed = {
        "original",
        "heads",
        "fused",
        "dynamic",
        "multi",
        *(f"{p}{size}" for p in ("q", "hq") for size in (128, 256, 512)),
    }
    selected = {}
    for path in attempts:
        for line in path.read_text().splitlines():
            item = json.loads(line)
            name, unit = item["kind"], item["device"]
            if name not in allowed or unit not in ("cpu", "system", "gpu", "ane") or item["length"] != n:
                raise ValueError("unexpected encoder trial")
            selected.setdefault((name, unit), []).append(item)
    candidates, failures = [], {}
    for (name, unit), rows in selected.items():
        identifier = name + "/" + unit
        filename = name + ".aimodel"
        asset = folder / filename
        seal = asset_hash(asset)
        if not all(
            r["status"] == "passed"
            and r["asset"] == seal
            and r["checks"] >= 3
            and r["exitCode"] == 0
            and 0 <= r["worst"] < 0.005
            for r in rows
        ):
            failures[identifier] = [r["status"] for r in rows]
            continue
        if not (root / filename).exists():
            if asset.is_dir():
                shutil.copytree(asset, root / filename)
            else:
                shutil.copyfile(asset, root / filename)
        candidates.append(
            {
                "id": identifier,
                "asset": filename,
                "entry": f"main_s{n}" if name == "multi" else "main",
                "unit": unit,
                "digest": seal,
            }
        )
    if len(candidates) < 2 or baseline not in {v["id"] for v in candidates}:
        raise ValueError("insufficient qualified variants or rejected reference")
    return {"function": "layer", "version": 1, "baseline": baseline, "variants": candidates}, failures


def run(args):
    import numpy as np
    from oracles import reference

    out, work = args.output, args.work
    out.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=False)
    n = args.length
    if not 1 <= n <= 4096:
        raise ValueError("bad length")
    manifest, failures = compose(work, args.assets, args.attempts, n, args.baseline)
    store(out / "environment.json", environment())
    store(out / "excluded.json", failures)
    file = work / "adaptive-graph.json"
    store(file, manifest)
    shutil.copyfile(file, out / file.name)
    digest = sha256(file.read_bytes()).hexdigest()

    def call(x):
        return {
            "entry": "layer",
            "inputs": {"x": {"shape": list(x.shape), "dtype": "float16", "values": x.ravel().tolist()}},
        }

    def save(path, obj):
        path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))

    # Additional inputs are disjoint from the initial isolated numerical gate.
    save(
        work / "calibration.json",
        [
            {
                "examples": [call(reference.inputs(n, 7001))],
                "qualification": [call(reference.inputs(n, 7002))],
            }
        ],
    )
    x = reference.inputs(n, 7003)
    save(work / "unseen.json", call(x))
    del x
    env = dict(os.environ)
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "USE_OS_COREAI", "USE_LOCAL_COREAI"):
        env.pop(k, None)
    with meter(out, "power"):
        run_guarded(
            out,
            "calibrate",
            [
                args.binary,
                "calibrate",
                work,
                work / "calibration.json",
                "--digest",
                digest,
                "--save",
                out / "plan.json",
                "--power-file",
                out / "power.jsonl",
            ],
            env=env,
        )
    truth = reference.forward(reference.inputs(n, 7003))
    answers = []

    def evaluate(label, *tail):
        output = run_guarded(
            out,
            label,
            [
                args.binary,
                "run",
                work,
                work / "unseen.json",
                "--digest",
                digest,
                "--report",
                out / (label + ".json"),
                *tail,
            ],
            env=env,
            capture=True,
            seconds=300,
        )
        y = json.loads(output)["y"]
        if y["shape"] != list(truth.shape) or y["dtype"] != "float16":
            raise ValueError("tensor contract")
        actual = np.asarray(y["values"], dtype=np.float32).reshape(truth.shape)
        err = float(np.linalg.norm(actual - truth) / max(np.linalg.norm(truth), 1e-12))
        d = load(out / (label + ".json"))["decision"]
        if not err < 0.005 or (tail[0] == "--route" and d["route"] != tail[1]):
            raise ValueError("unexpected result on held-out input")
        answers.append(
            {"id": label, "route": d["route"], "relativeL2": err, "output": sha256(output).hexdigest()}
        )
        store(out / "outputs.json", answers)

    for i, v in enumerate(manifest["variants"]):
        evaluate(f"fixed-{i}", "--route", v["id"])
    for goal in ("performance", "energy"):
        evaluate(goal, "--goal", goal, "--plan", out / "plan.json")
    audit(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--attempts", type=Path, nargs="+")
    cli.add_argument("--work", type=Path)
    cli.add_argument("--assets", type=Path)
    cli.add_argument("--length", type=int)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--baseline", default="original/ane")
    args = cli.parse_args()
    if args.audit:
        audit(args.output)
    else:
        if not (args.binary and args.assets and args.attempts and args.length and args.work):
            cli.error("provide --binary, --assets, --length, --work and --attempts")
        with exclusive():
            run(args)
