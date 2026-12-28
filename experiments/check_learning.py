"""Exercise model + goal in fresh Swift processes. Use only generated test fixtures."""

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from speech.host import Meter, exclusive, load, meter, store


def require(value, message):
    if not value:
        raise ValueError(message)


def audit_windows(directory):
    [file] = (directory / "bank").glob("*.json")
    plan = load(file)["table"]
    rows = plan["observations"]
    samples = Meter(directory / "power.jsonl")
    groups = {}
    for item in rows:
        t = item["timing"]
        require(t["warmups"] >= 12 and t["warmMS"] >= 450, "warmup")
        require(item["correct"] and item["ms"] * item["requestCount"] >= 2000, "window")
        observed = samples.range(t["start"], t["end"])
        require(
            observed["samples"] == item["samples"]
            and math.isclose(observed["chip"] * item["ms"], item["mj"]),
            "power mismatch",
        )
        bucket = groups.setdefault(item["route"], {})
        require(item["round"] not in bucket, "duplicate observation")
        bucket[item["round"]] = item["sequence"]
    require(plan["rounds"] == 3 and plan["baseline"] in groups and len(groups) >= 2, "missing comparisons")
    order = groups[plan["baseline"]]
    require(set(order) == {0, 1, 2} and all(v == order for v in groups.values()), "unpaired order")
    return file, plan, groups


def verify(directory):
    group = directory.name
    file, plan, groups = audit_windows(directory)
    rows = plan["observations"]
    if group == "pipeline":
        require("broken/cpu/cpu" in plan["failures"], "bad pipeline was accepted")
    if group in {"pipeline", "automatic"}:
        require({"two/cpu/gpu", "two/gpu/cpu"} <= groups.keys(), "missing mixed pipeline")
    if group == "automatic":
        raw = (directory / "graph.json").read_bytes()
        manifest = json.loads(raw)
        require(hashlib.sha256(raw).hexdigest() == plan["identity"]["model"], "graph digest changed")
        require(all("unit" not in v for v in manifest["variants"]), "manual function placement")
        require(
            all("units" not in s for p in manifest["pipelines"] for s in p["stages"]),
            "manual stage placement",
        )
        require({"whole/cpu", "whole/gpu", "two/system/system"} <= groups.keys(), "implicit route missing")
    if group == "language":
        require({"cpu/full", "cpu/fused", "mps/paged"} <= groups.keys(), "missing language routes")
    data = load(directory / "calls.json")
    for tag in ("empty", "wrong", "off", "train", "energy", "performance", "baseline"):
        r = data[tag]["receipt"]
        expected = {
            "empty": "baseline",
            "wrong": "invalidSamples",
            "off": "baseline",
            "train": "bundled",
            "baseline": "fixed",
        }.get(tag, "cached")
        require(r["planSource"] == expected, f"{tag} came from {r['planSource']}")
        d = r["decision"]
        if tag in {"train", "energy", "performance"}:
            goal = "performance" if tag == "performance" else "energy"
            require(d["route"] in groups and d["calibrated"] and d["objective"] == goal, "bad choice")
        else:
            require(d["route"] == plan["baseline"] and not d["calibrated"], "unqualified route")
        if group == "language":
            require(data[tag]["digest"] == data["baseline"]["digest"], "different generated tokens")
        else:
            require(0 <= data[tag]["relativeL2"] < 0.005, "graph result")
    require(data["energy"]["receipt"]["decision"] == data["train"]["receipt"]["decision"], "reload")
    stat = data["energy"]["plan"]
    require(all(data[n]["plan"] == stat for n in ("train", "performance")), "plan replaced")
    require(stat == hashlib.sha256(file.read_bytes()).hexdigest(), "installed bytes changed")
    result = {
        "windows": len(rows),
        "samples": sum(r["samples"] for r in rows),
        "qualified": sorted(groups),
        "exclusions": sorted(plan["failures"]),
        "firstLoadAndCallMS": data["train"]["totalMS"],
        **{g: data[g]["receipt"]["decision"]["route"] for g in ("energy", "performance")},
    }
    print(group, json.dumps(result, sort_keys=True), flush=True)
    return result


def check(args, group):
    dst = args.output / group
    if args.verify:
        verify(dst)
        return
    bank = dst / "bank"
    bank.mkdir(parents=True, exist_ok=False)
    env = {
        k: os.environ[k]
        for k in ("HOME", "CFFIXED_USER_HOME", "TMPDIR", "XDG_CACHE_HOME", "COREAI_JIT_CACHE_DIR")
        if k in os.environ
    }
    env.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin", ADAPTIVE_PLAN_DIRECTORY=str(bank.resolve()))

    def run(*cmd):
        t = time.perf_counter()
        p = subprocess.run([args.binary, *cmd], capture_output=True, timeout=600, env=env, check=False)
        require(not p.returncode, f"{cmd[0]} status {p.returncode}, {p.stderr[-240:]!r}")
        return p.stdout, (time.perf_counter() - t) * 1000

    with tempfile.TemporaryDirectory() as work, exclusive():
        root = Path(work)
        path = {
            "function": args.fixtures / "classifier.aimodel",
            "pipeline": args.fixtures / "pipeline",
            "automatic": args.fixtures / "pipeline",
            "language": args.text,
        }[group]
        require(
            sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) < 16 << 20, "tiny fixtures only"
        )
        model = root / path.name
        if path.is_file():
            shutil.copyfile(path, model)
        else:
            shutil.copytree(path, model, symlinks=True)
        if group == "automatic":
            source = model / "adaptive-graph.json"
            graph = load(source)
            graph["pipelines"] = [p for p in graph["pipelines"] if p["id"] == "two"]
            for variant in graph["variants"]:
                variant.pop("unit")
            for pipeline in graph["pipelines"]:
                for stage in pipeline["stages"]:
                    stage.pop("units")
            store(source, graph)
            shutil.copyfile(source, dst / "graph.json")
        sidecar = model / "adaptive-samples.json"
        if group == "language":
            batches = load(args.fixtures / "prompts.json")
            invoke = ["generate", model, "b v5 a v4 c v6 v7 v8", "--max", "3", "--token-fingerprint"]
            fixed = ["--route", "cpu/paged"]
        else:
            request = load(args.fixtures / "call.json")
            batches = load(args.fixtures / "calls.json")
            fixed = ["--unit", "system"]
            if group == "function":
                sidecar = root / (path.name + ".samples.json")
                expected = [v * 2 for v in request["inputs"]["x"]["values"]]
                key, shape = "twice", [1, 8, 7]
            else:
                fixed = ["--route", "whole"]
                request["entry"] = "classify"
                for batch in batches:
                    for case in batch["examples"] + batch["qualification"]:
                        case["entry"] = "classify"
                expected = struct.unpack("<40f", (model / "reference.f32").read_bytes())
                values = struct.unpack("<56f", (model / "input.f32").read_bytes())
                request["inputs"]["x"]["values"] = values
                key, shape = "scores", [1, 8, 5]
            store(root / "request.json", request)
            invoke = ["run", model, root / "request.json"]

        digest = json.loads(run("inspect", model)[0])["digest"]
        calls = {}

        def call(label, *options):
            report = root / (label + ".json")
            out, ms = run(
                *invoke,
                "--goal",
                "performance" if label == "performance" else "energy",
                "--report",
                report,
                *options,
            )
            r = load(report)
            item = {"totalMS": ms, "receipt": r.get("receipt", r)}
            if group == "language":
                item["digest"] = r["tokenDigest"]
                require(item["receipt"]["request"]["shape"] == [8], "unexpected prompt length")
            else:
                y = json.loads(out)[key]
                require(y["shape"] == shape and y["dtype"] == "float32", "output format")
                item["relativeL2"] = math.dist(expected, y["values"]) / max(math.hypot(*expected), 1e-12)
            plans = list(bank.glob("*.json"))
            require(len(plans) == int(label in {"train", "performance", "energy"}), "unexpected plan state")
            if plans:
                item["plan"] = hashlib.sha256(plans[0].read_bytes()).hexdigest()
            calls[label] = item
            store(dst / "calls.json", calls)

        call("empty")
        store(sidecar, {"version": 1, "model": "wrong", "batches": batches})
        call("wrong")
        store(sidecar, {"version": 1, "model": digest, "batches": batches})
        call("off", "--learning", "disabled")
        call("baseline", *fixed)
        with meter(dst, "power"):
            call("train", "--power-file", dst / "power.jsonl")
        # A cache hit must not consume samples or invoke the meter.
        store(sidecar, {})
        for goal in ("energy", "performance"):
            call(goal)
    store(dst / "verified.json", verify(dst))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--fixtures", type=Path)
    cli.add_argument("--text", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--group", nargs="+", choices=["function", "pipeline", "language", "automatic"])
    args = cli.parse_args()
    if not args.verify and not all((args.binary, args.fixtures, args.text)):
        cli.error("set --binary, --fixtures and --text to measure")
    for name in args.group or ["function", "pipeline", "language", "automatic"]:
        check(args, name)
