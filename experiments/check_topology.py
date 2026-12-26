"""Exercise single-asset discovery in native Swift. Python builds only the synthetic fixtures."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Annotated

from check_learning import audit_windows
from speech.host import exclusive, load, meter, run_guarded, store


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_asset(root, name):
    """No entry sequence, placement, calibration costs or other files in the model directory."""
    os.environ.setdefault("USE_OS_COREAI", "1")
    import numpy as np
    from coreai import authoring as ai
    from coreai.runtime import AIModelAssetMetadata

    def tensor(width, label=None):
        return Annotated[ai.Value, ai.TensorType((1, 16, width), np.float32, name=label)]

    dest = root / name
    dest.mkdir()
    folder = dest / "model"
    folder.mkdir()
    file = folder / "network.aimodel"
    rng = np.random.default_rng(907)
    if name == "nonlinear":
        with ai.Module.create() as module:

            @ai.graph
            def prepare(signal: tensor(8)) -> tensor(8, "pair"):
                return ai.add(signal, signal)

            @ai.graph
            def transform(pair: tensor(8)) -> tensor(8, "curve"):
                return ai.silu(pair)

            # Same names and shape as transform, deliberately incorrect math.
            @ai.graph
            def broken(pair: tensor(8)) -> tensor(8, "curve"):
                return ai.add(pair, pair)

            @ai.graph
            def predict(signal: tensor(8)) -> tensor(8, "curve"):
                return ai.silu(ai.add(signal, signal))

        entry, key, width, output = "predict", "signal", 8, "curve"
        parts = ["transform", "broken", "prepare"]

        def reference(x):
            z = x + x
            return z / (1 + np.exp(-z))

    elif name == "branched":
        gate_matrix = rng.standard_normal((1, 8, 8), dtype=np.float32) / np.float32(3)
        value_matrix = rng.standard_normal((1, 8, 8), dtype=np.float32) / np.float32(3)
        with ai.Module.create() as module:

            @ai.graph
            def join(x: tensor(8), value: tensor(8), scale: tensor(8)) -> tensor(8, "result"):
                return ai.add(x, ai.mul(value, scale))

            @ai.graph
            def project(x: tensor(8), bias: tensor(1)) -> tensor(8, "value"):
                return ai.broadcasting_add(ai.batch_matmul(x, value_matrix), bias)

            @ai.graph
            def gate(x: tensor(8)) -> tensor(8, "scale"):
                return ai.silu(ai.batch_matmul(x, gate_matrix))

            @ai.graph
            def predict(x: tensor(8), bias: tensor(1)) -> tensor(8, "result"):
                value = ai.broadcasting_add(ai.batch_matmul(x, value_matrix), bias)
                scale = ai.silu(ai.batch_matmul(x, gate_matrix))
                return ai.add(x, ai.mul(value, scale))

        entry, key, width, output = "predict", "x", 8, "result"
        parts = ["join", "project", "gate"]

        def reference(pair):
            x, bias = pair
            z = x @ gate_matrix
            return x + (x @ value_matrix + bias) * (z / (1 + np.exp(-z)))

    else:
        left = rng.standard_normal((1, 12, 24), dtype=np.float32) / np.float32(4)
        right = rng.standard_normal((1, 24, 7), dtype=np.float32) / np.float32(5)
        with ai.Module.create() as module:

            @ai.graph
            def finalise(mixed: tensor(24)) -> tensor(7, "score"):
                return ai.batch_matmul(mixed, right)

            @ai.graph
            def encode(x: tensor(12)) -> tensor(24, "features"):
                return ai.batch_matmul(x, left)

            @ai.graph
            def activation(features: tensor(24)) -> tensor(24, "mixed"):
                return ai.silu(features)

            @ai.graph
            def extract(x: tensor(12)) -> tensor(7, "score"):
                return ai.batch_matmul(ai.silu(ai.batch_matmul(x, left)), right)

        entry, key, width, output = "extract", "x", 12, "score"
        parts = ["finalise", "encode", "activation"]

        def reference(x):
            z = x @ left
            return (z / (1 + np.exp(-z))) @ right

    def call():
        x = rng.standard_normal((1, 16, width), dtype=np.float32)
        values = {"shape": list(x.shape), "dtype": "float32", "values": x.flatten().tolist()}
        inputs = {key: values}
        if name == "branched":
            bias = rng.standard_normal((1, 16, 1), dtype=np.float32)
            inputs["bias"] = {
                "shape": list(bias.shape),
                "dtype": "float32",
                "values": bias.flatten().tolist(),
            }
            return {"entry": entry, "inputs": inputs}, (x, bias)
        return {"entry": entry, "inputs": inputs}, x

    samples = {"version": 1, "batches": [{"examples": [call()[0]], "qualification": [call()[0]]}]}
    composition = {"version": 1, "entry": entry, "parts": parts}
    meta = AIModelAssetMetadata()
    meta.set_custom("adaptive.composition", json.dumps(composition))
    meta.set_custom("adaptive.samples", json.dumps(samples))
    ai.AIProgram(module).save_asset(file, metadata=meta)
    request, x = call()
    store(dest / "call.json", request)
    store(dest / "expected.json", {output: reference(x).tolist()})
    store(dest / "contract.json", composition)
    require(list(folder.iterdir()) == [file], "unexpected model sidecar")
    print("Authored", name, entry, parts, flush=True)


def validate(directory):
    file, plan, measured = audit_windows(directory)
    inspection = load(directory / "inspection.json")
    identity, rows = plan["identity"], plan["observations"]
    require(identity["model"] == inspection["digest"], "model changed")
    require(identity["routes"] == inspection["candidates"], "route set changed")
    require(identity["revision"] in {"composable-1", "composable-2"}, "expected composable program")
    require(plan["baseline"] == "system", "reference")
    paths = {r["id"]: [s["name"] for s in r["stages"]] for r in identity["routes"] if len(r["stages"]) > 1}
    rejected = {x["route"] for x in plan.get("rejections", [])}
    require(0 < len(paths) <= 16 and len(measured.keys() & paths.keys()) > 0, "no measured path")
    require(not (rejected & measured.keys()), "rejected path timed")
    require(set(paths) <= measured.keys() | rejected | plan["failures"].keys(), "missing candidate")
    contract = load(directory / "contract.json")
    require(set(contract) == {"version", "entry", "parts"}, "unexpected schedule")
    require(all(v["request"]["phase"] == "function/" + contract["entry"] for v in rows), "cross-entry")
    bad = {name for name, calls in paths.items() if "broken" in calls}
    if directory.name == "nonlinear":
        require(bad and bad <= rejected, "wrong function passed qualification")
        require(all(v in (["prepare", "transform"], ["prepare", "broken"]) for v in paths.values()), "joins")
    elif directory.name == "branched":
        require(
            identity["revision"] == "composable-2"
            and all(v == ["gate", "project", "join"] for v in paths.values()),
            "fork and join",
        )
        require(all(v["request"]["shape"] == [4, 1, 16, 1, 4, 1, 16, 8] for v in rows), "public input order")
    else:
        require(all(v == ["encode", "activation", "finalise"] for v in paths.values()), "three-way joins")
    calls = load(directory / "calls.json")
    require(calls["blocked"]["requiresPlan"] and calls["blocked"]["wrongEntry"], "forced bad chain")
    if bad:
        require(calls["blocked"]["rejected"], "forced a failed chain")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    for label, src in [
        ("off", "baseline"),
        ("direct", "fixed"),
        ("train", "bundled"),
        ("performance", "cached"),
        ("energy", "cached"),
        ("mixed", "explicit"),
        ("other", "cached"),
    ]:
        entry = calls[label]
        receipt = entry["receipt"]
        require(receipt["planSource"] == src, f"{label} plan source")
        dec = receipt["decision"]
        if label in ("off", "direct", "other"):
            require(dec["route"] == "system" and not dec["calibrated"], "unqualified route")
        if label in ("train", "performance", "energy"):
            objective = "performance" if label == "performance" else "energy"
            require(
                dec["route"] in measured and dec["calibrated"] and dec["objective"] == objective, "objective"
            )
        if label == "mixed":
            route = dec["route"]
            require(route in paths and route in measured and len(set(route.split("/")[1:])) > 1, "wrong cut")
        require(
            entry.get("plan") == (None if src in ("baseline", "fixed") else digest), "unexpected plan write"
        )
        if label != "other":
            require(0 <= entry["relativeL2"] < 0.005, "third input mismatch")
        else:
            require(receipt["request"]["phase"] != rows[0]["request"]["phase"], "same entry")
            require(entry["matchesReference"], "unseen entry changed")
    require(
        calls["train"]["receipt"]["decision"] == calls["energy"]["receipt"]["decision"],
        "changed choice on reload",
    )
    guard = load(directory / "enroll-guard.json")
    require(guard["rc"] == 0 and not guard["reason"], "worker interrupted")
    return {
        "windows": len(rows),
        "samples": sum(item["samples"] for item in rows),
        "derived": len(paths),
        "measuredChains": len(measured.keys() & paths.keys()),
        "rejectedBadMath": len(bad),
        "maxIndependentError": max(e["relativeL2"] for e in calls.values() if "relativeL2" in e),
        "coldLoadAndCallMS": calls["train"]["totalMS"],
        **{g: calls[g]["receipt"]["decision"]["route"] for g in ("energy", "performance", "mixed")},
    }


def validate_outputs(root, file):
    """Use only the third, synthetic fixture output. Never infer a route from its name."""
    plan, _, groups = audit_windows(root)
    record = load(file)
    require(record["plan"] == hashlib.sha256(plan.read_bytes()).hexdigest(), "plan changed")
    require(record["cases"].keys() == groups.keys(), "not every measured candidate was checked")
    errors = {}
    for route, row in record["cases"].items():
        receipt = row["receipt"]
        require(
            receipt["planSource"] == "explicit" and receipt["decision"]["route"] == route,
            "forced route changed",
        )
        errors[route] = relative(row["output"], record["expected"])
        require(errors[route] < 0.005, f"independent output mismatch for {route}")
    return {"checked": len(errors), "maximumRelativeL2": max(errors.values())}


def relative(y, expected):
    [output] = expected
    matrix = expected[output][0]
    shape = [1, len(matrix), len(matrix[0])]
    values = [x for row in matrix for x in row]
    require(
        list(y) == [output] and y[output]["shape"] == shape and y[output]["dtype"] == "float32",
        "output contract",
    )
    return math.dist(y[output]["values"], values) / max(math.hypot(*values), 1e-12)


def exercise(args, name):
    out = args.output / name
    bank = out / "bank"
    if not args.recheck:
        bank.mkdir(parents=True, exist_ok=False)
    env = {
        k: os.environ[k]
        for k in ("HOME", "CFFIXED_USER_HOME", "TMPDIR", "XDG_CACHE_HOME", "COREAI_JIT_CACHE_DIR")
        if k in os.environ
    }
    env.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin", ADAPTIVE_PLAN_DIRECTORY=str(bank.resolve()))
    folder = args.fixtures / name
    model = folder / "model" / "network.aimodel"
    if not folder.exists() and not args.recheck:
        make_asset(args.fixtures, name)
    require(list(model.parent.iterdir()) == [model], "sidecar present")
    expected = load(folder / "expected.json")
    source = folder / "call.json"
    contract = load(folder / "contract.json")
    calls = {}

    def invoke(*cmd, fail=None):
        p = subprocess.run([args.binary, *cmd], capture_output=True, timeout=60, env=env, check=False)
        if fail is not None:
            require(
                p.returncode > 0 and not p.stdout and fail in p.stderr,
                f"unexpected refusal: {p.stderr[-180:]!r}",
            )
            return True
        require(not p.returncode, f"{cmd[0]} status {p.returncode}: {p.stderr[-200:]!r}")
        return p.stdout

    inspect = json.loads(invoke("inspect", model))
    if args.recheck:
        # Keep the original timing bank immutable. Save only generated fixture outputs.
        require(validate(out) == load(out / "verified.json"), "timing data changed")
        require(inspect == load(out / "inspection.json"), "resolved a different model")
        plan, _, groups = audit_windows(out)
        target = out / "independent.json"
        require(not target.exists(), "would replace a previous audit")
        audit = {"plan": hashlib.sha256(plan.read_bytes()).hexdigest(), "expected": expected, "cases": {}}
        for index, route in enumerate(sorted(groups)):
            report = folder / f"report-{index}.json"
            reply = invoke("run", model, source, "--route", route, "--plan", plan, "--report", report)
            audit["cases"][route] = {"output": json.loads(reply), "receipt": load(report)}
        store(target, audit)
        return
    store(out / "contract.json", contract)
    store(out / "inspection.json", inspect)

    def call(label, *flags, request=source, previous=None):
        report = out / (label + ".json")
        cmd = [
            "run",
            model,
            request,
            "--goal",
            "performance" if label == "performance" else "energy",
            "--report",
            report,
            *flags,
        ]
        start = time.monotonic()
        if label == "train":
            reply = run_guarded(
                out,
                "enroll",
                [args.binary, *cmd],
                seconds=610,
                max_swap=512,
                max_rss=1250,
                env=env,
                capture=True,
            )
        else:
            reply = invoke(*cmd)
        item = {"receipt": load(report), "totalMS": (time.monotonic() - start) * 1000}
        if previous is not None:
            item["matchesReference"] = json.loads(reply) == json.loads(previous)
        else:
            item["relativeL2"] = relative(json.loads(reply), expected)
        files = list(bank.glob("*.json"))
        if files:
            [plan] = files
            item["plan"] = hashlib.sha256(plan.read_bytes()).hexdigest()
        calls[label] = item
        store(out / "calls.json", calls)

    call("off", "--learning", "disabled")
    call("direct", "--unit", "system")
    with meter(out, "power"):
        call("train", "--power-file", out / "power.jsonl")
    [plan] = bank.glob("*.json")
    call("performance")
    call("energy")
    table = load(plan)["table"]
    options = sorted(
        {row["route"] for row in table["observations"] if len(set(row["route"].split("/")[1:])) > 1}
    )
    require(options, "no qualified mixed route")
    chain = options[0]
    call("mixed", "--route", chain, "--plan", plan)
    first = next(v for v in inspect["candidates"] if v["id"] == chain)["stages"][0]["name"]
    other = folder / "other.json"
    inputs = next(item["inputs"] for item in inspect["programs"][0]["entries"] if item["name"] == first)
    given = load(source)["inputs"]
    store(other, {"entry": first, "inputs": {k: given[k] for k in inputs}})
    call("other", request=other, previous=invoke("run", model, other, "--unit", "system"))
    rejected = [v["id"] for v in inspect["candidates"] if any(t["name"] == "broken" for t in v["stages"])]
    reason = b"unqualified composed route"
    blocked = {
        "requiresPlan": invoke("run", model, source, "--route", chain, fail=reason),
        "wrongEntry": invoke("run", model, other, "--route", chain, "--plan", plan, fail=b"unavailable"),
    }
    if rejected:
        blocked["rejected"] = invoke(
            "run", model, source, "--route", rejected[0], "--plan", plan, fail=reason
        )
    store(out / "calls.json", dict(calls, blocked=blocked))
    store(out / "verified.json", validate(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--fixtures", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--recheck", action="store_true", help="Run each qualified route on a held-out input")
    cli.add_argument("--group", nargs="+", choices=["nonlinear", "features", "branched"])
    args = cli.parse_args()
    if not args.verify:
        if not (args.binary and args.fixtures):
            cli.error("set --binary and --fixtures")
        args.fixtures.mkdir(parents=True, exist_ok=True)
    for name in args.group or ["nonlinear", "features", "branched"]:
        if not args.verify:
            with exclusive():
                exercise(args, name)
        result = validate(args.output / name)
        require(load(args.output / name / "verified.json") == result, "unexpected summary")
        extra = args.output / name / "independent.json"
        if extra.exists():
            result["independent"] = validate_outputs(args.output / name, extra)
        print(name, json.dumps(result, sort_keys=True), flush=True)
