"""Reproducible, locked comparison using the offline two-layer Qwen2 fixture."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from adaptive_inference.hardware import exclusive, publish, resources
from adaptive_apple.benchmarks.power import integrate, monitor, read_log
from .qwen_check import DEVICES, LENGTHS, SEEDS
from .qwen_measure import PHASES


def environment():
    def cmd(*args):
        return subprocess.check_output(args, text=True, timeout=15).strip().splitlines()[0]

    return dict(hardware=cmd("sysctl", "-n", "machdep.cpu.brand_string"),
                memory=int(cmd("sysctl", "-n", "hw.memsize")), arch=platform.machine(),
                system=platform.mac_ver()[0], build=cmd("sw_vers", "-buildVersion"),
                sdk=cmd("xcrun", "--show-sdk-version"), python=platform.python_version(),
                packages={p: version(p) for p in ("torch", "transformers", "tokenizers", "safetensors",
                                                  "numpy", "pybind11", "coreai-core")},
                supply=cmd("pmset", "-g", "batt"), macmon=cmd("macmon", "--version") if shutil.which("macmon") else None,
                executor="native", idle_subtracted=False, ane_fp16="scaled residual x32 and tanh SiLU",
                threads=os.environ.get("OMP_NUM_THREADS", "default"),
                before=resources(), started=datetime.now(timezone.utc).isoformat())


def execute(module, args, env, timeout):
    """Do not publish absolute paths, model metadata or OS diagnostic dumps."""
    start = time.monotonic()
    try:
        p = subprocess.run([sys.executable, "-B", "-m", module, *map(str, args)], capture_output=True,
                           timeout=timeout, text=True, env=env)
    except subprocess.TimeoutExpired:
        return {"error": "worker timeout", "timeout": timeout}
    log = p.stderr
    record = dict(exit_code=p.returncode, seconds=time.monotonic()-start,
                  ane_compile_error=any(x in log for x in ("ANECCompile() FAILED", "Compiler internal error")))
    if p.returncode:
        # Keep the error class in shareable results. The full message is local.
        lines = log.strip().splitlines()
        reason = lines[-1] if lines else "no diagnostic"
        print(reason, file=sys.stderr, flush=True)
        record["error"] = reason.partition(":")[0][:100] if "/" not in reason else "worker failed"
    if record["ane_compile_error"]:
        record["error"] = "system reported an ANE compilation failure"
    return record


def compare(model, out, *, rounds=3, seconds=3.6, half=False):
    from adaptive_inference.planning import CANDIDATES, identity, create_plans
    if rounds < 3 or not 2 <= seconds <= 60:
        raise ValueError("use at least three rounds and windows of 2 to 60 seconds")
    out.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ, USE_OS_COREAI="1", COREAI_JIT_EXECUTOR="native", HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", COREAI_JIT_DRY_RUN="0", COREAI_JIT_CACHE_DIR=str(out / "assets"))
    env.pop("USE_LOCAL_COREAI", None)
    if os.getenv("COREAI_JIT_EXECUTOR", os.getenv("ADAPTIVE_JIT_EXECUTOR", "native")) != "native":
        raise ValueError("these comparisons require COREAI_JIT_EXECUTOR=native")
    if not model.is_dir():
        raise ValueError("provide a locally generated fixture")
    jobs = {k: v for k, v in CANDIDATES.items() if half or v[1] == "float32"}
    data = dict(schema=1, lengths=LENGTHS, seeds=SEEDS, rounds=rounds, seconds=seconds,
                candidates=jobs, diagnostics=[], failures=[], windows=[], complete=False)
    with exclusive():
        data["environment"] = environment()
        data["context"] = identity(model)
        active = []
        checks = {}
        reference = None
        for label, (device, dtype) in jobs.items():
            name = device + "-" + dtype
            target = out / (name + ".json")
            print("validate", name, flush=True)
            result = execute("experiments.qwen_check", [model, device, target, "--dtype", dtype], env, 180)
            if target.is_file():
                report = json.loads(target.read_text())
                sequences = [(c["seed"], c["length"], c["generated"], c["text"]) for c in report["cases"]]
                if label == "cpu/paged":
                    reference = sequences
                if (not report["qualified"] or len(report["cases"]) != len(LENGTHS)*len(SEEDS)
                        or not all(c["qualified"] for c in report["cases"]) or reference != sequences):
                    result.update(error="numerical or generation mismatch",
                                  max_error=max(max(c["max_relative_l2"].values()) for c in report["cases"]))
                if not result.get("error"):
                    checks[label] = target
                    active.append(label)
            else:
                result.setdefault("error", "missing validation report")
            data["diagnostics"].append(dict(result, candidate=label, stage="validation"))
            if result.get("error"):
                data["failures"].append(dict(candidate=label, stage="validation", **result))
        publish(out/"results.json", data)
        if not set(DEVICES).issubset({jobs[k][0] for k in active if jobs[k][1] == "float32"}):
            raise RuntimeError("an FP32 path failed the numerical gate")
        for stage, seed in zip(("calibrate", "evaluate"), SEEDS):
            raw = out / (stage + ".jsonl")
            batch = []
            with monitor(raw) as log:
                metering = ["--meter", log] if log is not None else []
                for i in range(rounds):
                    offset = i % len(active)
                    order = active[offset:] + active[:offset]
                    if stage == "evaluate":
                        order.reverse()
                    for label in order:
                        if shutil.disk_usage(out).free < 256 * 2**20:
                            raise OSError("insufficient free space")
                        name = f"{stage}-{i}-{checks[label].stem}"
                        print(name, flush=True)
                        record = out / (name + ".json")
                        result = execute("experiments.qwen_measure",
                                         [model, checks[label], record, seed, i, seconds, *metering],
                                         env, max(240, (seconds+20)*len(PHASES)*len(LENGTHS)+40))
                        data["diagnostics"].append(dict(result, candidate=label, stage=stage, round=i))
                        if result.get("error"):
                            data["failures"].append(dict(result, candidate=label, stage=stage, round=i))
                            publish(out/"results.json", data)
                            raise RuntimeError(f"unusable candidate {name}")
                        rows = json.loads(record.read_text())
                        if {(r["length"], r["phase"]) for r in rows} != {(n, p) for n in LENGTHS for p in PHASES}:
                            raise ValueError("worker returned incomplete measurements")
                        batch.extend(dict(r, candidate=label, stage=stage) for r in rows)
            samples = read_log(raw)
            for row in batch:
                row.update(integrate(row, samples))
            data["windows"].extend(batch)
            if stage == "calibrate":
                data["choices"] = create_plans(data, out / ".pending-plans")
            publish(out/"results.json", data)
        data["environment"]["after"] = resources()
        if data["context"] != identity(model):
            raise ValueError("model, operating system, supply or toolchain changed")
        data["complete"] = True
        publish(out/"results.json", data)
        # Never expose a partially evaluated plan in the public directory.
        from .qwen_report import audit
        audit(out, require_power=bool(data["environment"]["macmon"]), plans=out / ".pending-plans")
        (out / ".pending-plans").rename(out / "plans")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=3.6)
    parser.add_argument("--half", action="store_true", help="also test mixed-precision candidates")
    args = parser.parse_args()
    compare(args.model.resolve(), args.out.resolve(), rounds=args.rounds, seconds=args.seconds, half=args.half)
