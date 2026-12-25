"""Measure request reuse, input binding and immutable snapshots separately from profiling."""
import argparse
import asyncio
import json
from pathlib import Path
import resource
import shutil
import statistics
import subprocess
import sys
import time

from adaptive_apple.coreai import Runtime
from adaptive_apple.layout import Layout
from adaptive_apple.reuse import RequestScope
from .benchmark import environment, write
from .measure import window
from .power import exclusive, integrate, monitor, read_log
from .probes import graph


async def worker(case, seed):
    import numpy as np
    from .graphs import graph as layer
    from .reference import error, forward, inputs
    j = Runtime(device="ane")
    meta = dict(executor=j.executor)
    if case in ("mutable", "frozen"):
        g = layer(33, "original")
        if case == "frozen":
            g = g.freeze()
        # Verify the same memory-cached kernel on every compilation.
        k, _ = await j.compile(g, options={"variant": "original"})
        host = inputs(33, seed)

        async def call():
            hit, source = await j.compile(g, options={"variant": "original"})
            if source != "memory" or hit is not k:
                raise ValueError("unexpected memory cache miss")
            return (await j.launch(k, {"x": host}))["y"]

        expected = forward(host)
    else:
        dims = (1, 32, 1, 65)
        rng = np.random.default_rng(seed)
        x = rng.integers(-32, 32, size=(*dims[:-1], 130)).astype(np.float16)[..., ::-2]
        if case in ("reuse", "recompute"):
            k, _ = await j.compile(graph("shared", dims))
            scope = RequestScope()
            queries = [rng.integers(-32, 32, size=dims).astype(np.float16) for _ in range(3)]
            rev = str(k.path) + k.device

            async def encode(args):
                return (await j.launch(k, args, entry="encode"))["features"]

            async def call():
                scope.clear()
                scope.bind("x", x)
                outputs = []
                for query in queries:
                    f = (await scope.pure("features", rev, ["x"], encode)
                         if case == "reuse" else await encode({"x": x}))
                    outputs.append((await j.launch(k, {"features": f, "query": query}, entry="head"))["y"])
                return outputs

            expected = [x*x+query for query in queries]
        else:
            layout = dict(allocation="IOSurface", alignments=[1, 1, 1, 32, 1], interleave=[1, 1, 1, 1])
            constrained = case.startswith("constrained")
            constraints = {"main": {"x": layout}} if constrained else None
            k, _ = await j.compile(graph("twice", dims, constraints=constraints))
            modes = ("descriptor", "io_surface", "metal")
            mode = case if case in modes else "io_surface" if case == "constrained_io" else "bytes"
            if case == "continuous":
                x = np.ascontiguousarray(x)
            t = time.perf_counter()
            bound = j.bind(k, {"x": x}, mode=mode)["x"]
            meta.update(method=bound.method, packed=bound.packed,
                        sample_bind_ms=(time.perf_counter()-t)*1000, strides=Layout.inspect(bound.value).strides)

            async def call():
                value = bound.value if case == "resident" else j.bind(k, {"x": x}, mode=mode)["x"].value
                return (await j.launch(k, {"x": value}))["y"]

            expected = x+x
    seen = await call()
    if case in ("mutable", "frozen"):
        meta["relative_l2"] = error(seen, expected)
    elif isinstance(expected, list):
        for y, want in zip(seen, expected, strict=True):
            np.testing.assert_array_equal(y.numpy(), want)
    else:
        np.testing.assert_array_equal(seen.numpy(), expected)
    row = await window(call)
    return dict(**row, **meta, exact="relative_l2" not in meta, process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(out, cases, name="boundaries"):
    out.mkdir(exist_ok=True, parents=True)
    with exclusive():
        data = dict(environment=environment(), rows=[], failures=[], complete=False)
        path, raw = out / (name + ".json"), out / (name + ".jsonl")
        with monitor(raw):
            for seed in (71, 907):
                for i in range(3):
                    for case in cases[i:]+cases[:i]:
                        if min(shutil.disk_usage(out).free, shutil.disk_usage("/").free) < 2*1024**3:
                            raise RuntimeError("low disk space")
                        print(seed, i, case, flush=True)
                        job = dict(seed=seed, round=i, candidate=case)
                        try:
                            p = subprocess.run([sys.executable, "-m", "adaptive_apple.benchmarks.boundaries",
                                                "--worker", case, "--seed", str(seed)],
                                               capture_output=True, timeout=90, text=True)
                            if p.returncode:
                                data["failures"].append(dict(**job, code=p.returncode, stderr=p.stderr[-1500:]))
                            else:
                                data["rows"].append(dict(**job, **json.loads(p.stdout.splitlines()[-1])))
                        except (subprocess.TimeoutExpired, IndexError, ValueError) as err:
                            data["failures"].append(dict(**job, error=str(err)))
                        write(path, data)
        samples = read_log(raw)
        for row in data["rows"]:
            row.update(integrate(row, samples))
        data["summary"] = []
        for seed in (71, 907):
            for case in cases:
                rows = [r for r in data["rows"] if r["seed"] == seed and r["candidate"] == case]
                if len(rows) == 3:
                    stats = {key: statistics.median(r[key] for r in rows) if all(
                        r[key] is not None for r in rows) else None for key in ("ms", "mj", "p95")}
                    data["summary"].append(dict(seed=seed, candidate=case, **stats))
        data["complete"] = True
        write(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--backings", action="store_true", help="compare storage and hardware constraints")
    p.add_argument("--worker")
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    if args.worker:
        print(json.dumps(asyncio.run(worker(args.worker, args.seed))))
    elif args.out and args.backings:
        from adaptive_apple.coreai import executor
        if executor() != "python":
            p.error("--backings needs COREAI_JIT_EXECUTOR=python for IOSurface and Metal storage")
        run(args.out, ["strided", "io_surface", "metal", "constrained", "constrained_io"], "backings")
    elif args.out:
        run(args.out, ["continuous", "strided", "resident", "descriptor", "recompute", "reuse",
                       "mutable", "frozen"])
    else:
        p.error("--out is required")
