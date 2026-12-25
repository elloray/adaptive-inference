"""Small device correctness and observability probes. Isolate SDK failures in workers."""
import asyncio
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from adaptive_apple.coreai import Graph, Runtime
from adaptive_apple import attention, layout
from .benchmark import write
from .power import exclusive


def build(spec, weights, flags):
    from coreai import authoring as ai
    from .graphs import tensor
    dims = tuple(spec["inputs"]["x"]["shape"])
    with ai.Module.create() as module:
        if spec["id"] == "windows":
            @ai.graph
            def main(x: tensor(dims)) -> tuple[tensor((12, 7, 7, 33), "tiles"), tensor(dims, "y")]:
                w = layout.windows_nhwc(x, dims, (7, 7))
                return w, layout.windows_nhwc(w, dims, (7, 7), reverse=True)
        elif spec["id"] == "masked":
            plan = attention.AttentionPlan(**flags)
            kv = (plan.batch, plan.heads * plan.dim, 1, plan.keys)

            @ai.graph
            def main(x: tensor(dims), k: tensor(kv), v: tensor(kv),
                     mask: tensor((plan.batch, plan.keys, plan.queries))) -> tensor(dims, "y"):
                return plan.build(x, k, v, mask=mask)
        elif spec["id"] == "shared":
            @ai.graph
            def encode(x: tensor(dims)) -> tensor(dims, "features"):
                return ai.mul(x, x)

            @ai.graph
            def head(features: tensor(dims), query: tensor(dims)) -> tensor(dims, "y"):
                return ai.add(features, query)
        else:
            @ai.graph
            def main(x: tensor(dims)) -> tensor(dims, "y"):
                return ai.add(x, x)
    return module


def graph(name, dims, **kwargs):
    deps = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path(layout.__file__), Path(attention.__file__), Path(__file__).with_name("graphs.py")]}
    entries = {"encode": {}, "head": {}} if name == "shared" else {"main": {}}
    return Graph(name, build, deps, {"x": dict(shape=dims, dtype="float16")}, entries, {}, **kwargs)


async def masked(size, separate, causal):
    import numpy as np
    from .reference import error
    b, h, d, q, k = 2, 3, 16, 513, 524 if causal else 97
    plan = attention.AttentionPlan(b, h, d, q, k, size, separate)
    rng = np.random.default_rng(907)
    args = {name: rng.standard_normal((b, h*d, 1, n)).astype(np.float16)
            for name, n in (("x", q), ("k", k), ("v", k))}
    mask = rng.integers(0, 7, size=(b, k, q)) == 1
    if causal:
        mask |= np.arange(k)[:, None] > (np.arange(q) + k - q)
    mask[:, 0] = False
    args["mask"] = np.where(mask, -1e4, 0).astype(np.float16)
    qt, kt, vt = [args[i].reshape(b, h, d, -1).astype(np.float32).swapaxes(2, 3)
                  for i in ("x", "k", "v")]
    z = qt @ kt.swapaxes(2, 3) / np.sqrt(np.float32(d))
    z += args["mask"].swapaxes(1, 2)[:, None]
    p = np.exp(z-z.max(axis=-1, keepdims=True))
    expected = ((p / p.sum(axis=-1, keepdims=True)) @ vt).swapaxes(2, 3).reshape(args["x"].shape)
    j = Runtime(device="ane")
    kernel, _ = await j.compile(graph("masked", args["x"].shape), options=vars(plan))
    y = (await j.launch(kernel, args))["y"]
    return dict(plan=vars(plan), causal=causal, error=error(y, expected))


async def probe(case):
    import numpy as np
    from adaptive_apple.diagnostics import inspect_entry
    if case == "cross":
        from .cross import check
        return await check()
    if case.startswith("layer-"):
        from .graphs import graph as layer
        from .reference import error, forward, inputs
        _, device, kind = case.split("-")
        j = Runtime(device=device)
        k, _ = await j.compile(layer(513, kind), options={"variant": kind})
        x = inputs(513, 907)
        out, info = await inspect_entry(k, {"x": x})
        try:
            info["relative_l2"] = error(out["y"], forward(x))
        except ValueError as exc:
            # Keep profiler evidence even for numerically disqualified paths.
            info["validation_error"] = str(exc)
        return info
    if case.startswith("mask"):
        _, size, separate, causal = case.split("-")
        return await masked(int(size), bool(int(separate)), bool(int(causal)))
    j = Runtime(device=case.split("-")[1] if case.startswith("profile-") else "ane")
    if case == "windows":
        dims = (2, 14, 21, 33)
        x = np.random.default_rng(9).integers(-100, 100, size=dims).astype(np.float16)
        k, _ = await j.compile(graph(case, dims))
        out = await j.launch(k, {"x": x})
        expected = x.reshape(2, 2, 7, 3, 7, 33).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 7, 7, 33)
        np.testing.assert_array_equal(out["tiles"].numpy(), expected)
        np.testing.assert_array_equal(out["y"].numpy(), x)
        return dict(exact=True)
    sizes = [1, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129]
    shape = lambda n: (1, 32, 1, n)
    if case == "shapes":
        g = graph("twice", shape(-1), static_shapes={"main": {f"s{n}": {"x": shape(n)} for n in sizes}})
    else:
        constraint = dict(allocation="IOSurface", alignments=[1, 1, 1, 32, 1], interleave=[1, 1, 1, 1])
        g = graph("twice", shape(33), constraints={"main": {"x": constraint}} if case == "constraint" else None)
        sizes = [33]
    k, _ = await j.compile(g)
    rows = []
    for n in sizes:
        entry = f"main_s{n}" if case == "shapes" else "main"
        if entry in j.entry_errors(k):
            continue
        backing = np.arange(n*64, dtype=np.int16).reshape(1,32,1,2*n) % 512
        x = backing.astype(np.float16)[..., ::-2]
        if case.startswith("profile"):
            out, info = await inspect_entry(k, {"x": x})
            np.testing.assert_array_equal(out["y"].numpy(), x+x)
            return info
        t = time.perf_counter()
        b = j.bind(k, {"x": x}, entry=entry, mode=case if case in ("descriptor", "io_surface", "metal") else "bytes")["x"]
        duration = 1e3*(time.perf_counter()-t)
        out = await j.launch(k, {"x": b.value}, entry=entry)
        np.testing.assert_array_equal(out["y"].numpy(), x+x)
        rows.append(dict(input=vars(layout.Layout.inspect(x)), bound=vars(layout.Layout.inspect(b.value)),
                         output=vars(layout.Layout.inspect(out["y"])), method=b.method, packed=b.packed,
                         binding_ms=duration))
    from coreai import authoring as ai
    asset = ai.AIModelAsset.load(Path(k.path) / "model.aimodel")
    summary = asset.summary(include_statistics=True)
    return dict(exact=len(rows) == len(sizes), rows=rows, errors=j.entry_errors(k), executor=j.executor,
                operations=summary.operation_distribution if summary else None)


def run(path, cases):
    path.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    with exclusive():
        for case in cases:
            if min(shutil.disk_usage(path.parent).free, shutil.disk_usage("/").free) < 2*1024**3:
                raise RuntimeError("low disk space")
            try:
                p = subprocess.run([sys.executable, "-X", "faulthandler", "-m", "adaptive_apple.benchmarks.probes",
                                    "--worker", case], capture_output=True, timeout=100, text=True)
                records[case] = (json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else
                                 dict(exit_code=p.returncode, stderr=p.stderr[-2200:]))
            except (subprocess.TimeoutExpired, ValueError, IndexError) as exc:
                records[case] = dict(error_text=str(exc))
            print(case, str(records[case])[:160], flush=True)
            write(path, records)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        print(json.dumps(asyncio.run(probe(sys.argv[2]))))
    else:
        matrix = [f"mask-{size}-{head}-{causal}" for size in (128, 256, 512)
                  for head in range(2) for causal in range(2)]
        run(Path(sys.argv[1]), sys.argv[2:] or
            ["shapes", "windows", "descriptor", "io_surface", "metal", "constraint", *matrix,
             "profile-default", "profile-ane", "profile-gpu", "profile-cpu",
             "cross", "layer-default-original", "layer-cpu-original", "layer-gpu-original",
             "layer-ane-original", "layer-ane-heads", "layer-ane-hq256"])
