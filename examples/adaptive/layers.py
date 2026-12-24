"""Serialized paired Core AI experiment. Unit of comparison is a whole forward pass."""
import argparse
import asyncio
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
import tempfile
from time import perf_counter_ns as now

from deep_jit.adaptive.hardware import exclusive, publish, resources, worker

DEPTHS = (1, 2, 4, 8)
WIDTH, HEADS, LENGTH = 64, 4, 8
SHAPE = (1, WIDTH, 1, LENGTH)


def parameters(seed):
    import numpy as np
    rng = np.random.default_rng(seed)

    def w(output, inp):
        return (rng.standard_normal((output, inp)) / np.sqrt(inp)).astype(np.float16)

    layers = [(w(3*WIDTH, WIDTH), w(WIDTH, WIDTH), w(4*WIDTH, WIDTH), w(WIDTH, 2*WIDTH))
              for _ in range(max(DEPTHS))]
    return layers, rng.standard_normal(SHAPE).astype(np.float16)


def reference(x, layers):
    import numpy as np
    h = x[0, :, 0, :].T.astype(np.float32)

    def norm(a):
        return a / np.sqrt(np.mean(a*a, axis=-1, keepdims=True) + 1e-5)

    for layer in layers:
        qkv, out, up, down = [v.astype(np.float32).T for v in layer]
        q, k, v = [z.reshape(LENGTH, HEADS, -1).swapaxes(0, 1)
                   for z in np.split(norm(h) @ qkv, 3, axis=-1)]
        logits = q @ k.swapaxes(1, 2) / np.sqrt(np.float32(WIDTH // HEADS))
        logits[:, np.triu_indices(LENGTH, 1)[0], np.triu_indices(LENGTH, 1)[1]] = -np.inf
        prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
        h += ((prob / prob.sum(axis=-1, keepdims=True)) @ v).swapaxes(0, 1).reshape(LENGTH, WIDTH) @ out
        gate, value = np.split(norm(h) @ up, 2, axis=-1)
        h += (gate / (1 + np.exp(-gate)) * value) @ down
    return h.T[None, :, None, :]


def graph(spec, weights, flags):
    layers = [[weights[f"{i}.{key}"] for key in ("qkv", "out", "up", "down")]
              for i in range(flags["depth"])]
    import numpy as np
    from deep_jit.adaptive.coreai_probe import ai, tensor

    def norm(x):
        mean = ai.reduce_mean(ai.mul(x, x), [1])
        return ai.broadcasting_mul(x, ai.rsqrt(ai.broadcasting_add(mean, np.float16(1e-5))))

    def linear(x, w):
        return ai.conv2d(x, w[:, :, None, None], [1, 1], [1, 1], 1)

    def block(x, qkv, out, up, down):
        dim = WIDTH // HEADS
        q, k, v = [ai.reshape(z, [HEADS, dim, LENGTH])
                   for z in ai.split(linear(norm(x), qkv), np.uint32([WIDTH]*3), 1)]
        kt = ai.transpose(k, np.uint32([0, 2, 1]))
        logits = ai.batch_matmul(kt, ai.broadcasting_mul(q, np.float16(1 / np.sqrt(dim))))
        mask = np.tril(np.full((1, LENGTH, LENGTH), -1e4, np.float16), -1)
        prob = ai.softmax(ai.broadcasting_add(logits, mask), 1)
        h = ai.add(x, linear(ai.reshape(ai.batch_matmul(v, prob), list(SHAPE)), out))
        gate, value = ai.split(linear(norm(h), up), np.uint32([2*WIDTH]*2), 1)
        return ai.add(h, linear(ai.mul(ai.silu(gate), value), down))

    with ai.Module.create() as module:
        @ai.graph
        def main(x: tensor(SHAPE, np.float16)) -> tensor(SHAPE, np.float16, "y"):
            for layer in layers:
                x = block(x, *layer)
            return x
    return module


def fit(rows):
    # Observational model: t = intercept + depth * incremental cost.
    x = [r["depth"] for r in rows]
    if len(set(x)) < 3:
        return {"error": "insufficient paired depths"}
    y = [median(r["fused_ns"]) for r in rows]
    n = len(x)
    slope = (n*sum(i*j for i, j in zip(x, y))-sum(x)*sum(y)) / (n*sum(i*i for i in x)-sum(x)**2)
    offset = (sum(y)-slope*sum(x))/n
    gaps = [(median(r["separate_ns"])-median(r["fused_ns"]))/(r["depth"]-1)
            for r in rows if r["depth"] > 1]
    return dict(estimated_intercept_ns=offset, estimated_increment_ns=slope,
                residual_ns=[j-offset-i*slope for i, j in zip(x, y)],
                median_gap_per_removed_call_ns=median(gaps))


async def collect(preference, experiment):
    """Keep earlier observations when an SDK call or a later depth fails."""
    result = dict(requested=preference, planned="unknown", actual="unknown",
                  setup=[], rows=[], qualified=False)
    try:
        await experiment(result["setup"], result["rows"])
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    result.update(fit=fit(result["rows"]), qualified=True)
    return result


async def run(preference, rounds, seed):
    import numpy as np
    from deep_jit.adaptive.coreai_probe import rt
    from deep_jit.coreai import Graph, Runtime

    jit = Runtime(device=preference)
    deps = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (Path(__file__), Path(__file__).parents[2] / "deep_jit/adaptive/coreai_probe.py")}

    layers, x = parameters(seed)
    binding = rt.NDArray(x)

    async def open_graph(blocks, name, setup):
        start = now()
        weights = {f"{i}.{key}": w for i, block in enumerate(blocks)
                   for key, w in zip(("qkv", "out", "up", "down"), block)}
        descriptor = Graph("adaptive-causal-stack", graph, deps,
                           {"x": dict(shape=SHAPE, dtype="float16", layout="BC1S")},
                           {"main": {}}, weights)
        directory, origin = await jit.compile_without_load(descriptor, options={"depth": len(blocks)})
        built = now()
        kernel = await jit.load(directory)
        setup.append(dict(name=name, origin=origin, build_publish_ns=built-start,
                          load_ns=now()-built, recovered=getattr(kernel, "recovered", None)))
        return kernel

    async def forward(stack):
        value = binding
        start = now()
        for kernel in stack:
            value = (await jit.launch(kernel, {"x": value}, entry="main"))["y"]
        y = value.numpy()
        elapsed = now()-start
        if y.shape != SHAPE or y.dtype != np.float16 or not np.isfinite(y).all():
            raise ValueError("invalid output")
        return elapsed, y.astype(np.float32)

    async def experiment(setup, rows):
        single = []
        for depth in DEPTHS:
            while len(single) < depth:
                i = len(single)
                single.append(await open_graph([layers[i]], "layer" + str(i), setup))
            fused = [await open_graph(layers[:depth], "depth" + str(depth), setup)] if depth > 1 else single
            expected = reference(x, layers[:depth])
            row = dict(depth=depth, separate_ns=[], fused_ns=[], max_abs=0., max_relative_l2=0.)
            for r in range(-1, rounds):
                pair = [("separate", single), ("fused", fused)]
                for mode, stack in (pair if r % 2 == 0 else pair[::-1]):
                    elapsed, out = await forward(stack)
                    delta = out - expected
                    error = float(np.linalg.norm(delta) / np.linalg.norm(expected))
                    if not error < .005:
                        raise ValueError(f"{mode} depth {depth}: relative L2 {error}")
                    row["max_abs"] = max(row["max_abs"], float(np.max(np.abs(delta))))
                    row["max_relative_l2"] = max(row["max_relative_l2"], error)
                    if r < 0:
                        row[mode + "_first_ns"] = elapsed
                    else:
                        row[mode + "_ns"].append(elapsed)
            rows.append(row)

    return await collect(preference, experiment)


def benchmark(rounds, seed):
    if not 3 <= rounds <= 100:
        raise ValueError("choose 3 to 100 rounds")
    result = dict(shape=SHAPE, heads=HEADS, seed=seed, rounds=rounds, os=platform.platform(),
                  coreai=version("coreai-core"), numpy=version("numpy"), results={})
    with exclusive():
        result["live"] = resources()
        for device in ("ane", "gpu"):
            with tempfile.TemporaryDirectory(prefix="dj-layers-") as work:
                (Path(work) / "Library/Caches").mkdir(parents=True)
                env = dict(os.environ, HOME=work, CFFIXED_USER_HOME=work, USE_OS_COREAI="1",
                           COREAI_JIT_CACHE_DIR=str(Path(work) / "cache"))
                env.pop("USE_LOCAL_COREAI", None)
                result["results"][device] = worker(
                    [sys.executable, "-B", "-m", "examples.adaptive.layers", "--worker",
                     device, str(rounds), str(seed)], env=env)
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
    return result


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _, _, device, rounds, seed = sys.argv
        print(json.dumps(asyncio.run(run(device, int(rounds), int(seed)))))
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--rounds", type=int, default=15)
        parser.add_argument("--seed", type=int, default=203)
        parser.add_argument("--output", required=True, type=Path)
        args = parser.parse_args()
        result = benchmark(args.rounds, args.seed)
        publish(args.output, result)
        print({k: v.get("fit", v) for k, v in result["results"].items()})
