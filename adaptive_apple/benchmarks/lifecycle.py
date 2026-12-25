"""Measure Adaptive cold build, reopen, specialization and launch independently."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import time
import sys

import numpy as np

from .basic import graph
from .power import exclusive
from .measure import window
from adaptive_apple.coreai import Runtime


async def time_call(fn):
    start = time.perf_counter()
    result = await fn()
    return result, 1000 * (time.perf_counter() - start)


async def measure():
    g = graph()
    jit = Runtime()
    (path, build), cold = await time_call(lambda: jit.compile_without_load(g))
    (_, disk), reopen = await time_call(lambda: jit.compile_without_load(g))
    k, load = await time_call(lambda: jit.load(path))
    x = np.arange(4, dtype=np.float32)

    async def invoke():
        return (await jit.launch(k, {"x": x}))["y"]

    y, first = await time_call(invoke)
    np.testing.assert_array_equal(y.numpy(), x + 1)
    warm = [await window(invoke) for _ in range(3)]
    await jit.compile(g)
    (_, memory), hit = await time_call(lambda: jit.compile(g))
    assert (build, disk, memory) == ("build", "disk", "memory")
    return dict(graph=g.id, compiler=jit.compiler_info, build_ms=cold, disk_ms=reopen, load_ms=load,
                first_ms=first, memory_ms=hit, warm=warm, device=k.device, executor=k.executor)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(), tempfile.TemporaryDirectory(dir=out) as temp:
        os.environ["COREAI_JIT_CACHE_DIR"] = temp
        result = asyncio.run(measure())
        (out / "lifecycle.json").write_text(json.dumps(result, indent=2))
        print(result)
