"""Isolated worker for public Core AI functions, called under the parent lock."""
import asyncio
import json
from pathlib import Path
import sys
from time import perf_counter_ns as now
from typing import Annotated

import numpy as np
from coreai import authoring as ai, runtime as rt


def tensor(shape, dtype, name=None):
    return Annotated[ai.Value, ai.TensorType(shape, dtype, name=name)]


async def load(module, path, preference):
    start = now()
    ai.AIProgram(module).save_asset(path)
    saved = now()
    if not rt.SpecializationOptions.is_supported():
        raise RuntimeError("installed runtime does not support device preferences")
    unit = {"ane": rt.ComputeUnitKind.neural_engine, "gpu": rt.ComputeUnitKind.gpu}[preference]()
    options = rt.SpecializationOptions.from_preferred_compute_unit_kind(unit)
    model = await rt.AIModel.load(path, options)
    opened = now()
    fn = model.load_function("main")
    return model, fn, dict(save_ns=saved-start, open_ns=opened-saved, resolve_ns=now()-opened,
                           requested=preference, planned="unknown", actual="unknown")


async def smoke(root, rounds):
    start = now()
    with ai.Module.create() as module:
        @ai.graph
        def main(x: tensor((4,), np.float32)) -> tensor((4,), np.float32, "y"):
            return ai.add(x, x)

    build = now() - start
    model, fn, info = await load(module, root / "add.aimodel", "ane")
    x = np.arange(4, dtype=np.float32)
    arg = {"x": rt.NDArray(x)}
    times = []
    for _ in range(rounds + 1):
        start = now()
        y = (await fn(arg))["y"].numpy()
        times.append(now() - start)
        np.testing.assert_array_equal(y, 2 * x)
    return dict(info, op="add", shape=[4], dtype="float32", build_ns=build, ns=times,
                output=y.tolist(), exact=True)


if __name__ == "__main__":
    try:
        result = asyncio.run(smoke(Path(sys.argv[2]), int(sys.argv[3])))
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result, allow_nan=False))
