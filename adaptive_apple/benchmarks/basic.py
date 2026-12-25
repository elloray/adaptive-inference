"""A weighted, non-Transformer graph through the C++ extension."""
import asyncio
import hashlib
from pathlib import Path
from typing import Annotated

from coreai import authoring as ai
import numpy as np

from adaptive_apple.coreai import Graph, Runtime


def build(spec, weights, options):
    x = spec["inputs"]["x"]
    shape, dtype = x["shape"], np.dtype(x["dtype"])
    with ai.Module.create() as module:
        @ai.graph
        def main(x: Annotated[ai.Value, ai.TensorType(shape, dtype)]
                 ) -> Annotated[ai.Value, ai.TensorType(shape, dtype, name="y")]:
            return ai.add(x, weights["bias"] * np.float32(options.get("scale", 1)))

    return module


def graph(n=4, bias=1):
    return Graph("add-bias", build, {"source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                 {"x": {"shape": [n], "dtype": "float32", "layout": "C"}},
                 {"main": {}}, {"bias": np.full(n, bias, np.float32)})


async def main():
    jit = Runtime()
    g = graph()
    x = np.arange(4, dtype=np.float32)
    path, source = await jit.compile_without_load(g)
    print(path, source)
    for kernel, origin in [(await jit.load(path), "explicit"), await jit.compile(g), await jit.compile(g)]:
        out = await jit.launch(kernel, {"x": x})
        np.testing.assert_array_equal(out["y"].numpy(), x + 1)
        print(kernel.executor, kernel.device, origin, out["y"].numpy())


if __name__ == "__main__":
    asyncio.run(main())
