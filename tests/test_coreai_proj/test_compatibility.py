"""Cross-executor contracts. Environment selection must happen before the first SDK import."""
import asyncio
from dataclasses import replace
import json
import os
import subprocess
import sys
from typing import Annotated

import pytest

pytest.importorskip("_adaptive_apple_coreai")
pytest.importorskip("coreai")
from coreai import authoring as ai
import numpy as np

from adaptive_apple.benchmarks.basic import graph
from adaptive_apple.coreai import Runtime
from adaptive_apple.layout import Layout


def twice(spec, weights, flags):
    dtype = np.dtype(spec["inputs"]["x"]["dtype"])
    with ai.Module.create() as module:
        @ai.graph
        def main(x: Annotated[ai.Value, ai.TensorType((4,), dtype)]
                 ) -> Annotated[ai.Value, ai.TensorType((4,), dtype, name="y")]:
            return ai.add(x, x)
    return module


@pytest.mark.parametrize("names", [
    ("float32", "f4", "f"), ("float16", "half", "e"),
    ("int32", "i4", "i"), ("int16", "i2", "h"),
])
@pytest.mark.parametrize("device", ["auto", "gpu"])
def test_canonical_storage_across_executors(tmp_path, monkeypatch, names, device):
    for prefix in ("FIRST", "SECOND"):
        monkeypatch.setenv(prefix + "_JIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FIRST_JIT_EXECUTOR", "python")
    monkeypatch.setenv("SECOND_JIT_EXECUTOR", "native")
    dtype = names[0]
    x = np.arange(4, dtype=dtype)

    async def run():
        sdk, native = Runtime(prefix="FIRST", device=device), Runtime(prefix="SECOND", device=device)
        assert (sdk.executor, native.executor) == ("python", "native")
        for index, spelling in enumerate(names):
            spec = {"x": {"dtype": spelling, "shape": [4]}}
            g = replace(graph(), id="double", builder=twice, inputs=spec, weights={})
            source, _ = g.snapshot()
            assert json.loads(source)["inputs"]["x"]["dtype"] == dtype
            assert spec["x"]["dtype"] == spelling
            a, first = await sdk.compile(g)
            b, second = await native.compile(g)
            if sdk.compiler_info == native.compiler_info:
                assert a.path == b.path
                assert (first, second) == (("build", "disk") if not index else ("memory", "memory"))
            for jit, k in ((sdk, a), (native, b)):
                y = (await jit.launch(k, {"x": x}))["y"]
                layout = Layout.inspect(y)
                assert layout.shape == (4,) and layout.dtype == dtype
                if jit.executor == "native":
                    assert layout.strides is None and y.nbytes == x.nbytes
                else:
                    assert layout.strides is not None
                np.testing.assert_array_equal(y.numpy(), x + x)

    asyncio.run(run())


def test_package_compiler_identity(tmp_path):
    env = dict(os.environ, COREAI_JIT_EXECUTOR="python", USE_LOCAL_COREAI="1",
               COREAI_JIT_CACHE_DIR=str(tmp_path))
    env.pop("USE_OS_COREAI", None)
    worker = """
import asyncio
import os
import numpy as np
from adaptive_apple.benchmarks.basic import graph
from adaptive_apple.coreai import compiler_info, verify_asset, Runtime

async def run():
    runtime = Runtime()
    assert compiler_info() == runtime.compiler_info
    path, source = await runtime.compile_without_load(graph())
    assert source == "build" and verify_asset(path)["id"] == "add-bias"
    kernel = await runtime.load(path)
    x = np.arange(4, dtype=np.float32)
    np.testing.assert_array_equal((await runtime.launch(kernel, {"x": x}))["y"].numpy(), x + 1)
    os.environ["COREAI_JIT_EXECUTOR"] = "native"
    assert runtime.verify_asset(path)["id"] == "add-bias"
    os.environ["CUSTOM_JIT_EXECUTOR"] = "python"
    assert compiler_info(prefix="CUSTOM") == runtime.compiler_info
    assert verify_asset(path, prefix="CUSTOM")["id"] == "add-bias"
    if compiler_info() != runtime.compiler_info:
        try:
            verify_asset(path)
        except ValueError as exc:
            assert "incompatible Core AI toolchain" in str(exc)
        else:
            raise AssertionError("an incompatible producer was accepted")

asyncio.run(run())
"""
    subprocess.run([sys.executable, "-B", "-c", worker], check=True, env=env, timeout=60)
