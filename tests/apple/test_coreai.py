import asyncio
from dataclasses import replace
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys

import pytest

pytest.importorskip("_adaptive_apple_coreai")
pytest.importorskip("coreai")
np = pytest.importorskip("numpy")

from adaptive_apple.coreai import Runtime, compiler_info, verify_asset
from adaptive_apple.benchmarks.basic import graph


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("COREAI_JIT_CACHE_DIR", str(tmp_path))
    # Restarted interpreters do not inherit pytest's sys.path entries.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent), prepend=os.pathsep)


def test_config_exception():
    with pytest.raises(ValueError, match="prefix must not be empty"):
        Runtime(prefix="")


def test_prebuilt_is_explicit_and_never_replaces_cache_verification(tmp_path, monkeypatch):
    monkeypatch.setenv("COREAI_JIT_EXECUTOR", "native")
    runtime = Runtime(device="gpu")
    path, _ = asyncio.run(runtime.compile_without_load(graph()))
    with pytest.raises(ValueError, match=r"use load"):
        runtime.load_prebuilt_sync(path / "model.aimodel")
    with pytest.raises(ValueError, match="aimodel"):
        runtime.load_prebuilt_sync(path)
    target = tmp_path / "external.aimodel"
    shutil.copytree(path / "model.aimodel", target)
    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(runtime.load(target))
    for kernel in (asyncio.run(runtime.load_prebuilt(target)), runtime.load_prebuilt_sync(target)):
        schema = runtime.describe(kernel)
        assert schema["inputs"]["main"]["x"]["shape"] == [4]
        assert schema["states"]["main"] == {}
        inp = np.arange(4, dtype=np.float32)
        result = runtime.launch_sync(kernel, {"x": inp}, entry="main")
        np.testing.assert_array_equal(result["y"].numpy(), inp + 1)
    runtime.close()
    with pytest.raises(RuntimeError, match="closed"):
        runtime.load_prebuilt_sync(target)


def test_native_metadata():
    async def run():
        j, g = Runtime(), graph()
        for i, value in enumerate([None, "label", "123", "null", {"id": 1}, [True, 2]]):
            flags = {"case": i}
            path, _ = await j.compile_without_load(g, options=flags, extra_meta=value)
            k, _ = await j.compile(g, options=flags, extra_meta="ignored")
            assert Path(k.path) == path
            meta = json.loads((path / "meta.json").read_text())
            assert ("extra" in meta) == (value is not None)
            assert meta.get("extra") == value

    asyncio.run(run())


@pytest.mark.parametrize("close", [True, False])
def test_precompiler_lifetime(tmp_path, close):
    code = """
import asyncio, sys
from adaptive_apple.benchmarks.basic import Runtime, graph
async def run():
    runtime = Runtime()
    assert await runtime.compile(graph()) == (None, "queued")
    if sys.argv[1] == "close":
        runtime.close()
asyncio.run(run())
"""
    subprocess.run([sys.executable, "-c", code, "close" if close else "exit"],
                   env=dict(os.environ, COREAI_JIT_DRY_RUN="1"), check=True, timeout=30)
    assert len(list(tmp_path.rglob(".committed"))) == 1


def test_close():
    async def run():
        j = Runtime()
        k, _ = await j.compile(graph())
        j.close()
        j.close()
        with pytest.raises(RuntimeError, match="closed"):
            await j.compile(graph())
        with pytest.raises(RuntimeError, match="closed"):
            await j.load(k.path)
        with pytest.raises(RuntimeError, match="closed"):
            j.launch(k, {})

    asyncio.run(run())


def test_input_contract_and_preference(tmp_path, monkeypatch):
    monkeypatch.setenv("COREAI_JIT_DEVICE", "invalid")
    with pytest.raises(ValueError, match="device"):
        Runtime()
    assert not list(tmp_path.rglob(".committed"))

    async def run():
        j, g = Runtime(device="gpu"), graph()
        build = g.builder
        # Return a real function accepting float32 x[4], regardless of the declaration.
        for bad in ({"x": {"shape": [8]}}, {"x": {"dtype": "int32"}}, {"z": {"shape": [4]}}):
            query = replace(g, inputs=bad, builder=lambda _, w, f: build({"inputs": g.inputs}, w, f))
            path, _ = await j.compile_without_load(query)
            with pytest.raises(ValueError, match="input"):
                await j.load(path)
            with pytest.raises(ValueError, match="input"):
                await j.compile(query)

    asyncio.run(run())


def test_cache(tmp_path):
    async def run():
        g = graph()
        jit = Runtime(extra_signature="test")
        path, origin = await jit.compile_without_load(g, extra_meta={"task": 1})
        assert origin == "build"
        assert json.loads((path / "meta.json").read_text())["extra"]["task"] == 1
        assert compiler_info() == jit.compiler_info
        assert verify_asset(path)["id"] == g.id
        loaded = await jit.load(path)
        kernel, origin = await jit.compile(g)
        assert origin == "disk" and kernel.path == loaded.path
        assert await jit.compile(g) == (kernel, "memory")
        for k in (loaded, kernel):
            x = np.arange(4, dtype=np.float32)
            y = (await jit.launch(k, {"x": x}))["y"].numpy()
            np.testing.assert_array_equal(y, x + 1)
        with pytest.raises(KeyError):
            await jit.launch(kernel, {"x": x}, entry="missing")
        paths = {path}
        for change in (graph(8), graph(bias=2), replace(g, id="new"),
                       replace(g, dependencies={"version": "2"})):
            paths.add((await jit.compile_without_load(change))[0])
        paths.add((await jit.compile_without_load(g, options={"scale": 3}))[0])
        paths.add((await Runtime().compile_without_load(g))[0])
        assert len(paths) == 7
        (path / "model.aimodel" / "main.mlirb").write_bytes(b"bad")
        with pytest.raises(ValueError, match="corrupt"):
            await jit.load(path)
        with pytest.raises(ValueError, match="corrupt"):
            await jit.compile_without_load(g)

    asyncio.run(run())


def test_lossless_manifest_fields():
    # A JSON number can exceed Foundation's exact decimal representation.
    values = {"large": (1 << 2048) + 1, "negative_zero": -0.0, "keys": {"é": 1, "e\u0301": 2}}

    async def run():
        g = graph()
        g.dependencies["example"] = values
        j = Runtime()
        path, origin = await j.compile_without_load(g, options=values, extra_meta=values)
        assert origin == "build"
        meta = json.loads((path / "meta.json").read_bytes())
        spec = verify_asset(path)
        for actual in (meta["extra"], meta["compiler_options"], spec["dependencies"]["example"]):
            assert actual == values
            assert np.signbit(actual["negative_zero"])
        k, origin = await j.compile(g, options=values)
        assert origin == "disk" and Path(k.path) == path

    asyncio.run(run())


def test_ordered_weights_and_builder_isolation():
    async def run():
        g = graph()
        original = g.builder

        def weighted(spec, weights, flags):
            first, second = weights.values()
            spec.pop("weights")
            return original(spec, {"bias": first + 2 * second}, {"scale": flags.pop("scale")})

        g.builder = weighted
        g.weights = {"a": np.ones(4, np.float32), "b": np.full(4, 9, np.float32)}
        reverse = replace(g, weights=dict(reversed(list(g.weights.items()))))
        jit = Runtime()
        for runtime, query, source, expected in [
                (jit, g, "build", 19), (jit, reverse, "build", 11), (jit, reverse, "memory", 11),
                (Runtime(), replace(reverse, builder=None), "disk", 11),
                (Runtime(extra_signature="cold"), reverse, "build", 11)]:
            k, hit = await runtime.compile(query, options={"scale": 1})
            assert hit == source
            assert verify_asset(k.path) == json.loads(query.freeze().source)
            assert json.loads((Path(k.path) / "meta.json").read_text())["compiler_options"] == {"scale": 1}
            actual = await runtime.launch(k, {"x": np.zeros(4, np.float32)})
            np.testing.assert_array_equal(actual["y"].numpy(), np.full(4, expected))

    asyncio.run(run())


def test_same_weight_bytes_different_scalar_types():
    pytest.importorskip("ml_dtypes", minversion="0.6.0")
    # Use the same stored bits for bfloat16 and float16 components. The
    # graph accepts ordinary FP32 inputs, only the builder uses complex data.
    code = """
import asyncio, sys
from dataclasses import replace
import ml_dtypes as ml
import numpy as np
from adaptive_apple.benchmarks.basic import graph, Runtime

async def run():
    original = graph()
    def build(spec, weights, flags):
        bias = weights["bias"].astype("complex64").real.copy()
        return original.builder(spec, {"bias": bias}, flags)

    w = np.ones(4, dtype=ml.bcomplex32)
    j = Runtime()
    for dtype, expected in ((ml.bcomplex32, 1), (ml.complex32, 1.875)):
        g = replace(original, builder=build if sys.argv[1] == "build" else None,
                    weights={"bias": w.view(dtype)})
        k, source = await j.compile(g)
        assert source == sys.argv[1] and await j.compile(g) == (k, "memory")
        y = await j.launch(k, {"x": np.zeros(4, np.float32)})
        np.testing.assert_array_equal(y["y"].numpy(), np.full(4, expected))

asyncio.run(run())
"""
    for source in ("build", "disk"):
        subprocess.run([sys.executable, "-c", code, source], check=True, timeout=30)


@pytest.mark.parametrize("static", [False, True])
def test_constraint_names(tmp_path, static):
    from coreai import authoring as ai
    from test_coreai_proj.basic import dynamic_graph

    async def run():
        shape = (1, 32, 1, 16)
        g = dynamic_graph({"small": {"x": shape}})
        entry = "main_small" if static else "main"
        if not static:
            g.static_shapes = None
        layout = dict(allocation="IOSurface", alignments=[1, 1, 1, 32, 1], interleave=[1, 1, 1, 1])
        j = Runtime(device="gpu")
        g.constraints = {entry: {"bad_x": layout}}
        with pytest.raises(ValueError, match="bad_x"):
            await j.compile_without_load(g)
        assert not list(tmp_path.rglob(".committed"))
        for key in ("x", "y"):
            g.constraints = {entry: {key: layout}}
            k, _ = await j.compile(g)
            asset = ai.AIModelAsset.load(Path(k.path) / "model.aimodel")
            assert "IOSurface" in str(asset.program)
            x = np.ones(shape, np.float16)
            y = await j.launch(k, {"x": x}, entry=entry)
            np.testing.assert_array_equal(y["y"].numpy(), x + x)

    asyncio.run(run())


def test_misplaced_asset(tmp_path, monkeypatch):
    async def run():
        a, b = graph(), graph(bias=9)
        j = Runtime()
        target, _ = await j.compile_without_load(a)
        other, _ = await j.compile_without_load(b)
        good = tmp_path / "backup" / target.relative_to(tmp_path)
        good.parent.mkdir(parents=True)
        target.rename(good)
        shutil.copytree(other, target)
        for op, arg in ((j.compile_without_load, a), (j.compile, a), (j.load, target)):
            with pytest.raises(ValueError, match="cache key mismatch"):
                await op(arg)
        monkeypatch.setenv("COREAI_JIT_CACHE_DIR", os.pathsep.join(map(str, (tmp_path, tmp_path / "backup"))))
        j = Runtime()
        a.builder = None
        assert await j.compile_without_load(a) == (good, "disk")
        k, source = await j.compile(a)
        assert source == "disk" and Path(k.path) == good
        y = await j.launch(k, {"x": np.zeros(4, np.float32)})
        np.testing.assert_array_equal(y["y"].numpy(), np.ones(4))

    asyncio.run(run())


def test_legacy_and_exported_assets(tmp_path):
    async def run():
        j, g = Runtime(), graph()
        path, _ = await j.compile_without_load(g, extra_meta={"values": [True, 1.5, None]})
        assert json.loads((path / "meta.json").read_text())["extra"] == {"values": [True, 1.5, None]}
        legacy = tmp_path / "cache" / ("coreai." + path.name)
        legacy.parent.mkdir()
        path.rename(legacy)
        g.builder = None
        assert await j.compile_without_load(g) == (legacy, "disk")
        export = tmp_path / "export"
        shutil.copytree(legacy, export)
        assert Path((await j.load(export)).path) == export
        legacy.rename(legacy.with_name("coreai.wrong_key"))
        with pytest.raises(ValueError, match="cache key mismatch"):
            verify_asset(legacy.with_name("coreai.wrong_key"))

    asyncio.run(run())


def test_verified_cache_fallback(tmp_path, monkeypatch):
    async def run():
        roots = [tmp_path / "first", tmp_path / "second"]
        g = graph()
        paths = []
        for root in roots:
            monkeypatch.setenv("COREAI_JIT_CACHE_DIR", str(root))
            path, source = await Runtime().compile_without_load(g)
            assert source == "build"
            paths.append(path)

        bad, good = paths
        (bad / "meta.json").write_text("{}")
        monkeypatch.setenv("COREAI_JIT_CACHE_DIR", os.pathsep.join(map(str, roots)))
        jit = Runtime()
        g.builder = None  # The second root must supply a verified hit.
        assert await jit.compile_without_load(g) == (good, "disk")
        kernel, source = await jit.compile(g)
        assert source == "disk" and Path(kernel.path) == good
        with pytest.raises(ValueError, match="corrupt Core AI manifest"):
            await jit.load(bad)

        # The global switch is latched on first use in each process.
        code = """
import asyncio
from adaptive_apple.benchmarks.basic import Runtime, graph
asyncio.run(Runtime().compile_without_load(graph()))
"""
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={**os.environ, "COREAI_JIT_DISABLE_CACHE_FALLBACK": "1"}, timeout=30)
        assert p.returncode != 0 and "ValueError: corrupt Core AI manifest" in p.stderr

    asyncio.run(run())


def test_lock_deadline_and_fallback(tmp_path):
    import fcntl

    # The timeout and the fallback switch are latched per process.
    path, _ = asyncio.run(Runtime().compile_without_load(graph()))
    backup = tmp_path / "backup"
    shutil.copytree(path, backup / path.relative_to(tmp_path))
    code = """
import asyncio, sys
from pathlib import Path
from adaptive_apple.benchmarks.basic import Runtime, graph

async def run():
    j, g = Runtime(), graph()
    g.builder = None
    try:
        await j.load(sys.argv[1])
    except TimeoutError as e:
        assert "cache lock timed out" in str(e)
    else:
        raise AssertionError("explicit load must not fall back")
    fallback = sys.argv[2] == "fallback"
    try:
        k, source = await j.compile(g)
    except TimeoutError:
        assert not fallback
    else:
        assert fallback
        assert source == "disk" and Path(k.path).is_relative_to(sys.argv[3])
    # A timed-out specialization must release this runtime's compilation lock.
    other, _ = await j.compile(graph(bias=3))
    assert Path(other.path) != Path(sys.argv[1])

asyncio.run(run())
"""
    with (path / ".committed").open("rb") as marker:
        fcntl.flock(marker, fcntl.LOCK_EX)
        for mode in ("fallback", "disabled", "single"):
            roots = (tmp_path,) if mode == "single" else (tmp_path, backup)
            env = dict(os.environ, COREAI_JIT_TIMEOUT_MS="150", COREAI_JIT_DISABLE_CACHE_FALLBACK="1" if mode == "disabled" else "0",
                       COREAI_JIT_CACHE_DIR=os.pathsep.join(map(str, roots)))
            subprocess.run([sys.executable, "-c", code, path, mode, backup], env=env, check=True, timeout=30)
    assert Path(asyncio.run(Runtime().load(path)).path) == path


def test_zero_timeout_waits_for_marker(tmp_path):
    import fcntl
    import threading
    from adaptive_apple.coreai._sdk import _lock_marker

    path = tmp_path / "marker"
    acquired = threading.Event()
    with path.open("wb") as writer, path.open("rb") as reader:
        fcntl.flock(writer, fcntl.LOCK_EX)

        def lock():
            _lock_marker(reader, 0)
            acquired.set()

        worker = threading.Thread(target=lock, daemon=True)
        worker.start()
        assert not acquired.wait(.05)
        fcntl.flock(writer, fcntl.LOCK_UN)
        worker.join(timeout=3)
        assert acquired.is_set()


def test_native_session_state():
    from importlib.metadata import version
    if version("coreai-core") != "1.0.0":
        pytest.skip("test mutation authoring is specific to coreai-core 1.0.0")
    from coreai import runtime as rt
    from test_coreai_proj.accumulator import build

    async def run():
        j = Runtime(device="gpu")
        entries = {name: {"total": ["float32", 4]} for name in ("add", "subtract")}
        g = replace(graph(), id="accumulator", builder=build, entries=entries, weights={})
        path, _ = await j.compile_without_load(g)
        k = await j.load(path)
        j.require(k, *entries)
        if k.executor == "native":
            assert k._description["states"]["add"]["total"] == {"shape": [4], "dtype": "float32"}
            assert set(k._description["outputs"]["subtract"]) == {"y"}
            a, b = (j.make_state(k, "add") for _ in range(2))
            assert a["total"] is not b["total"]
            np.testing.assert_array_equal(a["total"].numpy(), np.zeros(4))
            with pytest.raises(ValueError):
                k.make_state("add", "missing")
        else:
            a, b = ({"total": rt.NDArray(np.zeros(4, np.float32))} for _ in range(2))
        for state, entry, x, expected in ((a, "add", 3, 3), (b, "add", 7, 7),
                                          (a, "subtract", 1, 2), (b, "add", 2, 9)):
            result = await j.launch(k, {"x": np.full(4, x, np.float32)}, entry=entry, state=state)
            np.testing.assert_array_equal(result["y"].numpy(), np.full(4, expected * 2))
            np.testing.assert_array_equal(state["total"].numpy(), np.full(4, expected))
        with pytest.raises(ValueError, match="state"):
            await j.compile(replace(g, entries={"add": {"total": ["float32", 8]}}))

    asyncio.run(run())


def test_preferences():
    async def run():
        gpu = Runtime(device="gpu")
        ane = Runtime(device="ane")
        a, b = await asyncio.gather(gpu.compile(graph()), ane.compile(graph()))
        assert a[0].device == "gpu" and b[0].device == "ane"
        assert a[0].path == b[0].path and a[0] is not b[0]
    asyncio.run(run())


def test_failure_then_concurrent_retry(tmp_path):
    async def run():
        jit, g = Runtime(), graph()
        with pytest.raises(TypeError, match="builder"):
            await jit.compile(replace(g, builder=lambda *_: None))
        assert not list(tmp_path.rglob(".committed"))
        kernels = await asyncio.gather(*(jit.compile(g) for _ in range(8)))
        assert len({k.path for k, _ in kernels}) == 1
        assert sorted(s for _, s in kernels) == ["build"] + ["memory"] * 7
    asyncio.run(run())


def test_restart_and_process_race(tmp_path):
    code = """
import asyncio
import os
from adaptive_apple.benchmarks.basic import Runtime, graph
async def run():
    g = graph()
    if os.getenv("NO_BUILD"):
        g.builder = None
    kernel, source = await Runtime().compile(g)
    print(source)
asyncio.run(run())
"""
    args = [sys.executable, "-c", code]
    workers = [subprocess.Popen(args, stdout=subprocess.PIPE) for _ in range(2)]
    for p in workers:
        p.communicate(timeout=60)
        assert p.returncode == 0
    assert len(list(tmp_path.rglob(".committed"))) == 1
    assert subprocess.check_output(args, timeout=60, env={**os.environ, "NO_BUILD": "1"}).strip() == b"disk"


def test_dry_run(tmp_path):
    code = """
import asyncio, os
from pathlib import Path
from adaptive_apple.benchmarks.basic import Runtime, graph
async def run():
    jit = Runtime()
    kernel, source = await jit.compile(graph(), extra_meta="123")
    assert kernel is None and source == "queued"
    assert await jit.launch(kernel, {}) is None
    jit.close()
    jit.close()
    assert len(list(Path(os.environ["COREAI_JIT_CACHE_DIR"]).rglob(".committed"))) == 1
asyncio.run(run())
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30,
                   env={**os.environ, "COREAI_JIT_DRY_RUN": "1", "COREAI_JIT_COMPILE_THREADS": "1"})
    assert len(list(tmp_path.rglob(".committed"))) == 1
    assert json.loads(next(tmp_path.rglob("meta.json")).read_text())["extra"] == "123"


def test_options_and_metadata(monkeypatch):
    monkeypatch.setenv("COREAI_JIT_GRAPH_OPTIONS", '{ "scale" : 2 }')
    monkeypatch.setenv("COREAI_JIT_DEVICE", "gpu")

    async def run():
        jit, g = Runtime(), graph()
        k, _ = await jit.compile(g)
        assert k.device == "gpu"
        assert await jit.compile(g, options={"scale": 2}) == (k, "memory")
        x = np.arange(4, dtype=np.float32)
        np.testing.assert_array_equal((await jit.launch(k, {"x": x}))["y"].numpy(), x + 2)
        b, _ = await jit.compile(g, options={"scale": 3})
        np.testing.assert_array_equal((await jit.launch(b, {"x": x}))["y"].numpy(), x + 3)
        assert k.path != b.path
        path, origin = await jit.compile_without_load(g)
        assert origin == "disk"
        assert "extra" not in json.loads((path / "meta.json").read_text())
        (path / "meta.json").write_text("{}")
        with pytest.raises(ValueError, match="manifest"):
            await jit.load(path)

    asyncio.run(run())


@pytest.mark.parametrize("use_prefix", [False, True])
def test_bind_uses_launch_entry(monkeypatch, use_prefix):
    from test_coreai_proj.basic import dynamic_graph

    monkeypatch.setenv("ADAPTIVE_JIT_ENTRY", "main_large" if use_prefix else "main_small")
    if use_prefix:
        monkeypatch.setenv("COREAI_JIT_ENTRY", "main_small")
    else:
        monkeypatch.delenv("COREAI_JIT_ENTRY", raising=False)

    async def run():
        jit = Runtime(device="gpu")
        monkeypatch.setenv("COREAI_JIT_ENTRY", "main_large")  # Defaults belong to the runtime.
        small, large = (1, 32, 1, 16), (1, 32, 1, 32)
        g = dynamic_graph({"small": {"x": small}, "large": {"x": large}})
        k, _ = await jit.compile(g)
        for shape, kwargs in [(small, {}), (large, {"entry": "main_large"})]:
            x = np.ones(shape, np.float16)
            bound = jit.bind(k, {"x": x}, **kwargs)
            out = await jit.launch(k, {"x": bound["x"].value}, **kwargs)
            np.testing.assert_array_equal(out["y"].numpy(), x + x)

    asyncio.run(run())


def test_partial_shape_family_and_descriptor():
    from test_coreai_proj.basic import dynamic_graph

    async def run():
        j = Runtime(device="gpu")
        shape = lambda n: (1, 32, 1, n)
        g = dynamic_graph({f"s{n}": {"x": shape(n)} for n in (31, 33)})
        # Fault injection at the SDK boundary. The asset lacks this declared entry.
        g.entries["absent"] = {}
        k, _ = await j.compile(g.freeze())
        assert set(j.entry_errors(k)) == {"absent"}
        with pytest.raises(RuntimeError, match="absent"):
            j.require(k, "main_s31", "absent")
        j.require(k, "main_s31", "main_s33")
        for n in (31, 33):
            name = f"main_s{n}"
            x = np.arange(64*n, dtype=np.int16).reshape(shape(2*n)).astype(np.float16)[..., ::-2]
            b = j.bind(k, {"x": x}, mode="descriptor", entry=name)["x"]
            assert b.packed
            out = await j.launch(k, {"x": b.value}, entry=name)
            np.testing.assert_array_equal(out["y"].numpy(), x+x)

    asyncio.run(run())


def test_multiple_native_states(monkeypatch):
    from importlib.metadata import version
    if version("coreai-core") != "1.0.0":
        pytest.skip("test mutation authoring is specific to coreai-core 1.0.0")
    from test_coreai_proj.accumulator import build
    monkeypatch.setenv("COREAI_JIT_EXECUTOR", "native")

    async def run():
        j = Runtime(device="gpu")
        entries = {"pair": {key: ["float32", 4] for key in ("total", "balance")}}
        g = replace(graph(), id="two-states", builder=build, entries=entries, weights={})
        k, _ = await j.compile(g, options={"pair": True})
        initial = j.make_state(k, "pair")
        assert set(initial) == {"balance", "total"}
        for value in initial.values():
            np.testing.assert_array_equal(value.numpy(), np.zeros(4))
        x, a, b = (j.tensor(np.full(4, n, np.float32)) for n in (1, 0, 5))
        for bad in ({"total": a}, {"total": a, "balance": a}, {"total": x, "balance": b}):
            with pytest.raises(ValueError, match="state"):
                await j.launch(k, {"x": x}, entry="pair", state=bad)
        for i in (1, 2):
            out = await j.launch(k, {"x": x}, entry="pair", state={"balance": b, "total": a})
            np.testing.assert_array_equal(out["y"].numpy(), np.full(4, 2*i - 5))
            np.testing.assert_array_equal(a.numpy(), np.full(4, i))
            np.testing.assert_array_equal(b.numpy(), np.full(4, 5-i))

    asyncio.run(run())


def test_native_no_sdk_calls(monkeypatch, tmp_path):
    """A fresh Python caller can use the native bridge without importing Apple's Python code."""
    monkeypatch.setenv("COREAI_JIT_EXECUTOR", "native")
    path, _ = asyncio.run(Runtime().compile_without_load(graph()))
    code = """
import asyncio, sys
import numpy as np
from adaptive_apple.coreai import Runtime
sys.modules["coreai"] = None
async def run():
    j = Runtime(device="gpu")
    k = await j.load(sys.argv[1])
    assert k.executor == "native"
    x = j.tensor(np.arange(4, dtype=np.float32))
    y = await j.launch(k, {"x": x})
    np.testing.assert_array_equal(y["y"].numpy(), np.arange(4) + 1)
    assert not any(key.startswith("coreai.") for key in sys.modules)
asyncio.run(run())
"""
    subprocess.run([sys.executable, "-c", code, path], check=True, timeout=30)


def test_native_tensor_contract(monkeypatch):
    monkeypatch.setenv("COREAI_JIT_EXECUTOR", "native")

    async def run():
        j = Runtime(device="gpu")
        k, _ = await j.compile(graph())
        raw = np.arange(8, dtype=np.float32)[::-2]
        x = j.tensor(raw)
        raw.fill(0)
        np.testing.assert_array_equal(x.numpy(), [7, 5, 3, 1])
        values = await asyncio.gather(*(j.launch(k, {"x": x}) for _ in range(8)))
        for output in values:
            np.testing.assert_array_equal(output["y"].numpy(), [8, 6, 4, 2])
        for bad in ({}, {"x": np.ones(3, np.float32)}, {"x": np.ones(4, np.float16)},
                    {"x": x, "z": x}, {"x\x00": x}):
            with pytest.raises(ValueError):
                await j.launch(k, bad)
        with pytest.raises(ValueError):
            await j.launch(k, {"x": x}, state={"extra": x})
        with pytest.raises(TypeError):
            j.tensor(np.array([1.0], dtype=">f4"))
        with pytest.raises(ValueError):
            j.tensor(np.empty((0,), dtype=np.float32))
        with pytest.raises(ValueError):
            j.tensor(np.array(["text"]))

    asyncio.run(run())


@pytest.mark.parametrize("executor", ["native", "python"])
def test_concurrent_distinct_inputs(monkeypatch, executor):
    monkeypatch.setenv("COREAI_JIT_EXECUTOR", executor)

    async def run():
        jit = Runtime(device="gpu")
        kernel, _ = await jit.compile(graph())
        # A shared handle used to produce intermittent all-zero outputs on
        # macOS 27.0.1. Check every retained result against its own input.
        for batch in range(8):
            xs = np.arange(64, dtype=np.float32).reshape(16, 4) + batch * 64
            results = await asyncio.gather(*(jit.launch(kernel, {"x": x}) for x in xs))
            np.testing.assert_array_equal(np.stack([v["y"].numpy() for v in results]), xs + 1)

    asyncio.run(run())


@pytest.mark.parametrize("waiters", [1, 1024])
def test_sdk_cancelled_waiter(monkeypatch, waiters):
    monkeypatch.setenv("COREAI_JIT_EXECUTOR", "python")

    async def run():
        jit = Runtime(device="gpu")
        kernel, _ = await jit.compile(graph())
        functions = kernel._executable.functions
        original = functions["main"]
        started, resume = asyncio.Event(), asyncio.Event()
        calls = []

        async def hold(inputs, state):
            calls.append(len(calls))
            if len(calls) == 1:
                started.set()
                await resume.wait()
            return await original(inputs, state=state)

        functions["main"] = hold
        x = np.arange(4, dtype=np.float32)

        def launch():
            return asyncio.create_task(jit.launch(kernel, {"x": x}))

        first = launch()
        await started.wait()
        blocked = [launch() for _ in range(waiters)]
        last = launch()
        await asyncio.sleep(0)
        for task in [*blocked, first]:
            task.cancel()
        cancelled = await asyncio.gather(*blocked, first, return_exceptions=True)
        assert all(isinstance(exc, asyncio.CancelledError) for exc in cancelled)
        assert calls == [0] and not last.done()
        resume.set()
        np.testing.assert_array_equal((await last)["y"].numpy(), x + 1)
        assert calls == [0, 1]

    asyncio.run(asyncio.wait_for(run(), 15))


def test_bounded_pool_keeps_session_handle_alive(monkeypatch):
    monkeypatch.setenv("COREAI_JIT_MAX_MODELS", "1")
    j = Runtime(device="gpu")

    async def run():
        a, origin = await j.compile(graph())
        assert origin == "build"
        await j.compile(graph(bias=2))
        b, origin = await j.compile(graph())
        assert origin == "disk" and a is not b
        out = await j.launch(a, {"x": np.arange(4, dtype=np.float32)})
        np.testing.assert_array_equal(out["y"].numpy(), [1, 2, 3, 4])
        with pytest.raises(ValueError, match="incompatible"):
            await Runtime(device="ane").launch(a, {"x": np.arange(4, dtype=np.float32)})

    asyncio.run(run())


def test_precompiler_surfaces_failure(monkeypatch):
    monkeypatch.setenv("COREAI_JIT_DRY_RUN", "1")
    runtime = Runtime()
    assert asyncio.run(runtime.compile(replace(graph(), builder=lambda *_: None))) == (None, "queued")
    with pytest.raises(TypeError, match="builder"):
        runtime.close()
    runtime.close()
