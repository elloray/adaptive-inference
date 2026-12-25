"""Opt-in integration with the standalone native bridge, actual SDK loads and real repairs."""
import asyncio
import os
from pathlib import Path

import numpy as np
import pytest

from adaptive_apple.benchmarks.power import exclusive

pytestmark = pytest.mark.skipif(os.getenv("ADAPTIVE_COREAI_TEST_DEVICE") != "1",
                                reason="opt-in Core AI device tests")


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    with exclusive():
        # Default to the SDK for tests that replace its load_function method.
        monkeypatch.setenv("COREAI_JIT_EXECUTOR", "python")
        monkeypatch.setenv("COREAI_JIT_CACHE_DIR", str(tmp_path / "assets"))
        yield


@pytest.mark.parametrize("explicit", [False, True])
def test_native_lookup_retry_preserves_executor(tmp_path, monkeypatch, explicit):
    import _adaptive_apple_coreai as native
    from adaptive_apple import coreai, recovery
    from adaptive_apple.benchmarks.basic import graph
    from adaptive_apple.runtime import Runtime

    marker = "Foundation._GenericObjCError 0"
    assert not recovery.lookup_failure(RuntimeError(f"no usable entries: {marker}"))
    assert not recovery.lookup_failure(native.FunctionLoadError("other error"))
    monkeypatch.setenv("COREAI_JIT_EXECUTOR", "native")
    monkeypatch.setattr(recovery, "_prime", lambda *_: pytest.fail("healthy model must not be primed"))
    stage = "load" if explicit else "compile"
    original = getattr(coreai.Runtime, stage)
    calls = []

    async def once(jit, *args, **kwargs):
        calls.append(jit.executor)
        if len(calls) == 1:
            raise native.FunctionLoadError(marker)
        return await original(jit, *args, **kwargs)

    async def run():
        jit = Runtime(device="ane", recovery_dir=tmp_path)
        g = graph()
        path, _ = await jit.compile_without_load(g)
        g.builder = None
        # A change in the ambient executor must not redirect verification or reload.
        monkeypatch.setenv("COREAI_JIT_EXECUTOR", "invalid")
        monkeypatch.setattr(coreai.Runtime, stage, once)
        if explicit:
            k = await jit.load(path)
        else:
            k, source = await jit.compile(g)
            assert source == "disk"
        assert calls == ["native", "native"] and k.executor == "native"
        assert jit.load_recovery(k)["method"] == "reopen"
        x = np.arange(4, dtype=np.float32)
        out = await jit.launch(k, {"x": x})
        np.testing.assert_array_equal(out["y"].numpy(), x + 1)

    asyncio.run(run())


def test_diagnostic_never_rebuilds(tmp_path, monkeypatch):
    from adaptive_apple.benchmarks import graphs
    from adaptive_apple.benchmarks.recovery_check import check_one

    monkeypatch.setattr(graphs, "build", lambda *_: pytest.fail("unexpected graph build"))
    with pytest.raises(RuntimeError, match="previously committed"):
        asyncio.run(check_one("original", 32, tmp_path, False))
    assert not list((tmp_path / "assets").rglob(".committed"))


@pytest.mark.parametrize("explicit", [False, True])
def test_repair_then_launch(tmp_path, monkeypatch, explicit):
    from coreai import runtime as rt
    from adaptive_apple.coreai import verify_asset
    from adaptive_apple import ane_cache, recovery
    from adaptive_apple.benchmarks.basic import graph
    from adaptive_apple.runtime import Runtime

    targeted = os.getenv("ADAPTIVE_COREAI_TEST_INVALIDATE") == "1"
    method = "invalidate" if targeted else "prime"
    options = dict(invalidate_ane_cache=True) if targeted else dict(recovery_dir=tmp_path)
    actions, lookups = [], []
    original = rt.AIModel.load_function

    def stale(model, name):
        lookups.append(name)
        if not actions:
            raise RuntimeError("Foundation._GenericObjCError 0")
        return original(model, name)

    if targeted:
        delete = ane_cache.invalidator()

        def invalidate(model):
            delete(model)
            actions.append(model.parent)

        monkeypatch.setattr(ane_cache, "invalidator", lambda: invalidate)
    else:
        prime = recovery._prime

        def invoke_child(asset, scratch):
            prime(asset, scratch)
            actions.append(asset)

        monkeypatch.setattr(recovery, "_prime", invoke_child)
    monkeypatch.setattr(rt.AIModel, "load_function", stale)

    async def run():
        jit, g = Runtime(device="ane", **options), graph(n=9, bias=17)
        if explicit:
            path, _ = await jit.compile_without_load(g)
            k = await jit.load(path)
        else:
            k, source = await jit.compile(g)
            assert source == "build"
            path = Path(k.path)
            g.builder = None
            assert await jit.compile(g) == (k, "memory")
        record = jit.load_recovery(k)
        assert record["method"] == method and record["entry"] == "main"
        assert record["recovery_ms"] > 0 and "GenericObjCError" in record["original_error"]
        record.clear()
        assert jit.load_recovery(k)["method"] == method
        assert actions == [path.resolve()] and lookups == ["main"] * 3
        assert verify_asset(path)["id"] == g.id
        assert k.device == "ane"
        x = np.arange(9, dtype=np.float32)
        y = await jit.launch(k, {"x": x})
        np.testing.assert_array_equal(y["y"].numpy(), x + 17)
        assert jit.load_recovery(await jit.load(path)) is None
        assert len(actions) == 1

    asyncio.run(run())
    assert not list(tmp_path.glob("ane-prime-*"))


def test_transient_failure_does_not_evict(tmp_path, monkeypatch):
    from coreai import runtime as rt
    from adaptive_apple import recovery
    from adaptive_apple.benchmarks.basic import graph
    from adaptive_apple.routing import Router
    from adaptive_apple.runtime import Runtime

    calls = []
    original = rt.AIModel.load_function

    def transient(model, name):
        calls.append(name)
        if len(calls) == 1:
            raise RuntimeError("Foundation._GenericObjCError 0")
        return original(model, name)

    monkeypatch.setattr(rt.AIModel, "load_function", transient)
    monkeypatch.setattr(recovery, "_prime", lambda *_: pytest.fail("unnecessary repair"))

    async def run():
        router, g = Router(tmp_path, {}, ["ane/weighted"]), graph()
        await Runtime(device="ane").compile_without_load(g)
        g.builder = None
        choice, jit, k, source = await router.compile(
            lambda _: (g.freeze(), {}), required=["main"], recovery_dir=tmp_path)
        assert choice.device == k.device == "ane"
        assert source == "disk" and jit.load_recovery(k)["method"] == "reopen"
        assert await jit.compile(g) == (k, "memory")
        assert len(calls) == 3

    asyncio.run(run())


def test_configuration_is_explicit(tmp_path, monkeypatch):
    from adaptive_apple import ane_cache
    from adaptive_apple.runtime import Runtime

    monkeypatch.delenv(ane_cache.LIBRARY_ENV, raising=False)
    with pytest.raises(ValueError, match="either"):
        Runtime(device="ane", recovery_dir=tmp_path, invalidate_ane_cache=True)
    with pytest.raises(TypeError, match="bool"):
        Runtime(device="ane", invalidate_ane_cache="false")
    with pytest.raises(RuntimeError, match=ane_cache.LIBRARY_ENV):
        Runtime(device="ane", invalidate_ane_cache=True)
    for device in ("auto", "default", "cpu", "gpu", None):
        Runtime(device=device, invalidate_ane_cache=True)


def test_only_function_lookup_can_recover(tmp_path, monkeypatch):
    from coreai import runtime as rt
    from adaptive_apple import recovery
    from adaptive_apple.benchmarks.basic import graph
    from adaptive_apple.runtime import Runtime

    monkeypatch.setattr(recovery, "repair", lambda *a, **k: pytest.fail("unexpected recovery"))
    message = "Foundation._GenericObjCError 0"

    def stale(*_):
        raise RuntimeError(message)

    async def open_failure(*_):
        raise RuntimeError(message)

    async def run():
        jit = Runtime(device="ane", recovery_dir=tmp_path)
        g = graph()
        g.builder = stale
        with pytest.raises(RuntimeError, match="GenericObjCError"):
            await jit.compile(g)
        path, _ = await jit.compile_without_load(graph())
        with monkeypatch.context() as m:
            m.setattr(rt.AIModel, "load", open_failure)
            with pytest.raises(RuntimeError, match="GenericObjCError"):
                await jit.load(path)
        with monkeypatch.context() as m:
            m.setattr(rt.AIModel, "load_function", stale)
            for other in (Runtime(device="ane"), Runtime(device="gpu", recovery_dir=tmp_path)):
                with pytest.raises(RuntimeError, match="GenericObjCError"):
                    await other.load(path)
        (path / "meta.json").write_text("{}")
        with pytest.raises(ValueError, match="corrupt"):
            await jit.load(path)

    asyncio.run(run())


def test_bounded_failure_and_no_cross_request_state(tmp_path, monkeypatch):
    from coreai import runtime as rt
    from adaptive_apple import recovery
    from adaptive_apple.benchmarks.basic import graph
    from adaptive_apple.runtime import Runtime

    attempts = []

    def stale(*_):
        raise RuntimeError("Foundation._GenericObjCError 0")

    monkeypatch.setattr(rt.AIModel, "load_function", stale)
    monkeypatch.setattr(recovery, "_prime", lambda asset, _: attempts.append(asset))

    async def run():
        jit = Runtime(device="ane", recovery_dir=tmp_path)
        path, _ = await jit.compile_without_load(graph())
        for i in (1, 2):
            with pytest.raises(RuntimeError, match="GenericObjCError.*ANE recovery failed"):
                await jit.load(path)
            assert attempts == [path.resolve()] * i

    asyncio.run(run())
