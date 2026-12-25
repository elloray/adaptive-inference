"""Policy, failure and locking checks without an SDK, a model or the Swift runtime."""
import asyncio
import os
from pathlib import Path
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from adaptive_apple import ane_cache, recovery


ERROR = "Foundation._GenericObjCError 0"


def test_diagnostic_rejects_ane_slice_before_open(tmp_path):
    from adaptive_apple.benchmarks.recovery_check import check_one

    with pytest.raises(ValueError, match="slice_update"):
        asyncio.run(check_one("slice", 32, tmp_path, False))


def test_helper_requires_explicit_path(monkeypatch, tmp_path):
    monkeypatch.delenv(ane_cache.LIBRARY_ENV, raising=False)
    with pytest.raises(RuntimeError, match=ane_cache.LIBRARY_ENV):
        ane_cache.invalidator()
    monkeypatch.setenv(ane_cache.LIBRARY_ENV, "relative.dylib")
    with pytest.raises(RuntimeError, match="absolute path"):
        ane_cache.invalidator()
    path = tmp_path / "trusted.dylib"
    path.touch()
    monkeypatch.setenv(ane_cache.LIBRARY_ENV, str(path))
    called = []

    def delete(source):
        called.append(source)
        return 17

    def load(file):
        assert file == str(path)
        return SimpleNamespace(adaptive_apple_delete_ane_specialization=delete)

    monkeypatch.setattr(ane_cache.ctypes, "CDLL", load)
    source = tmp_path / "路径 with spaces" / "model.aimodel"
    with pytest.raises(RuntimeError, match="invalidation failed: 17"):
        ane_cache.invalidator()(source)
    assert called == [os.fsencode(source)]


@pytest.mark.parametrize("timeout", [True, False])
def test_child_isolation_and_cleanup(tmp_path, monkeypatch, timeout):
    previous = os.environ.get("HOME")
    seen = []

    def run(command, **kwargs):
        env = kwargs["env"]
        home = Path(env["HOME"])
        assert env["CFFIXED_USER_HOME"] == env["TMPDIR"] == str(home)
        assert home.parent == tmp_path and (home / "Library/Caches").is_dir()
        assert command == [sys.executable, "-m", "adaptive_apple.recovery", str(tmp_path)]
        assert kwargs["timeout"] == 60
        seen.append(home)
        if timeout:
            raise subprocess.TimeoutExpired(command, 60)
        return SimpleNamespace(returncode=7, stderr="isolated failure")

    monkeypatch.setattr(recovery.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired if timeout else RuntimeError):
        recovery._prime(tmp_path, tmp_path)
    assert len(seen) == 1 and not seen[0].exists()
    assert os.environ.get("HOME") == previous


@pytest.fixture
def asset(monkeypatch, tmp_path):
    pytest.importorskip("fcntl")
    root = tmp_path / "asset"
    root.mkdir()
    (root / ".committed").touch()

    def verify(path):
        assert path == root.resolve()
        return {"entries": {"prefill": {}, "decode": {}}}

    monkeypatch.setitem(sys.modules, "adaptive_apple.coreai", SimpleNamespace(verify_asset=verify))
    return root


@pytest.mark.parametrize("stage", ["manifest", "model", "partial", "other", "missing"])
def test_failed_checks_never_invalidate(asset, monkeypatch, stage):
    def lookup(name):
        if name == "decode":
            if stage == "partial":
                return object()
            if stage == "other":
                raise RuntimeError("unrelated device failure")
            if stage == "missing":
                raise KeyError(name)
        raise RuntimeError(ERROR)

    def opened(path):
        assert path == asset / "model.aimodel"
        if stage == "model":
            raise RuntimeError(ERROR)
        return SimpleNamespace(load_function=lookup)

    if stage == "manifest":
        def corrupt(path):
            raise ValueError("damaged manifest")
        monkeypatch.setattr(sys.modules["adaptive_apple.coreai"], "verify_asset", corrupt)
        monkeypatch.setattr(recovery, "_open", lambda *_: pytest.fail("unverified asset"))
    else:
        monkeypatch.setattr(recovery, "_open", opened)

    with pytest.raises((ValueError, KeyError, RuntimeError)):
        recovery.repair(asset, invalidate=lambda *_: pytest.fail("unexpected eviction"), scratch=None)


def test_concurrent_recheck_repairs_once(asset, monkeypatch):
    import fcntl

    calls = []
    barrier = threading.Barrier(2)

    def lookup(name):
        if not calls:
            raise RuntimeError(ERROR)
        return object()

    def invalidate(model):
        assert model == asset / "model.aimodel"
        with (asset / ".committed").open("rb") as second:
            with pytest.raises(BlockingIOError):
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(model)

    def worker():
        barrier.wait(timeout=10)
        return recovery.repair(asset, invalidate=invalidate, scratch=None)["method"]

    monkeypatch.setattr(recovery, "_open", lambda _: SimpleNamespace(load_function=lookup))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker) for _ in range(2)]
        assert sorted(f.result(timeout=10) for f in futures) == ["invalidate", "reopen"]
    assert len(calls) == 1
    with (asset / ".committed").open("rb") as marker:
        fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
