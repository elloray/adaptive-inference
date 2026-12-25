import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

from adaptive_apple.benchmarks import benchmark


def test_disposable_workers(tmp_path, monkeypatch):
    old = os.environ.get("HOME")
    seen = []

    def run(cmd, *, env, **kwargs):
        assert env["HOME"] == env["CFFIXED_USER_HOME"]
        assert env["COREAI_JIT_CACHE_DIR"] == "keep"
        home = Path(env["HOME"])
        assert home.parent == tmp_path and (home/"Library/Caches").is_dir()
        seen.append(home)
        return SimpleNamespace(returncode=0, stdout='{"rows": []}')

    monkeypatch.setenv("COREAI_JIT_CACHE_DIR", "keep")
    monkeypatch.setattr(benchmark.subprocess, "run", run)
    for _ in range(2):
        result, failure = benchmark.child({}, 1, fresh_root=tmp_path)
        assert not failure and result == {"rows": []}
    assert seen[0] != seen[1] and not any(p.exists() for p in seen)
    assert os.environ.get("HOME") == old


def test_disposable_timeout(tmp_path, monkeypatch):
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired("sdk", 1)

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    result, failure = benchmark.child({}, 1, fresh_root=tmp_path)
    assert result is None and "timeout" in failure["reason"]
    assert not list(tmp_path.iterdir())
