"""Small, opt-in device regressions. Crash-prone SDK work stays in children."""
import json
import os
import subprocess
import sys
import warnings

import pytest

from adaptive_apple.benchmarks.benchmark import home_env
from adaptive_apple.benchmarks.power import exclusive

pytestmark = pytest.mark.skipif(os.getenv("ADAPTIVE_COREAI_TEST_DEVICE") != "1",
                                reason="opt-in Core AI device tests")


@pytest.fixture(scope="module", autouse=True)
def device_lock():
    with exclusive():
        yield


@pytest.mark.parametrize("kind,device", [
    ("original", "gpu"), ("heads", "ane"), ("fused", "ane"), ("dynamic", "gpu"),
    ("fixed", "ane"), ("split_channels", "ane"), ("split_heads", "ane"),
    ("q128", "ane"), ("hq256", "ane"),
    ("full", "gpu"), ("explicit", "gpu"), ("slice", "gpu"), ("gated", "ane"),
])
def test_transformer(tmp_path, kind, device):
    # Isolate unrelated variants in both caches. Reopen the same asset and
    # specialization in a second process. Ordinary checks must never recover.
    env = home_env(tmp_path / "home")
    env["COREAI_JIT_CACHE_DIR"] = str(tmp_path / "jit")
    targeted = device == "ane" and os.getenv("ADAPTIVE_COREAI_TEST_INVALIDATE") == "1"
    command = [sys.executable, "-m", "adaptive_apple.benchmarks.validate", "32", kind, device, "907"]
    if targeted:
        command.append("--invalidate-ane-cache")
    for origin in ("build", "disk"):
        p = subprocess.run(command, capture_output=True, timeout=150, text=True, env=env)
        assert p.returncode == 0, (origin, p.returncode, p.stderr)
        result = json.loads(p.stdout)
        assert result["cache"] == origin and result["device"] == device
        if result["recovered"]:
            assert targeted, "unexpected recovery in a strict device test"
            warnings.warn(f"{kind} ({origin}) required targeted ANE recovery", RuntimeWarning)
        assert result["max_error"] < .005
        if kind in {"full", "explicit", "slice", "gated", "fixed", "split_channels", "split_heads"}:
            assert len(result["errors"]) == 21
