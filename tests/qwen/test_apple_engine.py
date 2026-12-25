"""Opt-in real inference through the public model API and command line."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from adaptive_inference import Engine
from adaptive_inference.hardware import exclusive

pytestmark = pytest.mark.skipif(os.getenv("ADAPTIVE_QWEN_TEST_DEVICE") != "1",
                                reason="opt-in Qwen2 device checks")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    from experiments.validate import checkpoint
    with exclusive():
        root = tmp_path_factory.mktemp("offline")
        checkpoint(root)
        yield root


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("COREAI_JIT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COREAI_JIT_EXECUTOR", "native")


@pytest.mark.parametrize("device", ["cpu", "mps", "coreai", "coreai-gpu", "coreai-ane"])
def test_logits_and_kv(model, device):
    from experiments.qwen_check import validate
    result = validate(model, device, seeds=(71,), lengths=(8,))
    assert result["qualified"]


@pytest.mark.parametrize("device", ["cpu", "mps", "coreai", "coreai-gpu", "coreai-ane"])
def test_unseen_lengths_and_capacity_boundaries(model, device):
    """Cover single-token prefill and both sides of the 32- and 64-slot boundaries."""
    from experiments.qwen_check import validate
    result = validate(model, device, seeds=(1234,), lengths=(1, 31, 33, 65, 128))
    for case in result["cases"]:
        assert case["qualified"], (case["length"], case["max_relative_l2"])


def test_native_sessions(model):
    import numpy as np
    with Engine(model, devices=["coreai"]) as engine:
        with pytest.raises(ValueError, match="batch"):
            engine.session(batch=2)
        with engine.session() as a, engine.session() as b:
            ids = engine.encode("a b c")
            a.check_length(32)
            x = a.forward(ids)
            assert a.trace[0]["cache"] == "build"
            np.testing.assert_array_equal(x, b.forward(ids))
            assert b.trace[0]["cache"] == "memory"
            assert a.kernel is b.kernel and a.kv is not b.kv
            for bad in (np.array([[-1]]), np.array([[32]]), np.array([[.4]]), np.array([[]]), ids):
                with pytest.raises(ValueError):
                    a.forward(bad)
            with pytest.raises(ValueError, match="capacity"):
                a.check_length(33)
            assert a.used == b.used == 3
            a.forward(ids[:, :1])
            assert a.used == 4 and b.used == 3
            a.reset()
            assert a.kv is None and a.used == 0
            np.testing.assert_array_equal(x, a.forward(ids))
        assert engine.kv_budget.available == engine.kv_budget.total
        with pytest.raises(RuntimeError, match="invalid"):
            a.forward(ids)
        with pytest.raises(ValueError):
            engine.generate("", 1, stream=False)
        with pytest.raises(ValueError, match="context"):
            engine.generate("a", 2049, stream=False)


def test_native_budget(model):
    with Engine(model, devices=["coreai"]) as first:
        first.load()
        # At capacity 32 the two-layer model retains 4 KiB plus 4 KiB for
        # the functional update. Only one such session can run concurrently.
        size = first.parameter_bytes + 8192
    with Engine(model, devices=["coreai"], memory_budget=size) as engine:
        with engine.session() as a, engine.session() as b:
            ids = engine.encode("a b")
            a.forward(ids)
            with pytest.raises(MemoryError):
                b.forward(ids)
            a.close()
            b.forward(ids)
            assert engine.kv_budget.available == 0


def test_native_different_checkpoint_same_shapes(model, tmp_path):
    import numpy as np
    import shutil
    from safetensors.numpy import load_file, save_file
    other = tmp_path / "other"
    shutil.copytree(model, other)
    weights = load_file(other / "model.safetensors")
    weights["lm_head.weight"] = -weights["lm_head.weight"]
    save_file(weights, other / "model.safetensors")
    with Engine(model, devices=["coreai"]) as original, Engine(other, devices=["coreai"]) as changed:
        with original.session() as a, changed.session() as b:
            ids = original.encode("a b c")
            before, after = a.forward(ids), b.forward(ids)
            assert a.trace[0]["cache"] == b.trace[0]["cache"] == "build"
            assert a.kernel.path != b.kernel.path
            np.testing.assert_allclose(before, -after, atol=1e-6)


def test_native_cli_reopen_without_torch(model, tmp_path):
    with Engine(model) as cpu:
        text = cpu.generate("a b c", 16, stream=False)
        wanted = cpu.last["generated_ids"]
    for origin in ("build", "disk"):
        report = tmp_path / (origin + ".json")
        script = """
import sys
sys.modules["torch"] = sys.modules["transformers"] = None
from adaptive_inference.__main__ import main
main()
"""
        result = subprocess.run([sys.executable, "-c", script, "generate", model, "a b c",
                                 "--device", "coreai", "--output", report], capture_output=True,
                                text=True, timeout=90, check=True)
        assert result.stdout.rstrip("\n") == text
        request = json.loads(report.read_text())["last_request"]
        assert request["generated_ids"] == wanted and request["steps"][0]["cache"] == origin
        assert [step["incoming"] for step in request["steps"]] == [3] + [1]*15
