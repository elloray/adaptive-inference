from pathlib import Path

import pytest

from adaptive_inference import planning
from adaptive_inference.hardware import publish

pytest.importorskip("adaptive_apple.routing")


def calibration():
    candidates = ("cpu/paged", "gpu/torch-mps", "ane/coreai")
    data = dict(context={"hardware": "test"}, candidates={k: planning.CANDIDATES[k] for k in candidates},
                lengths=[8], windows=[], failures=[{"candidate": "ane/coreai"}])
    for name in candidates:
        for i in range(3):
            for phase in ("prefill", "decode", "request16"):
                ms, mj = {"cpu/paged": (1., 3.), "gpu/torch-mps": (2., 1.), "ane/coreai": (.5, .5)}[name]
                data["windows"].append(dict(round=i, phase=phase, stage="calibrate", candidate=name,
                                            length=8, ms=ms, mj=mj, max_error=.001))
    return data


def test_whole_request_selection(tmp_path, monkeypatch):
    data = calibration()
    monkeypatch.setattr(planning, "identity", lambda model: data["context"])
    choices = planning.create_plans(data, tmp_path)
    assert choices["8/16"]["energy"]["candidate"] == "gpu/torch-mps"
    pick = lambda n, count, goal: planning.select(Path("."), tmp_path, n, count, goal)
    assert pick(8, 1, "energy").candidate == "gpu/torch-mps"
    assert pick(8, 16, "latency").candidate == "cpu/paged"
    assert not pick(8, 15, "latency").calibrated
    assert not pick(9, 1, "energy").calibrated
    monkeypatch.setattr(planning, "identity", lambda model: {"hardware": "changed"})
    assert not pick(8, 16, "energy").calibrated
    publish(tmp_path/"index.json", {"candidates": ["unknown"]})
    assert not pick(8, 1, "energy").calibrated


def test_power_missing_and_evaluation_cannot_retrain(tmp_path):
    data = calibration()
    for r in data["windows"]:
        r["mj"] = None
    data["windows"] += [dict(r, stage="evaluate", mj=100, ms=.001) for r in data["windows"]]
    result = planning.create_plans(data, tmp_path)
    choice = result["8/16"]["energy"]
    assert not choice["calibrated"] and "latency fallback" in choice["reason"]
    assert choice["candidate"] == "cpu/paged"


def test_fingerprint_changes_with_model_and_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(planning, "version", lambda name: "test")
    monkeypatch.setattr(planning.subprocess, "check_output", lambda *args, **kwargs: "test\n")
    monkeypatch.setenv("COREAI_JIT_GRAPH_OPTIONS", "{}")
    weight = tmp_path / "model.safetensors"
    weight.write_bytes(b"first")
    before = planning.identity(tmp_path)
    weight.write_bytes(b"other")
    assert before != planning.identity(tmp_path)
    weight.write_bytes(b"first")
    assert before == planning.identity(tmp_path)
    monkeypatch.setenv("COREAI_JIT_GRAPH_OPTIONS", '{"tune":"new"}')
    assert before != planning.identity(tmp_path)
    monkeypatch.setenv("COREAI_JIT_GRAPH_OPTIONS", "{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    assert before != planning.identity(tmp_path)


def test_rejected_plan_cannot_force_a_failed_engine(tmp_path, monkeypatch):
    data = calibration()
    monkeypatch.setattr(planning, "identity", lambda model: data["context"])
    planning.create_plans(data, tmp_path)
    router = planning.router_for(tmp_path, data["context"], data["candidates"], 8, 16)
    import json
    plan = json.loads(router.path.read_text())
    for k in ("auto/energy", "auto/latency"):
        plan["plans"][k]["candidate"] = "ane/coreai"
    publish(router.path, plan)
    choice = planning.select(Path("."), tmp_path, 8, 16, "energy")
    assert not choice.calibrated and choice.candidate == "cpu/paged"
