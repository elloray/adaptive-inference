import json
from datetime import datetime, timezone

import pytest
from adaptive_apple.routing import Router, scores
from adaptive_apple.benchmarks.power import integrate, read_log


def rows_for(name, latency, energy, phase="encode"):
    return [dict(candidate=name, round=i, ms=latency, mj=energy, max_error=.001, phase=phase)
            for i in range(3)]


def test_plans(tmp_path):
    def router(n=4):
        return Router(tmp_path, {"length": n}, ["gpu/base", "ane/heads"])

    assert not router().choose().calibrated
    rows = rows_for("gpu/base", 1, 3) + rows_for("ane/heads", 2, 1)
    router().fit(rows, "encode")
    assert router().choose("latency").device == "gpu"
    assert router().choose("energy").device == "ane"
    assert router().choose("balanced").device == "ane"
    assert router().choose("energy", "gpu").device == "gpu"
    assert not router(8).choose().calibrated
    rows[-1]["max_error"] = .005
    router().fit(rows, "encode", failed={"ane/heads"})
    assert router().choose("energy").device == "gpu"
    with pytest.raises(RuntimeError):
        router().choose("latency", "ane")
    router().fit(rows_for("gpu/base", 1, None), "encode")
    assert "fallback" in router().choose("balanced").reason
    assert not router().choose("energy").calibrated
    router().path.write_text("{")
    assert not router().choose().calibrated


def test_edp_and_noise(tmp_path):
    rows = rows_for("gpu/a", 1, 3)
    rows[0].update(ms=3, mj=1)
    rows[1].update(ms=2, mj=2)
    assert scores(rows, "encode", "balanced") == [3, 4, 3]
    assert not scores(rows[:2], "encode", "latency")
    r = Router(tmp_path, {}, ["gpu/a", "ane/b"])
    r.fit(rows + rows_for("ane/b", 1.99, 2), "encode")
    assert "retain" in r.choose().reason


def test_request_confirmation(tmp_path):
    r = Router(tmp_path, {"steps": 16}, ["gpu/a", "ane/b"])
    rows = []
    for c, step, request in [("gpu/a", 1, 22), ("ane/b", .9, 26)]:
        rows += rows_for(c, 4, 10, "prefill")
        rows += rows_for(c, step, 3, "decode")
        rows += rows_for(c, request, 59, "request16")
    plan = r.fit(rows, "request16", 16)["auto/latency"]
    assert plan["predicted"] == "ane/b"
    assert r.choose().candidate == "gpu/a"


def test_trim(tmp_path):
    path = tmp_path / "test.jsonl"
    log = [dict(timestamp=datetime.fromtimestamp(t/10, timezone.utc).isoformat(),
                chip_power=2, cpu_power=.5, gpu_power=1, ane_power=0) for t in range(21)]
    path.write_text("".join(json.dumps(x) + "\n" for x in log))
    samples = read_log(path)
    r = integrate(dict(start=0, end=2, ms=4), samples)
    assert r["samples"] == 17 and r["mj"] == 8
    assert integrate(dict(start=0, end=1, ms=4), samples)["mj"] is None


def test_malformed_and_stale(tmp_path):
    r = Router(tmp_path, {"steps": 16}, ["gpu/a", "ane/b"])
    r.fit(rows_for("ane/b", 1, 5) + rows_for("gpu/a", 2, 8), "encode")
    data = json.loads(r.path.read_text())
    data["plans"]["auto/latency"]["candidate"] = "gpu/unavailable"
    r.path.write_text(json.dumps(data))
    assert not r.choose().calibrated
    data["key"] = "old toolchain"
    r.path.write_text(json.dumps(data))
    assert not r.choose("energy").calibrated


def test_incomplete_measurements(tmp_path):
    r = Router(tmp_path, {"length": 64}, ["gpu/a", "ane/b"])
    rows = rows_for("gpu/a", 2, 4) + rows_for("ane/b", 1, None)
    r.fit(rows, "encode")
    assert r.choose("energy").candidate == "gpu/a"
    assert r.choose("latency").candidate == "ane/b"
    rows[-1]["ms"] = float("nan")
    r.fit(rows, "encode")
    assert r.choose("latency").candidate == "gpu/a"
    with pytest.raises(RuntimeError):
        r.choose(device="ane")


def test_stable_and_qualified_fallback(tmp_path, monkeypatch):
    import asyncio
    from adaptive_apple import routing

    names = ["gpu/base", "ane/a", "ane/b", "cpu/base", "default/base"]
    r = Router(tmp_path, {}, names)
    r.fit(sum([rows_for(n, ms, 1) for n, ms in zip(names, (4, 1.01, 1, 5, 3))], []), "encode")
    assert r.choose().candidate == "ane/a"
    assert r.choose(device="default").candidate == "default/base"
    assert r.choose(device="cpu").candidate == "cpu/base"
    attempts = []

    class Fake:
        def __init__(self, device):
            assert device == "ane"

        async def compile(self, graph, options):
            attempts.append(graph)
            return graph, "memory"

        def require(self, kernel, *entries):
            if kernel == "a" or "missing" in entries:
                raise RuntimeError("isolated load failure")

    monkeypatch.setattr(routing, "_make_runtime", Fake)
    choice, *_ = asyncio.run(r.compile(lambda s: (s, {}), device="ane", required=("main",)))
    assert choice.candidate == "ane/b" and "fallback" in choice.reason
    assert attempts == ["a", "b"]
    with pytest.raises(RuntimeError, match="no loadable"):
        asyncio.run(r.compile(lambda s: (s, {}), device="ane", required=("missing",)))


def test_veto_does_not_change_device_or_replay(tmp_path, monkeypatch):
    import asyncio
    from adaptive_apple import routing

    names = ["ane/main", "ane/extra", "cpu/base"]
    r = Router(tmp_path, {}, names)
    r.fit(sum([rows_for(n, ms, 1) for n, ms in zip(names, (1, 2, 3))], []), "encode")
    attempts = []

    class Fake:
        def __init__(self, device):
            assert device == "ane"

        async def compile(self, graph, options):
            attempts.append(graph)
            return graph, "memory"

    monkeypatch.setattr(routing, "_make_runtime", Fake)
    choice, *_ = asyncio.run(r.compile(lambda s: (s, {}), device="ane", eligible={"ane/extra"}))
    assert choice.candidate == "ane/extra" and "validation" in choice.reason
    with pytest.raises(RuntimeError, match="no loadable"):
        asyncio.run(r.compile(lambda s: (s, {}), device="ane", eligible={"cpu/base"}))
    assert attempts == ["extra"]


def energy_rows(name, ms, values):
    requests = rows_for(name, ms, 0, "request16")
    for row, mj in zip(requests, values):
        row["mj"] = mj
    return rows_for(name, 3, 10, "prefill") + rows_for(name, 1, 4, "decode") + requests


def test_paired_request_energy(tmp_path):
    # The slower peer has a lower median but loses two matched rounds,
    # including the worst observed round. No model or device-specific rule.
    data = (energy_rows("gpu/base", 400, [3000, 3100, 3200])
            + energy_rows("ane/quick", 60, [396, 489, 532])
            + energy_rows("ane/slow", 100, [459, 469, 608]))
    router = Router(tmp_path, {"steps": 16}, ["gpu/base", "ane/slow", "ane/quick"])
    plans = router.fit(data[::-1], "request16", 16)
    assert plans["auto/energy"]["candidate"] == "ane/quick"
    assert "paired median" in router.choose("energy", "ane").reason
    assert router.choose("energy", "gpu").candidate == "gpu/base"
    assert router.choose("latency").candidate == "ane/quick"
    assert router.choose("balanced").candidate == "ane/quick"
    assert json.loads(router.key)["version"] == 3


def test_archived_energy_policy_is_only_used_for_replay(tmp_path):
    from adaptive_apple.benchmarks.report import _OriginalRouter, audit_plans

    data = (energy_rows("gpu/base", 400, [3000, 3100, 3200])
            + energy_rows("ane/quick", 60, [396, 489, 532])
            + energy_rows("ane/slow", 100, [459, 469, 608]))
    args = (tmp_path / "plans", {"steps": 16, "phase": "request16"},
            ["gpu/base", "ane/slow", "ane/quick"])
    archived = _OriginalRouter(*args)
    archived.fit(data, "request16", 16)
    selection = dict(phase="request16", goal="energy", device="auto", candidate="ane/slow")
    runs = [dict(mode="calibrate", context={}, seed=71, failures=[], rows=data),
            dict(mode="evaluate", context={}, seed=907, selection=[selection])]
    assert audit_plans(tmp_path, runs) == 1
    assert not Router(*args).choose("energy").calibrated
    runs[1]["seed"] = runs[0]["seed"] + 1
    with pytest.raises(ValueError, match="session seed"):
        audit_plans(tmp_path, runs)


@pytest.mark.parametrize("quick,slow", [
    ([550, 540, 535], [405, 380, 410]),  # clear energy win
    ([396, 489, 532], [459, 469, 512]),  # quick has higher peak
    ([396, 489, None], [459, 469, 608]),  # no power in one quick round
    ([485, 510, 530], [450, 470, 560]),  # paired lead outside dispersion
])
def test_energy_guard_keeps_supported_winner(tmp_path, quick, slow):
    data = (energy_rows("ane/base", 400, [3000, 3100, 3200])
            + energy_rows("gpu/b", 60, quick) + energy_rows("gpu/a", 100, slow))
    router = Router(tmp_path, {}, ["ane/base", "gpu/a", "gpu/b"])
    router.fit(data, "request16", 16)
    assert router.choose("energy").candidate == "gpu/a"


def test_benchmark_reserves_space_on_output_cache_and_temp_volumes(monkeypatch, tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    from adaptive_apple.benchmarks import benchmark

    work = tmp_path.resolve()
    cache = work / "cache"
    cache.mkdir()
    monkeypatch.setenv("CFFIXED_USER_HOME", str(work))
    monkeypatch.setenv("COREAI_JIT_CACHE_DIR", str(cache / "new"))
    monkeypatch.setattr(benchmark.tempfile, "gettempdir", lambda: str(work))
    gib = 1024**3
    available = {Path("/"): 1.5 * gib, work: 3 * gib, cache: 3 * gib}
    monkeypatch.setattr(benchmark.shutil, "disk_usage", lambda p: SimpleNamespace(free=available[p]))
    benchmark.check_space(work)
    for root in available:
        previous = available[root]
        available[root] = .9 * gib if root == Path("/") else 1.9 * gib
        with pytest.raises(RuntimeError, match="low disk space"):
            benchmark.check_space(work)
        available[root] = previous


@pytest.mark.parametrize("suite,expected", [(1, "ane/slow"), (2, "ane/first")])
def test_distinct_v2_plans_only_replayed_offline(tmp_path, suite, expected):
    from adaptive_apple.benchmarks.report import _OrderedRouter, _PairedRouter, audit_plans

    data = (energy_rows("gpu/base", 400, [3000]*3)
            + energy_rows("ane/first", 150, [401]*3)
            + energy_rows("ane/slow", 100, [400]*3))
    ctx = dict(suite=suite, length=2048)
    key = dict(**ctx, steps=16, phase="request16")
    args = (tmp_path / "plans", key, ["gpu/base", "ane/first", "ane/slow"])
    archived = (_PairedRouter if suite == 1 else _OrderedRouter)(*args)
    archived.fit(data, "request16", 16)
    assert archived.choose("energy").candidate == expected
    assert not Router(*args).choose("energy").calibrated
    assert audit_plans(tmp_path, [dict(mode="calibrate", context=ctx, rows=data, failures=[])]) == 1


def test_separate_cli_runs_use_recorded_seed_and_shape(tmp_path):
    from adaptive_apple.benchmarks.benchmark import check_evaluation_seed

    ctx = dict(task="encoder", length=4096, invalidate_ane_cache=True)
    with pytest.raises(RuntimeError, match="no matching"):
        check_evaluation_seed(tmp_path, ctx, 71)
    path = tmp_path / "calibrate-encoder-4096.json"
    path.write_text(json.dumps(dict(context=ctx, mode="calibrate", seed=1911, complete=True)))
    check_evaluation_seed(tmp_path, ctx, 71)
    for seed in [1910, 1911, 1912]:
        with pytest.raises(RuntimeError, match="session seed"):
            check_evaluation_seed(tmp_path, ctx, seed)
    with pytest.raises(RuntimeError, match="stale"):
        check_evaluation_seed(tmp_path, dict(ctx, invalidate_ane_cache=False), 71)
    with pytest.raises(RuntimeError, match="no matching"):
        check_evaluation_seed(tmp_path, dict(ctx, length=2048), 71)


def test_router_separates_opt_in_recovery_and_accepts_path(tmp_path, monkeypatch):
    import asyncio
    from adaptive_apple import routing

    options = []

    class Fake:
        def __init__(self, **kwargs):
            options.append(kwargs)

        async def compile(self, graph, options):
            return graph, "memory"

    monkeypatch.setattr(routing, "_make_runtime", Fake)
    router = Router(tmp_path, {}, ["ane/main"])
    for kwargs in ({}, {"recovery_dir": tmp_path}, {"recovery_dir": str(tmp_path)}, {"invalidate_ane_cache": True}):
        asyncio.run(router.compile(lambda s: (s, {}), **kwargs))
    assert options == [dict(device="ane"), dict(device="ane", recovery_dir=str(tmp_path.resolve())),
                       dict(device="ane", invalidate_ane_cache=True)]
