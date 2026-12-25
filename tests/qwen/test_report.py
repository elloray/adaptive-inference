"""Small synthetic unit cases only. The device harness never consumes this data."""
from datetime import datetime, timezone
import gzip
import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("adaptive_apple.routing")

from adaptive_inference.hardware import publish
from adaptive_apple.benchmarks.power import integrate, read_log
from experiments.qwen_measure import PHASES, summary
from experiments.qwen_report import aggregate, evidence


@pytest.mark.parametrize("mode, extensions", [("off", 0), ("enough", 0), ("delayed", 1), ("stopped", 12)])
def test_meter_gaps_keep_the_same_series_running(tmp_path, monkeypatch, mode, extensions):
    """Use a virtual clock for the duration policy, without creating measured evidence."""
    from types import SimpleNamespace
    from experiments import qwen_measure

    raw = tmp_path / "test.jsonl"
    raw.write_bytes(b"old partial line\n")
    ticks = 0
    clock = SimpleNamespace(perf_counter=lambda: ticks/4, perf_counter_ns=lambda: ticks*250_000_000,
                            time=lambda: ticks/4+100)
    monkeypatch.setattr(qwen_measure, "time", clock)

    def call():
        nonlocal ticks
        ticks += 1
        # 12 warmups, then eight calls in a two-second formal interval.
        if ticks == {"enough": 20, "delayed": 24}.get(mode):
            with raw.open("a") as out:
                for j in range(10):
                    stamp = datetime.fromtimestamp(clock.time()-1.1 + j*.1, timezone.utc)
                    print(json.dumps(dict(timestamp=stamp.isoformat(), chip_power=3, cpu_power=1,
                                          gpu_power=1, ane_power=0)), file=out)
        return ticks

    row, trace = qwen_measure.sample_window(call, 2, None if mode == "off" else raw)
    assert row["warm"] == 12 and row["meter_extensions"] == extensions
    assert row["elapsed"] == 2 + extensions and row["end"]-row["start"] == row["elapsed"]
    assert trace == list(range(13, 21+extensions*4))
    result = integrate(dict(row, ms=250), read_log(raw))
    assert bool(result["mj"]) == (mode in ("enough", "delayed"))


def test_minimum_calls_is_independent_of_elapsed_time(monkeypatch):
    from types import SimpleNamespace
    from experiments import qwen_measure

    ticks = 0
    clock = SimpleNamespace(perf_counter=lambda: ticks, perf_counter_ns=lambda: ticks*1_000_000_000,
                            time=lambda: ticks+100)
    monkeypatch.setattr(qwen_measure, "time", clock)

    def call():
        nonlocal ticks
        ticks += 1
        return ticks

    with pytest.raises(ValueError):
        qwen_measure.sample_window(call, 2, minimum_calls=0)
    row, trace = qwen_measure.sample_window(call, 2, minimum_calls=20)
    assert row["warm"] == 12 and row["elapsed"] == 20
    assert trace == list(range(13, 33))


def fixture(root):
    checks = {"cpu/paged": {"qualified": True}}
    data = dict(complete=True, rounds=3, seconds=2, seeds=[1, 2], lengths=[8],
                candidates={"cpu/paged": ["cpu", "float32"]}, windows=[])
    cases = [dict(length=8, seed=s, max_relative_l2={"logits": 0.}) for s in data["seeds"]]
    publish(root / "cpu-float32.json", dict(cases=cases))
    start = 100
    for stage, seed in zip(("calibrate", "evaluate"), data["seeds"]):
        raw = root / (stage + ".jsonl")
        previous = len(data["windows"])
        with raw.open("w") as stream:
            for i in range(3):
                name = f"{stage}-{i}-cpu-float32-8.json.gz"
                timings = {}
                for phase in PHASES:
                    width = {"decode": 0, "prefill": 1, "request16": 16}[phase]
                    timings[phase] = [[(i + 1)*1000000, *range(1, width + 1)]]
                    data["windows"].append(dict(
                        candidate="cpu/paged", warm=12, warm_seconds=.45, max_error=0, phase=phase,
                        stage=stage, round=i, length=8, seed=seed, raw=name, cache=None, kv_bytes=1024,
                        start=start, end=start+2, elapsed=2, process_peak_rss_bytes=200, first_request_ms=2,
                        model_load_ms=1, **summary(timings[phase], phase)))
                    for j in range(20):
                        stamp = datetime.fromtimestamp(start + j/10, timezone.utc).isoformat()
                        record = dict(timestamp=stamp, chip_power=[10, 4, 1][i], cpu_power=1, gpu_power=0,
                                      ane_power=0)
                        print(json.dumps(record), file=stream)
                    start += 3
                with gzip.open(root / name, "wt") as compressed:
                    json.dump(timings, compressed)
        samples = read_log(raw)
        for row in data["windows"][previous:]:
            row.update(integrate(row, samples))
    return data, checks


def test_round_pairing_and_raw_audit(tmp_path):
    data, checks = fixture(tmp_path)
    evidence(tmp_path, data, checks, require_power=True)
    rows = aggregate(data)
    assert len(rows) == 6
    for row in rows:
        # 10, 8, 3 mJ, each paired with its own mean duration of 1, 2, 3 ms.
        assert row["mj"] == 8 and row["edp"] == 10 and row["edp_range"] == [9, 16]
        assert row["mj_token"] == (0.5 if row["phase"] == "request16" else 8)


@pytest.mark.parametrize("field,bad", [("warm", 11), ("ms", 13), ("samples", 0), ("mj", 0),
                                       ("seed", 3), ("max_error", .002), ("raw", "../other.gz")])
def test_damaged_window(tmp_path, field, bad):
    data, checks = fixture(tmp_path)
    data["windows"][0][field] = bad
    with pytest.raises(ValueError):
        evidence(tmp_path, data, checks, require_power=True)


def test_incomplete_power_must_be_explicit(tmp_path):
    data, checks = fixture(tmp_path)
    (tmp_path / "evaluate.jsonl").write_text("")
    for row in data["windows"]:
        if row["stage"] == "evaluate":
            row.update(integrate(row, []))
    with pytest.raises(ValueError, match="missing power"):
        evidence(tmp_path, data, checks, require_power=True)
    evidence(tmp_path, data, checks, require_power=False)
    assert all("mj" not in r and "edp" not in r for r in aggregate(data) if r["stage"] == "evaluate")
