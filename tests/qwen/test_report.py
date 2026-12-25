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
