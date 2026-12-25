"""Recheck transcription statistics, rotation, timings and power before plotting."""
import argparse
import json
import math
from pathlib import Path
import re

from adaptive_apple.benchmarks.power import read_log
from .offline import write_report
from .qwen_asr_bench import ENCODERS, summarize


def details(data):
    if (data["decoder"] != "ane" or data["idle_subtracted"]
            or not re.fullmatch("[0-9a-f]{64}", data["model"])
            or data["metadata"]["source"]["hf_model_id"] != "Qwen/Qwen3-ASR-1.7B"):
        raise ValueError("unrecognized ASR experiment")
    if (not data["measured"] or len(set(data["measured"])) != len(data["measured"])
            or not set(data["measured"]) <= data["cases"].keys()):
        raise ValueError("invalid measured clip set")
    # Keep only counts, never reference or hypothesis text, in the standalone page.
    cases = {}
    for name, case in data["cases"].items():
        records = case["results"]
        if (set(records) != set(ENCODERS) or not 0 < case["seconds"] <= 30
                or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_. -]*\.wav", name)):
            raise ValueError("unexpected ASR clip or encoder set")
        base = records["cpu"]
        if (base["encoder_l2_vs_coreai_cpu"] != 0
                or type(base["audio_tokens"]) != int or not 0 < base["audio_tokens"] <= 416):
            raise ValueError("invalid ASR baseline")
        for r in records.values():
            if (not re.fullmatch("[0-9a-f]{64}", r["id_digest"])
                    or type(r["tokens"]) != int or not 0 < r["tokens"] <= 256
                    or not 0 <= r["encoder_l2_vs_coreai_cpu"] < math.inf
                    or r["audio_tokens"] != base["audio_tokens"]
                    or r.get("words") != base.get("words")
                    or ("word_errors" in r) != ("words" in r)
                    or ("words" in r and (type(r["words"]) != int or r["words"] <= 0
                                         or type(r["word_errors"]) != int or r["word_errors"] < 0))):
                raise ValueError("invalid ASR count, fingerprint or comparison")
        cases[name] = dict(seconds=case["seconds"], words=base.get("words"),
                           tokens=[records[k]["tokens"] for k in ENCODERS],
                           edits=[records[k].get("word_errors") for k in ENCODERS],
                           changed=[records[k]["id_digest"] != base["id_digest"] for k in ENCODERS])
    return cases


def audit(root):
    data = json.loads((root / "asr.json").read_text())
    clips = details(data)
    expected = [(i, name, stage, device) for i in range(3) for name in data["measured"]
                for stage in ("encoder", "transcribe") for device in ENCODERS[i:] + ENCODERS[:i]]
    previous = -math.inf
    for row, key in zip(data["windows"], expected, strict=True):
        if ((row["round"], row["clip"], row["stage"], row["encoder"]) != key
                or not previous <= row["start"] < row["end"] < math.inf
                or not sum(row["durations_ns"]) / 1e9 <= row["elapsed"] < math.inf):
            raise ValueError("invalid ASR rotation or timeline")
        previous = row["end"]
    result = summarize(data, read_log(root / "macmon.jsonl"))
    if result != json.loads((root / "summary.json").read_text()):
        raise ValueError("ASR summary differs from raw evidence")
    by_round = {(r["clip"], r["stage"], r["encoder"], r["round"]): r for r in data["windows"]}
    for group in result["groups"]:
        name, phase = group["clip"], group["stage"]
        rows = [by_round[name, phase, group["encoder"], i] for i in range(3)]
        group["round_counts"] = [r["count"] for r in rows]
        if group["encoder"] != "cpu":
            for metric in ("ms", "mj"):
                if metric in group:
                    group[metric+"_change_pct"] = [
                        100 * (r[metric] / by_round[name, phase, "cpu", i][metric] - 1)
                        for i, r in enumerate(rows)]
    return dict(result, details=clips, measured=data["measured"], system=data["system"],
                environment=data.get("environment", {}), minimum=data.get("minimum_transcriptions", 1),
                compression=data["metadata"]["compression"], meter=data["meter"],
                load=data["before"]["load_average"], initialized=data["verify_load_seconds"])


def render(root):
    payload = audit(root)
    write_report(root, "qwen_asr_report.html", payload, payload["groups"])
    print(f"Audited {payload['clips']} clips and {payload['windows']} windows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
