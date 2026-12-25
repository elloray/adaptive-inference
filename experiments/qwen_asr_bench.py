"""Measure existing Qwen3-ASR programs. Only the encoder preference varies."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import re
import shutil
import statistics
import time

import numpy as np

from adaptive_inference.hardware import command, exclusive, publish, resources
from adaptive_apple.benchmarks.power import integrate, monitor, read_log
from adaptive_apple.qwen3_asr import Transcriber, audio_file, sha
from .qwen_measure import sample_window

ENCODERS = ("cpu", "gpu", "ane")


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower().replace("’", "'"))


def word_errors(reference, hypothesis):
    """Levenshtein edits on the lexical tokens of an English reference."""
    source, target = words(reference), words(hypothesis)
    if not source:
        raise ValueError("missing English reference")
    prev = list(range(len(target)+1))
    for i, x in enumerate(source, 1):
        row = [i]
        for j, y in enumerate(target, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+int(x != y)))
        prev = row
    return prev[-1], len(source)


def fingerprint(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def read_clips(root, manifest):
    clips = {}
    for name, info in json.loads(manifest.read_text()).items():
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_. -]*\.wav", name):
            raise ValueError("use local WAV basenames")
        path = root / name
        if path.is_symlink() or sha(path) != info["sha256"]:
            raise ValueError("audio fixture has changed")
        pcm = audio_file(path)
        if abs(len(pcm)/16000-info["seconds"]) > .001:
            raise ValueError("unexpected audio duration")
        clips[name] = (pcm, info.get("reference"))
    return clips


def check(engine, pcm, reference):
    results = {}
    base = None
    for device in ENCODERS:
        audio = engine.encode(pcm, device)
        if base is None:
            base = audio.astype(np.float32)
        diff = np.linalg.norm(audio.astype(np.float32)-base)/max(np.linalg.norm(base), 1e-12)
        text, ids = engine.decode(audio)
        row = dict(id_digest=fingerprint(ids), tokens=len(ids), audio_tokens=len(audio),
                   encoder_l2_vs_coreai_cpu=float(diff))
        if reference:
            row["word_errors"], row["words"] = word_errors(reference, text)
        results[device] = row
    return results


def statistics_for(timings, seconds):
    if not timings or any(type(t) != int or t <= 0 for t in timings):
        raise ValueError("invalid ASR durations")
    mean = statistics.fmean(timings) / 1e6
    return dict(count=len(timings), ms=mean, rtf=mean / (seconds*1000),
                p95=sorted(timings)[math.ceil(.95*len(timings))-1]/1e6)


def measure(engine, pcm, device, stage, expected, meter=None, *, minimum_transcriptions=1):
    def call():
        begin = time.perf_counter_ns()
        encoding = engine.encode(pcm, device)
        if stage == "transcribe":
            text, ids = engine.decode(encoding)
        elapsed = time.perf_counter_ns() - begin
        if (len(encoding) != expected["audio_tokens"] or
                (stage == "transcribe" and fingerprint(ids) != expected["id_digest"])):
            raise ValueError("ASR output changed in a measured window")
        return elapsed
    needed = minimum_transcriptions if stage == "transcribe" else 1
    row, trace = sample_window(call, 3.6, meter, minimum_calls=needed)
    return dict(row, **statistics_for(trace, len(pcm)/16000), durations_ns=trace)


def summarize(data, samples):
    grouped = {}
    minimum = data.get("minimum_transcriptions", 1)
    if type(minimum) is not int or minimum < 1:
        raise ValueError("invalid transcription count")
    for row in data["windows"]:
        case = data["cases"][row["clip"]]
        calculated = statistics_for(row["durations_ns"], case["seconds"])
        calculated.update(integrate(dict(row, ms=calculated["ms"]), samples))
        if (any(row[k] != v for k, v in calculated.items()) or row["elapsed"] < 3.6 or
                (row["stage"] == "transcribe" and row["count"] < minimum) or
                row["warm"] < 12 or row["warm_seconds"] < .45 or
                abs(row["end"]-row["start"]-row["elapsed"]) > .05 or
                (data["meter"] and not row["mj"])):
            raise ValueError("invalid ASR window or power record")
        grouped.setdefault((row["clip"], row["stage"], row["encoder"]), []).append(row)
    if len(grouped) != len(data["measured"])*2*len(ENCODERS):
        raise ValueError("missing ASR series")
    groups = []
    for (name, stage, device), rows in grouped.items():
        if sorted(r["round"] for r in rows) != [0, 1, 2]:
            raise ValueError("missing ASR round")
        r = dict(clip=name, stage=stage, encoder=device, decoder="ane" if stage=="transcribe" else None,
                 min_samples=min(r["samples"] for r in rows))
        for key in ("ms", "p95", "rtf", "mj", "chip_w", "cpu_w", "gpu_w", "ane_w"):
            values = [x[key] for x in rows]
            if None not in values:
                r[key] = statistics.median(values)
                r[key+"_range"] = [min(values), max(values)]
        groups.append(r)
    metrics = {}
    for device in ENCODERS:
        cases = [v["results"][device] for v in data["cases"].values()]
        errors = sum(r.get("word_errors", 0) for r in cases)
        count = sum(r.get("words", 0) for r in cases)
        mismatches = sum(v["results"][device]["id_digest"] != v["results"]["cpu"]["id_digest"]
                         for v in data["cases"].values())
        metrics[device] = dict(errors=errors, words=count, wer=errors/count if count else None,
                               id_differences_vs_cpu=mismatches,
                               max_encoder_l2=max(r["encoder_l2_vs_coreai_cpu"] for r in cases))
    return dict(metrics=metrics, groups=groups, clips=len(data["cases"]),
                references=sum("words" in c["results"]["cpu"] for c in data["cases"].values()),
                windows=len(data["windows"]), model=data["model"], decoder="ane",
                seconds=sum(c["seconds"] for c in data["cases"].values()))


def compare(model, digest, manifest, clips_dir, chosen, directory, *, minimum_transcriptions=1):
    if type(minimum_transcriptions) is not int or minimum_transcriptions < 1:
        raise ValueError("minimum transcriptions must be positive")
    directory.mkdir(exist_ok=False, parents=True)
    raw = directory / "macmon.jsonl"
    record = directory / "asr.json"
    with exclusive():
        provenance = dict(
            hardware=command("sysctl", "-n", "machdep.cpu.brand_string"),
            supply=command("pmset", "-g", "batt").splitlines()[0],
            macmon=command("macmon", "--version") if shutil.which("macmon") else None,
            python=platform.python_version(), sdk=command("xcrun", "--show-sdk-version"),
            packages={p: version(p) for p in ("coreai-core", "tokenizers", "numpy", "safetensors")},
            audio_manifest=sha(manifest))
        clips = read_clips(clips_dir, manifest)
        if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= clips.keys():
            raise ValueError("unknown or duplicate measured clips")
        start = time.perf_counter()
        with Transcriber(model, digest, encoders=ENCODERS) as engine:
            data = dict(started=datetime.now(timezone.utc).isoformat(), model=digest, metadata=engine.meta,
                        system=platform.mac_ver()[0], before=resources(), meter=bool(shutil.which("macmon")),
                        environment=provenance, idle_subtracted=False, measured=chosen,
                        minimum_transcriptions=minimum_transcriptions,
                        decoder="ane", cases={}, windows=[],
                        verify_load_seconds=time.perf_counter()-start)
            print("Loaded all encoders and a shared decoder", flush=True)
            for i, (name, (pcm, reference)) in enumerate(clips.items()):
                data["cases"][name] = dict(seconds=len(pcm)/16000, results=check(engine, pcm, reference))
                if i % 10 == 0:
                    print("Checked", i+1, "of", len(clips), flush=True)
                    publish(record, data)
            publish(record, data)
            with monitor(raw) as meter:
                for i in range(3):
                    order = ENCODERS[i:]+ENCODERS[:i]
                    for name in chosen:
                        for stage in ("encoder", "transcribe"):
                            for device in order:
                                print("Measure", i, name, stage, device, flush=True)
                                result = data["cases"][name]["results"][device]
                                row = measure(engine, clips[name][0], device, stage, result, meter,
                                              minimum_transcriptions=minimum_transcriptions)
                                data["windows"].append(dict(row, clip=name, round=i, stage=stage, encoder=device))
                    publish(record, data)
            data["after"] = resources()
            samples = read_log(raw)
            for row in data["windows"]:
                row.update(integrate(row, samples))
            publish(record, data)
            publish(directory/"summary.json", summarize(data, samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--measure", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minimum-transcriptions", type=int, default=1,
                        help="also require this many full requests in every transcription window")
    args = parser.parse_args()
    compare(args.model, args.digest, args.manifest, args.clips, args.measure, args.out,
            minimum_transcriptions=args.minimum_transcriptions)
