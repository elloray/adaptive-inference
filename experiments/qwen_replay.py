"""Reopen the measured plans and time their actual selections on new prompts."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median
import time

from adaptive_inference import Engine
from adaptive_inference.hardware import exclusive, publish
from adaptive_inference.planning import identity
from adaptive_apple.benchmarks.power import integrate, monitor, read_log
from .qwen_check import full_history, prompt, reference
from .qwen_measure import summary, window
from .qwen_report import audit, read


def verify(root, selected):
    """Recompute all replay windows without loading the model or touching plans."""
    data = read(root / "replay.json")
    if data["seed"] in selected["seeds"]:
        raise ValueError("the replay prompt must be independent")
    expected = {(name, goal) for name, goals in selected["choices"].items() for goal in goals}
    timing = set()
    for r in data["requests"]:
        choice = selected["choices"][r["name"]][r["goal"]]
        if (r["candidate"] != choice["candidate"] or r["calibrated"] != choice["calibrated"]
                or r["generated"] != r["expected"] or len(r["generated"]) != int(r["name"].split("/")[1])):
            raise ValueError("incorrect replay choice or output")
        expected.remove((r["name"], r["goal"]))
        timing.update((r["name"], r["candidate"], i) for i in range(selected["rounds"]))
    power = read_log(root / "replay.jsonl")
    with gzip.open(root / "timings.json.gz", "rt") as stream:
        traces = json.load(stream)
    for row, trace in zip(data["windows"], traces, strict=True):
        timing.remove((row["name"], row["candidate"], row["round"]))
        measured = summary(trace, row["phase"])
        measured.update(integrate(dict(row, ms=measured["ms"]), power))
        if (row["elapsed"] < selected["seconds"] or row["warm"] < 12 or row["warm_seconds"] < .45
                or any(row[k] != v for k, v in measured.items())
                or (selected["environment"]["macmon"] and not row["mj"])):
            raise ValueError("invalid replay timing or energy")
    if expected or timing:
        raise ValueError("missing replay cases")
    return data


def replay(model, source, out, seed):
    with exclusive():
        original = read(source / "results.json")
        selected = audit(source, bool(original["environment"]["macmon"]))
        if seed in selected["seeds"] or identity(model) != original["context"]:
            raise ValueError("choose a new input seed and an unchanged calibration environment")
        out.mkdir(exist_ok=False, parents=True)
        requests, jobs = [], {}
        oracle = reference(model)
        from tokenizers import Tokenizer
        encoder = Tokenizer.from_file(str(model / "tokenizer.json"))
        for name, goals in selected["choices"].items():
            length, count = map(int, name.split("/"))
            text = prompt(length, seed)
            ids = encoder.encode(text).ids
            for _ in range(count):
                ids.append(int(full_history(oracle, ids)[0].argmax()))
            expected = ids[length:]
            for goal, choice in goals.items():
                start = time.perf_counter_ns()
                engine = Engine.for_request(model, text, count, plans=source / "plans", goal=goal)
                resolve_ms = (time.perf_counter_ns() - start) / 1e6
                with engine:
                    rendered = engine.generate(text, count, stream=False)
                    if (engine.plan["candidate"] != choice["candidate"]
                            or engine.last["generated_ids"] != expected
                            or rendered != encoder.decode(expected, skip_special_tokens=True)):
                        raise ValueError("reloaded plan changed output or candidate")
                    requests.append(dict(name=name, expected=expected, generated=engine.last["generated_ids"],
                                         resolve_ms=resolve_ms, reason=engine.reason, **engine.plan))
                    jobs.setdefault((name, choice["candidate"]), (text, count, goal, expected))
        del oracle
        # A single timing series covers all goals that reload the same engine.
        rows, traces = [], []
        with monitor(out / "replay.jsonl") as meter:
            for i in range(selected["rounds"]):
                keys = list(jobs)
                offset = i % len(keys)
                for name, candidate in keys[offset:] + keys[:offset]:
                    text, count, goal, expected = jobs[name, candidate]
                    phase = "prefill" if count == 1 else "request16"
                    with Engine.for_request(model, text, count, plans=source/"plans", goal=goal) as engine:
                        if engine.plan["candidate"] != candidate:
                            raise ValueError("unexpected path while replaying")
                        engine.load()

                        def run():
                            start = time.perf_counter_ns()
                            engine.generate(text, count, stream=False)
                            elapsed = time.perf_counter_ns() - start
                            if engine.last["generated_ids"] != expected:
                                raise AssertionError("incorrect output during replay")
                            return [elapsed, *engine.last["token_ready_ns"]]

                        row, timings = window(run, phase, selected["seconds"], meter)
                        rows.append(dict(row, name=name, candidate=candidate, round=i))
                        traces.append(timings)
        power = read_log(out / "replay.jsonl")
        for row in rows:
            row.update(integrate(row, power))
        with gzip.open(out / "timings.json.gz", "wt") as stream:
            json.dump(traces, stream, allow_nan=False, separators=(",", ":"))
        if identity(model) != original["context"]:
            raise ValueError("calibration environment changed")
        publish(out / "replay.json", dict(seed=seed, requests=requests, windows=rows))
        verify(out, selected)
        print("Verified", len(requests), "choices and", len(rows), "windows.")
        for name, candidate in jobs:
            group = [r for r in rows if (r["name"], r["candidate"]) == (name, candidate)]
            energy = median(r["mj"] for r in group) if all(r["mj"] for r in group) else None
            print(name, candidate, median(r["ms"] for r in group), "ms", energy, "mJ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    replay(args.model, args.source, args.out, args.seed)
