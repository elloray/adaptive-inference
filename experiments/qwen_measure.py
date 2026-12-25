"""One isolated device/process and one round. The parent owns the machine lock."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import resource
import statistics
import time

from adaptive_inference import Engine
from adaptive_apple.benchmarks.power import MIN_SAMPLES, read_log, usable
from .qwen_check import prompt

PHASES = ("prefill", "decode", "request16")


def summary(samples, phase):
    elapsed = [s[0] / 1e6 for s in samples]
    count = len(elapsed)
    ready = [s[1] / 1e6 for s in samples if len(s) > 1]
    gaps = [(r-l) / 1e6 for s in samples for l, r in zip(s[1:], s[2:])]
    ms = statistics.fmean(elapsed)
    return dict(count=count, ms=ms, p95=sorted(elapsed)[math.ceil(.95 * count)-1],
                ttft_ms=statistics.fmean(ready) if ready else None,
                itl_ms=statistics.fmean(gaps) if gaps else None,
                tokens_s=(16 if phase == "request16" else 1) * 1000 / ms)


def sample_window(call, seconds, meter=None, *, minimum_calls=1):
    """Run a warmed, serial interval and keep every completed observation."""
    if type(minimum_calls) is not int or minimum_calls < 1:
        raise ValueError("a window requires at least one completed call")
    start = time.perf_counter()
    warm = 0
    while time.perf_counter() - start < .45 or warm < 12:
        call()
        warm += 1
    warmed = time.perf_counter() - start
    load = os.getloadavg()
    samples = []
    offset = meter.stat().st_size if meter is not None else 0
    extended = 0
    wall = time.time()
    start = time.perf_counter_ns()
    target = seconds
    deadline = None
    while True:
        while (time.perf_counter_ns() - start) < target * 1e9 or len(samples) < minimum_calls:
            samples.append(call())
        elapsed = (time.perf_counter_ns() - start)/1e9
        end = time.time()
        if deadline is None:
            deadline = elapsed + 12
        # macmon can stall for several seconds. Keep the same work running
        # until enough samples exist. Never retry based on speed or watts.
        # The final audit reads the full log and rejects unresolved gaps.
        if (meter is None or elapsed >= deadline or
                len(usable(read_log(meter, offset=offset), wall, end)) >= MIN_SAMPLES):
            break
        extended += 1
        target = min(elapsed + 1, deadline)
    return dict(start=wall, end=end, elapsed=elapsed,
                meter_extensions=extended,
                warm=warm, warm_seconds=warmed, load_avg=load), samples


def window(call, phase, seconds, meter=None):
    row, samples = sample_window(call, seconds, meter)
    return dict(row, phase=phase, **summary(samples, phase)), samples


def measure(engine, case, seconds, order, meter=None):
    text = prompt(case["length"], case["seed"])
    expected = case["expected"]

    def generate(count):
        start = time.perf_counter_ns()
        rendered = engine.generate(text, count, stream=False)
        elapsed = time.perf_counter_ns()-start
        result = engine.last
        if result["generated_ids"] != expected[:count] or (count == 16 and rendered != case["text"]):
            raise AssertionError("incorrect generated tokens or decoded text in timing worker")
        return [elapsed, *result["token_ready_ns"]]

    first_ns = generate(16)[0]
    first_cache = engine.last["steps"][0].get("cache")
    # Each iteration observes the identical, untouched prompt prefix. Overwrite
    # only the next torch slot or reuse the immutable prefill tensor in Core AI.
    rows, timings = [], {}
    for phase in PHASES[order:] + PHASES[:order]:
        if phase == "decode":
            with engine.session() as session:
                ids = engine.encode(text)
                session.check_length(case["length"] + 15)
                session.forward(ids)
                n = case["length"]
                if engine.coreai:
                    token = ids.copy()[:, :1]
                    token[0, 0] = expected[0]
                    before = session.kv
                else:
                    token = ids.new_tensor([[expected[0]]])

                def decode():
                    if engine.coreai:
                        session.used, session.kv = n, before
                    else:
                        session.kv.used = n
                    session.trace.clear()
                    start = time.perf_counter_ns()
                    value = session.forward(token).argmax().item()
                    end = time.perf_counter_ns()
                    if value != expected[1]:
                        raise AssertionError("wrong token at fixed decode position")
                    return [end-start]

                row, timings[phase] = window(decode, phase, seconds, meter)
                allocated = session.allocated_bytes
                cache = session.trace[-1].get("cache")
        else:
            count = 1 if phase == "prefill" else 16
            row, timings[phase] = window(lambda: generate(count), phase, seconds, meter)
            allocated = engine.last["kv_allocated_bytes"]
            cache = engine.last["steps"][0].get("cache")
        rows.append(dict(row, kv_bytes=allocated, cache=cache, first_request_cache=first_cache,
                         first_request_ms=first_ns/1e6,
                         process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return rows, timings


def worker(model, checks, out, seed, index, seconds, meter=None):
    validation = json.loads(checks.read_text())
    if not validation["qualified"] or seconds < 2:
        raise ValueError("unqualified engine or short measurement")
    with Engine(model, devices=[validation["device"]], coreai_dtype=validation["dtype"]) as engine:
        engine.load()
        results = []
        for case in validation["cases"]:
            if case["seed"] != seed:
                continue
            rows, timings = measure(engine, case, seconds, index % len(PHASES), meter)
            name = out.stem + f"-{case['length']}.json.gz"
            with gzip.open(out.with_name(name), "wt") as stream:
                json.dump(timings, stream, allow_nan=False, separators=(",", ":"))
            for r in rows:
                results.append(dict(r, seed=seed, length=case["length"], round=index, raw=name,
                                    max_error=max(case["max_relative_l2"].values()),
                                    model_load_ms=engine.load_ns/1e6))
        if not results:
            raise ValueError("missing seed validation")
        out.write_text(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("checks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("index", type=int)
    parser.add_argument("seconds", type=float)
    parser.add_argument("--meter", type=Path)
    args = parser.parse_args()
    worker(args.model, args.checks, args.output, args.seed, args.index, args.seconds, args.meter)
