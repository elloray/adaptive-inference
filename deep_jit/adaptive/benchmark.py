"""Paired, greedy local-model comparisons with a shared set of immutable weights."""
import math
import platform
import resource
import statistics
import sys
from time import perf_counter_ns as now

from .engine import Engine
from .hardware import exclusive, resources


def summarize(rows, prompt_tokens):
    if not rows or prompt_tokens < 1:
        raise ValueError("empty measurements")
    gaps = sorted(t for row in rows for t in row["step_ns"][1:])
    ttft = [row["step_ns"][0] for row in rows]
    return dict(median_ttft_ns=statistics.median(ttft),
                median_request_ns=statistics.median(row["elapsed_ns"] for row in rows),
                prefill_tokens_per_s=prompt_tokens*1e9/statistics.median(ttft),
                decode_tokens_per_s=len(gaps)*1e9/sum(gaps) if gaps else None,
                inter_token_ns={f"p{q}": gaps[math.ceil(q*len(gaps)/100)-1] if gaps else None
                                for q in (50, 95, 99)})


def request(engine, ids, count, baseline, stop):
    """First completion includes state setup. Synchronize before recording every token."""
    import torch

    with torch.inference_mode():
        previous = start = now()
        session = None if baseline else engine.session()
        cache = None
        tokens, step_ns = [], []
        for _ in range(count):
            if baseline:
                output = engine.model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                logits, cache = output.logits, output.past_key_values
            else:
                logits = session.forward(ids)
            ids = logits[:, -1].argmax(dim=-1, keepdim=True)
            token = ids.item()
            tokens.append(token)
            if engine.device == "mps":
                torch.mps.synchronize()
            stamp = now()
            step_ns.append(stamp-previous)
            previous = stamp
            if token in stop:
                break
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(tokens=tokens, step_ns=step_ns, elapsed_ns=previous-start,
                    process_peak_rss_bytes=peak if sys.platform == "darwin" else peak*1024,
                    trace=session.trace if session else None,
                    kv_allocation_bytes=session.allocated_bytes if session else None)


def benchmark(model, prompt, device, count, rounds, jit=False, budget="auto"):
    if not 3 <= rounds <= 100 or count <= 0:
        raise ValueError("expected 3 to 100 rounds and a positive generation length")
    with exclusive(), Engine(model, devices=[device], jit=jit, memory_budget=budget) as engine:
        engine.load()
        import torch
        import transformers

        start = now()
        ids = engine.tokenizer(prompt, return_tensors="pt")["input_ids"].to(engine.device)
        if engine.device == "mps":
            torch.mps.synchronize()
        tokenize_ns = now()-start
        length = ids.shape[1]
        if not length:
            raise ValueError("empty prompt")
        engine.session().check_length(length+count-1)
        eos = engine.model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos])
        report = dict(torch=torch.__version__, transformers=transformers.__version__,
                      system=platform.platform(), device=device, jit=jit, live=resources(),
                      dtype=str(engine.model.dtype), model_type=engine.model.config.model_type,
                      prompt_tokens=length, max_new_tokens=count, load_ns=engine.load_ns,
                      tokenize_ns=tokenize_ns, rounds=rounds, warmup={}, measurements=[],
                      qualified=False)
        methods = ["transformers", "adaptive"]
        for index in range(-1, rounds):
            pair = {}
            for method in (methods if index % 2 == 0 else methods[::-1]):
                pair[method] = request(engine, ids, count, method == "transformers", stop)
            if index < 0:
                report["warmup"] = pair
            else:
                report["measurements"].append(pair)
            if pair["transformers"]["tokens"] != pair["adaptive"]["tokens"]:
                report["error"] = f"greedy tokens differ in round {index}"
                return report
        report.update(qualified=True, compile_events=engine.report()["compile_events"],
                      summary={m: summarize([p[m] for p in report["measurements"]], length) for m in methods})
        return report
