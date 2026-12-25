"""Model-level numerical gate. No benchmark or system telemetry here."""
from pathlib import Path
import random

import numpy as np

from adaptive_inference import Engine

LIMIT = 0.005
DEVICES = ("cpu", "mps", "coreai", "coreai-gpu", "coreai-ane")
LENGTHS = (8, 32)
SEEDS = (71, 907)


def prompt(length, seed):
    rng = random.Random(seed)
    return " ".join(rng.choices(["a", "b", "c", "v4", "v7", "v9", "v19", "v27"], k=length))


def reference(path):
    from transformers import Qwen2ForCausalLM
    return Qwen2ForCausalLM.from_pretrained(
        Path(path), local_files_only=True, use_safetensors=True,
        attn_implementation="eager", dtype="float32").eval()


def full_history(model, prefix):
    """Call HF with *all* tokens and no cache input on every step."""
    import torch
    with torch.inference_mode():
        out = model(torch.tensor([prefix]), use_cache=True, logits_to_keep=1)
        kv = torch.stack([torch.stack((layer.keys, layer.values)) for layer in out.past_key_values.layers])
        return out.logits.numpy(), kv.numpy()


def as_numpy(value):
    return value if isinstance(value, np.ndarray) else value.detach().cpu().numpy()


def snapshot(session):
    if hasattr(session, "snapshot"):
        return session.snapshot()
    import torch
    return torch.stack([torch.cat(pages, dim=-2)[..., :session.kv.used, :]
                        for pages in session.kv.pages]).cpu().numpy()


def difference(value, truth):
    if value.shape != truth.shape or not np.isfinite(value).all() or not np.isfinite(truth).all():
        raise ValueError(f"invalid output or shape {value.shape}, expected {truth.shape}")
    delta = value.astype(np.float64) - truth
    return {"relative_l2": float(np.linalg.norm(delta) / max(np.linalg.norm(truth), 1e-12)),
            "max_abs": float(np.max(np.abs(delta)))}


def run_case(engine, oracle, length, seed, count):
    """Interleave a greedy session with a distinct teacher-forced sequence."""
    text = prompt(length, seed)
    inputs = [engine.encode(prompt(length, seed + offset)) for offset in (0, 1)]
    prefixes = [[], []]
    steps, expected = [], []
    rng = random.Random(seed + 101)
    with engine.session() as a, engine.session() as b:
        for session in (a, b):
            session.check_length(length + count - 1)
        for i in range(count):
            for index, session in enumerate((a, b)):
                tokens = inputs[index]
                if tokens.shape != (1, length if not i else 1):
                    raise AssertionError("prompt tokenization changed")
                prefix = prefixes[index]
                prefix.extend(as_numpy(tokens)[0].tolist())
                logits = as_numpy(session.forward(tokens))
                truth, kv = full_history(oracle, prefix)
                stored = snapshot(session)
                dtype = engine.coreai_dtype if engine.coreai else "float32"
                if stored.shape != kv.shape or logits.dtype != stored.dtype or str(logits.dtype) != dtype:
                    raise ValueError("unexpected KV layout or dtype")
                actual, target = int(logits.argmax()), int(truth.argmax())
                errors = {"logits": difference(logits, truth)}
                for layer in range(len(kv)):
                    for which, name in enumerate(("K", "V")):
                        errors[f"{layer}.{name}"] = difference(stored[layer, which], kv[layer, which])
                steps.append(dict(index=i, session=index, past=len(prefix), actual=actual, target=target,
                                  errors=errors, dtype=str(logits.dtype),
                                  cache=session.trace[-1].get("cache")))
                if not index:
                    expected.append(target)
                # Keep the reference prefix even when an experimental path diverges.
                token = target if not index else rng.randrange(1, oracle.config.vocab_size)
                inputs[index] = (np.array([[token]], np.int32) if engine.coreai
                                 else tokens.new_tensor([[token]]))
        if engine.coreai:
            b.reset()
            x = engine.encode(text)
            repeated = b.forward(x)
            first, kv = full_history(oracle, as_numpy(x)[0].tolist())
            if difference(repeated, first)["relative_l2"] >= LIMIT or difference(
                    b.snapshot(), kv)["relative_l2"] >= LIMIT:
                steps[0]["reset_failed"] = True
    if engine.kv_budget.available != engine.kv_budget.total:
        raise AssertionError("session leaked KV budget")
    # A shorter request may pick a smaller capacity and a different asset.
    engine.generate(text, 1, stream=False)
    first = engine.last["generated_ids"]
    rendered = engine.generate(text, count, stream=False)
    generated = engine.last["generated_ids"]
    maxima = {field: max(e["errors"][field]["relative_l2"] for e in steps)
              for field in steps[0]["errors"]}
    ok = (max(maxima.values()) < LIMIT and all(e["actual"] == e["target"] for e in steps)
          and not steps[0].get("reset_failed") and generated == expected and first == expected[:1]
          and rendered == engine.tokenizer.decode(expected, skip_special_tokens=True))
    return dict(length=length, seed=seed, count=count, steps=steps, max_relative_l2=maxima,
                qualified=ok, generated=generated, first=first, expected=expected, text=rendered)


def validate(path, device, dtype="float32", lengths=LENGTHS, seeds=SEEDS, count=16):
    oracle = reference(path)
    with Engine(path, devices=[device], coreai_dtype=dtype) as engine:
        cases = [run_case(engine, oracle, n, seed, count) for n in lengths for seed in seeds]
    return dict(device=device, dtype=dtype, cases=cases, qualified=all(c["qualified"] for c in cases))


if __name__ == "__main__":
    import argparse
    from adaptive_inference.hardware import publish
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("device", choices=DEVICES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dtype", default="float32")
    args = parser.parse_args()
    report = validate(args.model, args.device, args.dtype)
    publish(args.output, report)
    print(args.device, args.dtype, report["qualified"], max(max(c["max_relative_l2"].values())
                                                           for c in report["cases"]))
    raise SystemExit(0 if report["qualified"] else 1)
