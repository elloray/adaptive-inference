"""Tiny, offline correctness fixture. No benchmark or model-quality claims."""
import argparse
from pathlib import Path
import tempfile

import torch
import transformers

from adaptive_inference.engine import Engine
from adaptive_inference.hardware import publish


def checkpoint(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    vocab = {"[UNK]": 0, "a": 1, "b": 2, "c": 3, **{f"v{i}": i for i in range(4, 32)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(path)
    config = Qwen2Config(hidden_size=16, num_hidden_layers=2, intermediate_size=32,
                         num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=2048, vocab_size=32,
                         eos_token_id=None, bos_token_id=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        Qwen2ForCausalLM(config).save_pretrained(path)


def metrics(actual, reference):
    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)
    delta = (actual - reference).abs()
    return dict(max_abs=delta.max().item(),
                max_relative=(delta / reference.abs().clamp_min(1e-6)).max().item(),
                relative_l2=(delta.norm() / reference.norm().clamp_min(1e-6)).item(),
                cosine=torch.nn.functional.cosine_similarity(
                    actual.flatten().double(), reference.flatten().double(), dim=0).item())


@torch.inference_mode()
def validate(engine, page):
    s = engine.session()
    checks = []
    captures = []
    handles = []

    def capture(module, args, output):
        captures.append(output[:, -1:].clone())

    for layer in engine.model.model.layers:
        handles.append(layer.self_attn.o_proj.register_forward_hook(capture))
    handles.append(engine.model.model.norm.register_forward_hook(capture))
    try:
        g = s.kv.geometry
        boundaries = [page*n for n in (1, 2, 4, 8)]
        for size in boundaries + [2*boundaries[-1]]:
            job = engine.pool.request(g, size//page)
            if job is None or job.result(timeout=30) is None:
                raise RuntimeError(engine.pool.events)
        positions = sorted({length + i for length in boundaries for i in (-1, 0, 1)})
        ids = torch.arange(max(positions)).reshape(1, -1) % engine.model.config.vocab_size
        for n in positions:
            # Exercise dialogue jumps, then the last slot and first token past it.
            captures.clear()
            logits = s.forward(ids[:, s.kv.used:n])
            projected = captures.copy()
            captures.clear()
            ref = engine.model(ids[:, :n], use_cache=True)
            expected = ref.logits[:, -1:]
            top = logits.topk(5).indices.tolist()
            if top != expected.topk(5).indices.tolist():
                raise ValueError(f"top-5 divergence at {n}")
            state, truth = [], []
            for layer, pages in zip(ref.past_key_values.layers, s.kv.pages, strict=True):
                state.append(torch.cat(pages, dim=-2)[..., :n, :])
                truth.append(torch.stack([layer.keys, layer.values]))
            trace = s.trace[-1]
            if trace["incoming"] == 1 and trace["graph_capacity"] != next(
                    size for size in boundaries + [2*boundaries[-1]] if size >= n):
                raise ValueError(f"unexpected plan at {n}")
            checks.append(dict(used=n, incoming=trace["incoming"], kv_capacity=s.kv.capacity,
                               graph=trace["graph_capacity"], top5=top[0][0],
                               logits=metrics(logits, expected), kv=metrics(torch.stack(state), torch.stack(truth)),
                               attention=metrics(torch.stack(projected[:-1]), torch.stack(captures[:-1])),
                               hidden=metrics(projected[-1], captures[-1])))
    finally:
        for handle in handles:
            handle.remove()
    return dict(fixture="synthetic dense Qwen2, seed 11, 2 layers, 4 query heads, 2 KV heads",
                torch=torch.__version__, transformers=transformers.__version__, page_tokens=page,
                boundaries=boundaries, checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--output", type=Path, help="run the paged CPU boundary checks")
    modes.add_argument("--create-fixture", type=Path, help="write the offline seed-11 checkpoint to a new directory")
    args = parser.parse_args()
    if args.create_fixture:
        args.create_fixture.mkdir(parents=True, exist_ok=False)
        checkpoint(args.create_fixture)
        print("Created the two-layer Qwen2 fixture in", args.create_fixture)
        raise SystemExit(0)
    with tempfile.TemporaryDirectory() as work:
        checkpoint(Path(work))
        with Engine(work, jit=True, memory_budget=2**20, page_tokens=128, max_graphs=6) as engine:
            result = validate(engine, 128)
            publish(args.output, result)
            print("Passed lengths", [row["used"] for row in result["checks"]])
