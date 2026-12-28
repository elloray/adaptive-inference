"""Create fresh, local-only differential fixtures. No network or bundled model weights."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np

os.environ.setdefault("USE_OS_COREAI", "1")
os.environ["HF_HUB_OFFLINE"] = "1"


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def asset_hash(folder):
    if folder.is_symlink() or not folder.exists():
        raise ValueError(f"missing or linked asset {folder.name}")
    files = sorted(folder.rglob("*")) if folder.is_dir() else [folder]
    if any(f.is_symlink() or not (f.is_dir() or f.is_file()) for f in files):
        raise ValueError("unexpected program member")
    members = [
        {"path": "" if p == folder else "/" + str(p.relative_to(folder)), "sha256": sha(p)}
        for p in files
        if p.is_file()
    ]
    if not members:
        raise ValueError("empty program")
    raw = json.dumps(members, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def toy(directory):
    from coreai import authoring as ai

    def tensor(shape, name=None):
        return Annotated[ai.Value, ai.TensorType(shape, np.float32, name=name)]

    w = np.arange(35, dtype=np.float32).reshape(5, 7) / 35 - 0.5
    with ai.Module.create() as module:

        @ai.graph
        def classify(x: tensor((1, 8, 7))) -> tensor((1, 8, 5), "scores"):
            return ai.silu(ai.batch_matmul(x, np.ascontiguousarray(w.T[None])))

        @ai.graph
        def residual(x: tensor((1, 8, 7))) -> tensor((1, 8, 7), "twice"):
            return ai.add(x, x)

    ai.AIProgram(module).save_asset(directory / "classifier.aimodel")


def feedback(directory):
    """State is a running sum. The client sees twice that sum, never the updated buffer."""
    from coreai import authoring as ai
    from coreai.runtime import AIModelAssetMetadata

    def tensor(name=None):
        return Annotated[ai.Value, ai.TensorType((1, 4), np.float32, name=name)]

    with ai.Module.create() as module:

        @ai.graph
        def accumulate(x: tensor(), prior: tensor()) -> tuple[tensor("y"), tensor("updated")]:
            total = ai.add(x, prior)
            return ai.add(total, total), total

    contract = {
        "version": 1,
        "prefill": "accumulate",
        "decode": "accumulate",
        "limit": 16,
        "links": {"prior": "updated"},
        "zeroed": ["prior"],
    }
    meta = AIModelAssetMetadata()
    meta.set_custom("adaptive.sequence", json.dumps(contract))
    ai.AIProgram(module).save_asset(directory / "feedback.aimodel", metadata=meta)

    def call(seed):
        inputs = {}
        for i, key in enumerate(("prefill/x", "decode/0/x", "decode/1/x")):
            inputs[key] = {"shape": [1, 4], "dtype": "float32", "values": [seed + i] * 4}
        return {"entry": "adaptive.sequence/2", "inputs": inputs}

    dump(directory / "feedback-call.json", call(3))
    dump(directory / "feedback-samples.json", [{"examples": [call(1)], "qualification": [call(2)]}])


def growing_cache(directory):
    """Two dynamic links grow on different axes. No cache extents in the contract."""
    from coreai import authoring as ai
    from coreai.runtime import AIModelAssetMetadata

    def tensor(shape, name=None):
        return Annotated[ai.Value, ai.TensorType(shape, np.float32, name=name)]

    prompt = tensor((1, -1, 4))
    key = tensor((1, 4, -1))
    row = tensor((1, 1, 4))
    next_key = tensor((1, 4, -1), "columns")
    next_value = tensor((1, -1, 4), "rows")
    with ai.Module.create() as module:

        @ai.graph
        def start(x: prompt) -> tuple[tensor((1, -1, 4), "y"), next_key, next_value]:
            values = ai.add(x, x)
            return ai.add(values, x), ai.transpose(x, np.uint32([0, 2, 1])), values

        @ai.graph
        def step(x: row, a: key, b: prompt) -> tuple[tensor((1, 1, 4), "y"), next_key, next_value]:
            keys = ai.concat(2, [a, ai.transpose(x, np.uint32([0, 2, 1]))])
            values = ai.concat(1, [b, ai.add(x, x)])
            logits = ai.broadcasting_mul(ai.batch_matmul(x, keys), np.float32(0.5))
            return ai.batch_matmul(ai.softmax(logits, 2), values), keys, values

    meta = AIModelAssetMetadata()
    meta.set_custom("adaptive.sequence", json.dumps({
        "version": 1,
        "prefill": "start",
        "decode": "step",
        "limit": 16,
        "links": {"a": "columns", "b": "rows"},
    }))
    ai.AIProgram(module).save_asset(directory / "growing.aimodel", metadata=meta)


def family(directory):
    """Same logical function, dynamic reference and two static entries in one asset."""
    from coreai import authoring as ai

    def tensor(name=None):
        return Annotated[ai.Value, ai.TensorType((1, -1, 7), np.float32, name=name)]

    root = directory / "family"
    root.mkdir()
    with ai.Module.create() as module:

        @ai.graph
        def add(x: tensor()) -> tensor("twice"):
            return ai.add(x, x)

    ai.AIProgram(module).save_asset(root / "dynamic.aimodel")
    special = ai.AIProgram(module)
    special.set_static_shape_config("add", {f"n{i}": {"x": (1, i, 7)} for i in [8, 12]})
    special.save_asset(root / "stages.aimodel")
    with ai.Module.create() as module:

        @ai.graph
        def other(x: tensor()) -> tensor("twice"):
            return ai.add(ai.add(x, x), x)

    ai.AIProgram(module).save_asset(root / "wrong.aimodel")
    choices = [
        ("reference", "dynamic", "add", "system"),
        ("n8", "stages", "add_n8", "cpu"),
        ("n12", "stages", "add_n12", "cpu"),
        ("missing", "stages", "unknown", "cpu"),
        ("bad-math", "wrong", "other", "cpu"),
    ]
    dump(
        root / "adaptive-graph.json",
        {
            "version": 1,
            "function": "residual",
            "baseline": "reference",
            "variants": [
                {
                    "id": name,
                    "asset": f"{asset}.aimodel",
                    "entry": entry,
                    "unit": unit,
                    "digest": asset_hash(root / f"{asset}.aimodel"),
                }
                for name, asset, entry, unit in choices
            ],
        },
    )


def pipeline(directory):
    """Two projections with a shared, named tensor boundary and a fused reference."""
    from coreai import authoring as ai

    def tensor(width, name=None):
        return Annotated[ai.Value, ai.TensorType((1, 8, width), np.float32, name=name)]

    rng = np.random.default_rng(42)
    a = rng.standard_normal((1, 7, 9), dtype=np.float32) / np.float32(3)
    b = rng.standard_normal((1, 9, 5), dtype=np.float32) / np.float32(3)
    root = directory / "pipeline"
    root.mkdir()
    with ai.Module.create() as module:

        @ai.graph
        def encode(x: tensor(7)) -> tensor(9, "hidden"):
            return ai.silu(ai.batch_matmul(x, a))

        @ai.graph
        def readout(features: tensor(9)) -> tensor(5, "scores"):
            return ai.batch_matmul(features, b)

        @ai.graph
        def whole(x: tensor(7)) -> tensor(5, "scores"):
            return ai.batch_matmul(ai.silu(ai.batch_matmul(x, a)), b)

    ai.AIProgram(module).save_asset(root / "model.aimodel")
    asset = {"asset": "model.aimodel", "digest": asset_hash(root / "model.aimodel")}
    stages = [
        dict(**asset, entry="encode", units=["cpu", "gpu", "ane"]),
        dict(**asset, entry="readout", units=["cpu", "gpu"], bindings={"features": "hidden"}),
    ]
    broken = [
        dict(**asset, entry="encode", units=["cpu"]),
        dict(**asset, entry="readout", units=["cpu"], bindings={"features": "not-an-output"}),
    ]
    dump(
        root / "adaptive-graph.json",
        {
            "version": 1,
            "function": "classify",
            "baseline": "whole",
            "variants": [dict(id="whole", **asset, entry="whole", unit="cpu")],
            "pipelines": [{"id": "two", "stages": stages}, {"id": "broken", "stages": broken}],
        },
    )
    x = rng.standard_normal((1, 8, 7), dtype=np.float32)
    y = x @ a
    ((y / (np.float32(1) + np.exp(-y))) @ b).tofile(root / "reference.f32")
    x.tofile(root / "input.f32")


def requests(directory):
    def call(seed):
        x = np.random.default_rng(seed).standard_normal(56, dtype=np.float32)
        return {
            "entry": "residual",
            "inputs": {"x": {"dtype": "float32", "shape": [1, 8, 7], "values": x.tolist()}},
        }

    dump(directory / "call.json", call(102))
    dump(directory / "calls.json", [{"examples": [call(11), call(12)], "qualification": [call(18)]}])
    dump(
        directory / "prompts.json",
        [
            {
                "examples": [{"tokens": [1, 2, 3, 4, 5, 6, 7, 8], "maximum": 3}],
                "qualification": [{"tokens": [4, 5, 6, 2, 7, 8, 3, 9], "maximum": 3}],
            }
        ],
    )


def audio(directory):
    import wave

    from oracles.audio import audio_file, features

    metadata = []
    for i, size in enumerate((4300, 130221, 294613)):
        samples = np.random.default_rng(77 + i).integers(-32000, 32000, size, dtype="<i2")
        file = directory / f"pcm{i}.wav"
        with wave.open(str(file), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(samples.tobytes())
        blocks = list(features(audio_file(file)))
        metadata.append([valid for _, valid in blocks])
        np.stack([r["mel_chunks"] for r, _ in blocks]).tofile(directory / f"pcm{i}.f16")
    dump(directory / "mel.json", metadata)


def pages(directory):
    """Stateless GQA, two KV heads with two query heads each, eight rows per page."""
    from coreai import authoring as ai

    def tensor(shape, name=None):
        return Annotated[ai.Value, ai.TensorType(shape, np.float32, name=name)]

    page = tensor((8, 2, 8))
    query = tensor((2, 2, 4))
    context = tensor((2, 2, 4), "context")

    def attention(q, mask, *items):
        k, v = ai.split(ai.concat(0, list(items)), np.uint32([1, 1]), 1)
        shape = [8 * len(items), 2, 4]
        key = ai.transpose(ai.reshape(k, shape), np.uint32([1, 2, 0]))
        value = ai.transpose(ai.reshape(v, shape), np.uint32([1, 0, 2]))
        scores = ai.broadcasting_mul(ai.batch_matmul(q, key), np.float32(0.5))
        return ai.batch_matmul(ai.softmax(ai.broadcasting_add(scores, mask), 2), value)

    for count in (3, 4, 5):
        padding = tensor((1, 1, count * 8))
        with ai.Module.create() as module:
            if count == 3:

                @ai.graph
                def main(q: query, mask: padding, p0: page, p1: page, p2: page) -> context:
                    return attention(q, mask, p0, p1, p2)
            elif count == 4:

                @ai.graph
                def main(q: query, mask: padding, p0: page, p1: page, p2: page, p3: page) -> context:
                    return attention(q, mask, p0, p1, p2, p3)
            else:

                @ai.graph
                def main(
                    q: query, mask: padding, p0: page, p1: page, p2: page, p3: page, p4: page
                ) -> context:
                    return attention(q, mask, p0, p1, p2, p3, p4)

        ai.AIProgram(module).save_asset(directory / f"pages-{count}.aimodel")


def text(root, directory):
    from coreai import authoring as ai
    from oracles import qwen2

    config = json.loads((root / "config.json").read_text())
    spec = qwen2.Dimensions.parse(config)
    params, _ = qwen2._read_weights(root, config, spec, np.dtype("float32"), 1 << 27)
    files = ["config.json", "tokenizer.json", "model.safetensors"]
    recipe = "".join(f"{n}\t{sha(root / n)}\n" for n in files)
    weights = hashlib.sha256(recipe.encode()).hexdigest()
    for n in (8, 32):
        sub = directory / f"dense-{n}"
        sub.mkdir()
        flags = {"prompt": n, "capacity": n + 16, "dtype": "float32", "model": asdict(spec)}
        module = qwen2.author(None, params, flags)
        asset = sub / "model.aimodel"
        ai.AIProgram(module).save_asset(asset)
        dump(
            sub / "program.json",
            {
                "version": 1,
                "prompt": n,
                "capacity": n + 16,
                "precision": "float32",
                "weights": weights,
                "sha256": asset_hash(asset),
            },
        )


def oracle(root, directory):
    import torch
    from transformers import Qwen2ForCausalLM

    torch.set_num_threads(1)
    model = Qwen2ForCausalLM.from_pretrained(
        root, local_files_only=True, use_safetensors=True, attn_implementation="eager", dtype="float32"
    ).eval()
    records = []
    with torch.inference_mode():
        for n in (8, 32):
            for seed in (71, 907):
                fixed = np.random.default_rng(seed).integers(1, 32, n + 16).tolist()
                steps = []
                prefix = fixed[:n]
                for i in range(17):
                    # Always compute the whole causal history, with no supplied state.
                    result = model(torch.tensor([prefix]), use_cache=True, logits_to_keep=1)
                    scores = result.logits.reshape(-1)
                    kv = torch.stack(
                        [torch.stack((layer.keys, layer.values)) for layer in result.past_key_values.layers]
                    )
                    steps.append({"logits": scores.tolist(), "kv": kv.flatten().tolist()})
                    if i < 16:
                        prefix = prefix + [int(scores.argmax()) if seed == 71 else fixed[n + i]]
                records.append({"prompt": n, "seed": seed, "tokens": prefix, "steps": steps})
    dump(directory / "oracle.json", records)


def fixture(root):
    """Portable substitute for the private toy checkpoint. Never downloads a tokenizer or weights."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(928)
    config = Qwen2Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32,
        max_position_embeddings=2048,
        eos_token_id=None,
        tie_word_embeddings=False,
        use_sliding_window=False,
    )
    Qwen2ForCausalLM(config).eval().save_pretrained(root, safe_serialization=True)
    words = ["[UNK]", "a", "b", "c"] + ["v" + str(i) for i in range(4, 32)]
    tokenizer = Tokenizer(models.WordLevel({s: i for i, s in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.add_special_tokens(["[UNK]"])
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--growing-cache-only", action="store_true", help="Author just the small dynamic attention asset")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.growing_cache_only:
        growing_cache(args.out)
        raise SystemExit(0)
    if args.model is None:
        args.model = args.out / "tiny"
        fixture(args.model)
    toy(args.out)
    feedback(args.out)
    family(args.out)
    pipeline(args.out)
    requests(args.out)
    audio(args.out)
    pages(args.out)
    text(args.model, args.out)
    oracle(args.model, args.out)
    print("Authored classifier, recurrent feedback, three attention graphs, two static language graphs and four oracles")
