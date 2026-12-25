"""Dense Qwen2, one native Core AI program with prefill and decode functions.

The only recurrent value is explicit KV. Keep it as a native tensor even for
multi-step generation. Host code supplies positions and owns the sequence length.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Annotated

import numpy as np

from .coreai import Graph, Runtime


@dataclass(frozen=True)
class Dimensions:
    width: int
    layers: int
    heads: int
    kv_heads: int
    intermediate: int
    vocab: int
    limit: int
    epsilon: float
    theta: float

    @property
    def dim(self):
        return self.width // self.heads

    def kv_shape(self, capacity):
        return self.layers * 2 * self.kv_heads, capacity, self.dim

    @classmethod
    def parse(cls, config):
        c = config
        rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
        if (c.get("model_type") != "qwen2" or c.get("architectures") != ["Qwen2ForCausalLM"]
                or c.get("hidden_act") != "silu" or c.get("quantization_config") or c.get("quantization")
                or c.get("use_sliding_window") or any(t != "full_attention" for t in (c.get("layer_types") or []))
                or rope.get("rope_type", rope.get("type", "default")) != "default"):
            raise ValueError("Core AI requires dense Qwen2, SiLU, full attention and default RoPE")
        g = cls(c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
                c["num_key_value_heads"], c["intermediate_size"], c["vocab_size"],
                c["max_position_embeddings"], c["rms_norm_eps"],
                rope.get("rope_theta", c.get("rope_theta", 10000.0)))
        if (not all(type(n) is int and n > 0 for n in (g.width, g.layers, g.heads, g.kv_heads,
                                                       g.intermediate, g.vocab, g.limit))
                or g.heads % g.kv_heads or g.width % g.heads or g.dim % 2
                or c.get("head_dim", g.dim) != g.dim or not 0 < g.epsilon < 1
                or not 0 < g.theta < np.inf):
            raise ValueError("unsupported Qwen2 dimensions or normalization")
        return g

    def expected(self):
        w, f = self.width, self.intermediate
        shapes = {"lm_head.weight": (self.vocab, w), "model.embed_tokens.weight": (self.vocab, w),
                  "model.norm.weight": (w,)}
        for i in range(self.layers):
            p = f"model.layers.{i}."
            shapes[p + "input_layernorm.weight"] = shapes[p + "post_attention_layernorm.weight"] = (w,)
            for k in "qkv":
                n = w if k == "q" else self.kv_heads * self.dim
                shapes[p + f"self_attn.{k}_proj.weight"] = (n, w)
                shapes[p + f"self_attn.{k}_proj.bias"] = (n,)
            shapes[p + "self_attn.o_proj.weight"] = (w, w)
            shapes[p + "mlp.gate_proj.weight"] = shapes[p + "mlp.up_proj.weight"] = (f, w)
            shapes[p + "mlp.down_proj.weight"] = (w, f)
        return shapes


def rotary(g, capacity, dtype):
    inv = 1 / (np.float32(g.theta) ** (np.arange(0, g.dim, 2, dtype=np.float32) / g.dim))
    angle = np.arange(capacity, dtype=np.float32)[:, None] * inv
    angle = np.concatenate((angle, angle), axis=-1)[None]
    return np.cos(angle).astype(dtype), np.sin(angle).astype(dtype)


def author(spec, weights, flags):
    from coreai import authoring as ai

    g = Dimensions(**flags["model"])
    n, capacity = flags["prompt"], flags["capacity"]
    dtype = np.dtype(flags["dtype"]).type
    h, k, d = g.heads, g.kv_heads, g.dim
    scaled = flags.get("scaled_residual", False)
    if scaled and dtype is not np.float16:
        raise ValueError("the scaled residual experiment requires FP16")
    # Keep small residuals and the RMS epsilon away from the subnormal
    # range. RMSNorm(s*x, s*s*eps) == RMSNorm(x, eps) for positive s.
    # Scale only the embedding and the projections added to the residual.
    scale = 32 if scaled else 1
    cos, sin = rotary(g, n, dtype)
    causal = np.triu(np.full((1, n, n), -1e4, dtype), 1)
    kv_dims = g.kv_shape(capacity)

    def tensor(shape, name=None, scalar=dtype):
        return Annotated[ai.Value, ai.TensorType(shape, scalar, name=name)]

    def norm(x, weight):
        var = ai.reduce_mean(ai.mul(x, x), [2])
        r = ai.rsqrt(ai.broadcasting_add(var, dtype(g.epsilon*scale**2)))
        return ai.broadcasting_mul(ai.broadcasting_mul(x, r), weights[weight][None, None])

    def residual(value):
        if not scaled:
            return value
        if np.max(np.abs(value)) > np.finfo(dtype).max / scale:
            raise ValueError("residual scaling would overflow a weight")
        return value * dtype(scale)

    def linear(x, key, bias=False):
        weight = weights[key + ".weight"]
        if key.endswith(("o_proj", "down_proj")):
            weight = residual(weight)
        y = ai.batch_matmul(x, np.ascontiguousarray(weight.T[None]))
        return ai.broadcasting_add(y, weights[key + ".bias"][None, None]) if bias else y

    def rotate(x, c, s):
        a, b = ai.split(x, np.uint32([d//2, d//2]), 2)
        rotated = ai.concat(2, [ai.broadcasting_mul(b, dtype(-1)), a])
        return ai.add(ai.broadcasting_mul(x, c), ai.broadcasting_mul(rotated, s))

    def repeat(x):
        if h == k:
            return x
        parts = ai.split(x, np.ones(k, np.uint32), 0) if k > 1 else [x]
        return ai.concat(0, [t for t in parts for _ in range(h // k)])

    def step(ids, length, c, s, mask, past=None, slot=None):
        embedding = residual(weights["model.embed_tokens.weight"])
        x = ai.reshape(ai.gather_nd(embedding, ids), [1, length, g.width])
        history = [] if past is None else ai.split(past, np.full(g.layers*2, k, np.uint32), 0)
        updates = []
        for i in range(g.layers):
            prefix = f"model.layers.{i}."
            a = norm(x, prefix + "input_layernorm.weight")

            def project(letter, heads):
                y = linear(a, prefix + "self_attn." + letter + "_proj", True)
                return ai.transpose(ai.reshape(y, [length, heads, d]), np.uint32([1, 0, 2]))

            q = rotate(project("q", h), c, s)
            kv = [rotate(project("k", k), c, s), project("v", k)]
            if past is None:
                for t in kv:
                    updates.append(ai.concat(1, [t, np.zeros((k, capacity-length, d), dtype)])
                                   if length < capacity else t)
            else:
                # The only visible write replaces an empty slot. Function outputs
                # become inputs to the next call without a NumPy round trip.
                keep = ai.broadcasting_sub(dtype(1), slot)
                kv = [ai.add(ai.broadcasting_mul(old, keep), ai.broadcasting_mul(t, slot))
                      for old, t in zip(history[2*i:2*i+2], kv)]
                updates.extend(kv)
            key, val = map(repeat, kv)
            dot = ai.batch_matmul(q, ai.transpose(key, np.uint32([0, 2, 1])))
            prob = ai.softmax(ai.broadcasting_add(ai.broadcasting_mul(dot, dtype(d**-0.5)), mask), 2)
            context = ai.transpose(ai.batch_matmul(prob, val), np.uint32([1, 0, 2]))
            x = ai.add(x, linear(ai.reshape(context, [1, length, g.width]), prefix + "self_attn.o_proj"))
            a = norm(x, prefix + "post_attention_layernorm.weight")
            u = linear(a, prefix + "mlp.gate_proj")
            if scaled:
                # Equivalent SiLU form for the half-precision ANE candidate.
                tanh = ai.tanh(ai.broadcasting_mul(u, dtype(0.5)))
                gate = ai.broadcasting_mul(ai.mul(u, ai.broadcasting_add(tanh, dtype(1))), dtype(0.5))
            else:
                gate = ai.silu(u)
            x = ai.add(x, linear(ai.mul(gate, linear(a, prefix + "mlp.up_proj")), prefix + "mlp.down_proj"))
        last = ai.slice_(x, [0, length-1, 0], [1, length, g.width], [1, 1, 1]) if length > 1 else x
        return linear(norm(last, "model.norm.weight"), "lm_head"), ai.concat(0, updates)

    result = tuple[tensor((1, 1, g.vocab), "logits"), tensor(kv_dims, "next_kv")]
    with ai.Module.create() as module:
        @ai.graph
        def prefill(ids: tensor((n, 1), scalar=np.int32)) -> result:
            return step(ids, n, cos, sin, causal)

        @ai.graph
        def decode(ids: tensor((1, 1), scalar=np.int32), kv: tensor(kv_dims),
                   cos_pos: tensor((1, 1, d)), sin_pos: tensor((1, 1, d)),
                   mask: tensor((1, 1, capacity)), slot: tensor((1, capacity, 1))) -> result:
            return step(ids, 1, cos_pos, sin_pos, mask, kv, slot)

    return module


def _read_weights(folder, config, g, dtype, budget):
    """Check all manifests and shapes before materializing any tensors."""
    from safetensors import safe_open

    index = folder / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.exists() else None
    names = sorted(set(files.values())) if files is not None else ["model.safetensors"]
    expected = g.expected()
    size = sum(int(np.prod(shape)) * dtype.itemsize for shape in expected.values())
    if size >= budget:
        raise MemoryError("materialized parameters exceed memory budget")
    found = set()
    for name in names:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("invalid safetensors shard index")
        with safe_open(folder / name, framework="np") as shard:
            for key in shard.keys():
                tensor = shard.get_slice(key)
                if (key in found or key not in expected or tuple(tensor.get_shape()) != expected[key]
                        or tensor.get_dtype() not in ("F16", "F32")
                        or (files is not None and files.get(key) != name)):
                    raise ValueError(f"unsupported or mismatched Qwen2 parameter {key}")
                found.add(key)
    tied = config.get("tie_word_embeddings") and "lm_head.weight" not in found
    if (files is not None and set(files) != found) or found | ({"lm_head.weight"} if tied else set()) != set(expected):
        raise ValueError("missing Qwen2 parameters")
    weights = {}
    for name in names:
        with safe_open(folder / name, framework="np") as shard:
            for key in shard.keys():
                weights[key] = shard.get_tensor(key).astype(dtype, copy=False)
                if not np.isfinite(weights[key]).all():
                    raise ValueError(f"non-finite parameter {key}")
    if tied:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    return weights, size


class Qwen2:
    """CPU-side graph author plus native model handles, with no framework model copy."""
    def __init__(self, path, preference, budget, *, dtype="float32"):
        folder = Path(path)
        config = json.loads((folder / "config.json").read_text())
        self.dims = g = Dimensions.parse(config)
        if dtype not in ("float32", "float16"):
            raise ValueError("expected float32 or float16")
        self.dtype = np.dtype(dtype)
        self.scaled = preference == "ane" and dtype == "float16"
        weights, self.parameter_bytes = _read_weights(folder, config, g, self.dtype, budget)
        self.runtime = Runtime(device=preference)
        if self.runtime.executor != "native":
            raise ValueError("Qwen2 requires the native Core AI executor")
        digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.graph = Graph("dense-qwen2", author, {"author": digest},
                           {"ids": {"shape": [-1, 1], "dtype": "int32"}},
                           {"prefill": {}, "decode": {}}, weights).freeze()
        generation = folder / "generation_config.json"
        policy = json.loads(generation.read_text()) if generation.exists() else {}
        self.eos = policy.get("eos_token_id", config.get("eos_token_id"))

    def prepare(self, prompt, capacity):
        if not (1 <= prompt <= capacity <= self.dims.limit):
            raise ValueError("invalid Qwen2 prompt length or capacity")
        kernel, origin = self.runtime.compile_sync(
            self.graph, options=dict(model=asdict(self.dims), prompt=prompt,
                                     capacity=capacity, dtype=self.dtype.name, scaled_residual=self.scaled))
        if kernel is None:
            raise RuntimeError("dry run cannot execute Qwen2")
        self.runtime.require(kernel, "prefill", "decode")
        return kernel, origin

    def close(self):
        self.runtime.close()
