"""Single-layer workloads for validating the general graph runtime."""
import hashlib
from pathlib import Path
from typing import Annotated

from coreai import authoring as ai
import numpy as np

from adaptive_apple.coreai import Graph
from adaptive_apple import attention, reuse
from . import reference, state_compat


ENCODERS = ("original", "heads", "fused", "dynamic")
CHUNKED = {f"{prefix}{size}": (size, separate)
           for prefix, separate in (("q", False), ("hq", True)) for size in (128, 256, 512)}
ENCODERS += (*CHUNKED, "multi")
DECODERS = ("full", "explicit", "gated", "slice")
FIXED = ("fixed", "fixed_native", "split_channels", "split_heads")
EXPLICIT = ("explicit", "fixed", "split_channels", "split_heads")
DECODERS += FIXED
F16 = np.float16


def tensor(shape, name=None, dtype=F16):
    return Annotated[ai.Value, ai.TensorType(shape, dtype, name=name)]


def shape(n):
    return (1, 768, 1, n)


def capacity(n):
    return (n + 16 + 31) // 32 * 32


def norm(x):
    rms = ai.reduce_mean(ai.mul(x, x), [1])
    return ai.broadcasting_mul(x, ai.rsqrt(ai.broadcasting_add(rms, F16(1e-5))))


def conv(x, w):
    return ai.conv2d(x, w[:, :, None, None], [1, 1], [1, 1], 1)


def project(x, w, fused=False):
    h = norm(x)
    if fused:
        return ai.split(conv(h, np.concatenate([w[c] for c in "qkv"])), np.uint32([768] * 3), 1)
    return [conv(h, w[c]) for c in "qkv"]


def finish(x, context, w):
    residual = ai.add(x, conv(context, w["o"]))
    hidden = ai.gelu(conv(norm(residual), w["up"]), approximate="tanh")
    return ai.add(residual, conv(hidden, w["down"]))


def attend(q, k, v, n, per_head=False, mask=None, history=None):
    q = ai.broadcasting_mul(q, F16(1/8))
    if per_head:
        # Keep key on axis 1, including in the 4D softmax.
        qt, vt = [ai.reshape(a, [1, 768, n]) for a in (q, v)]
        kt = ai.transpose(ai.reshape(k, [1, 768, n]), np.uint32([0, 2, 1]))
        parts = [ai.split(a, np.uint32([64] * 12), axis) for a, axis in ((qt, 1), (kt, 2), (vt, 1))]
        out = []
        for qi, ki, vi in zip(*parts):
            scores = ai.expand_dims(ai.batch_matmul(ki, qi), [2])
            p = ai.shrink_dims(ai.softmax(scores, 1), [2])
            out.append(ai.batch_matmul(vi, p))
        return ai.expand_dims(ai.concat(1, out), [2])

    if history is not None:
        old_k, old_v = ai.split(history, np.uint32([768, 768]), 1)
        k, v = ai.concat(3, [old_k, k]), ai.concat(3, [old_v, v])
    q, k, v = [ai.reshape(a, [12, 64, -1]) for a in (q, k, v)]
    scores = ai.batch_matmul(ai.transpose(k, np.uint32([0, 2, 1])), q)
    if mask is not None:
        scores = ai.broadcasting_add(scores, mask)
    return ai.reshape(ai.batch_matmul(v, ai.softmax(scores, 1)), [1, 768, 1, -1])


def causal(x, w, n):
    # rows are keys, columns queries
    mask = np.tril(np.full((1, n, n), -1e4, F16), k=-1)
    q, k, v = project(x, w)
    return finish(x, attend(q, k, v, n, mask=mask), w), k, v


def build(spec, w, flags):
    kind, n = flags["variant"], spec["inputs"]["x"]["shape"][-1]
    with ai.Module.create() as module:
        if kind in ENCODERS:
            @ai.graph
            def main(x: tensor(shape(n))) -> tensor(shape(n), "y"):
                q, k, v = project(x, w, kind == "fused")
                if kind in CHUNKED:
                    size, separate = CHUNKED[kind]
                    plan = attention.AttentionPlan(1, 12, 64, n, n, size, separate,
                                                   max_products=flags.get("max_products", 128))
                    return finish(x, plan.build(q, k, v), w)
                return finish(x, attend(q, k, v, n, kind in ("heads", "fused")), w)
        elif kind == "full":
            @ai.graph
            def prefill(x: tensor(shape(n))) -> tensor(shape(n), "y"):
                return causal(x, w, n)[0]

            @ai.graph
            def decode(x: tensor(shape(n + 16))) -> tensor(shape(n + 16), "y"):
                return causal(x, w, n + 16)[0]
        elif kind in ("split_channels", "split_heads"):
            split_decoder(n, w, kind)
        else:
            cached_decoder(n, w, kind)
    return module


def cached_decoder(n, w, kind):
    cap = capacity(n)
    kv_shape = (1, 1536, 1, cap)
    result = tensor(kv_shape, "next_kv")
    state = tensor(kv_shape)
    mask_type = tensor((1, cap if kind in FIXED else cap + 1, 1))
    output = tensor(shape(1), "y")

    @ai.graph
    def prefill(x: tensor(shape(n)), kv: state) -> tuple[tensor(shape(n), "y"), result]:
        y, k, v = causal(x, w, n)
        # Keep a real read of the state in both entrypoints. Unused native
        # arguments can crash ReadHandleOpPattern on macOS 27.0.
        tail = ai.slice_(kv, [0, 0, 0, n], list(kv_shape), [1] * 4)
        return y, ai.concat(3, [ai.concat(1, [k, v]), tail])

    def step(x, kv, mask):
        q, k, v = project(x, w)
        # Read only old visible tokens. Current K/V is appended once outside history.
        y = finish(x, attend(q, k, v, 1, mask=mask, history=kv), w)
        return y, ai.concat(1, [k, v])

    if kind == "slice":
        index = tensor((4,), dtype=np.int32)

        @ai.graph
        def decode(x: tensor(shape(1)), kv: state, mask: mask_type,
                   start: index, end: index) -> tuple[output, result]:
            y, update = step(x, kv, mask)
            return y, ai.slice_update(kv, start, end, [1, 1, 1, 1], update)
    else:
        @ai.graph
        def decode(x: tensor(shape(1)), kv: state, mask: mask_type,
                   slot: tensor((1, 1, 1, cap))) -> tuple[output, result]:
            if kind in FIXED:
                q, k, v = project(x, w)
                new = reuse.replace_slot(kv, ai.concat(1, [k, v]), slot)
                k, v = ai.split(new, np.uint32([768, 768]), 1)
                return finish(x, attend(q, k, v, 1, mask=mask), w), new
            y, update = step(x, kv, mask)
            old = ai.broadcasting_mul(kv, ai.broadcasting_sub(F16(1), slot))
            return y, ai.add(old, ai.broadcasting_mul(update, slot))

    if kind not in EXPLICIT:
        state_compat.bind(prefill, 1, "next_kv")
        state_compat.bind(decode, 1, "next_kv")


def split_dims(n, kind):
    return (12, 64, capacity(n)) if kind == "split_heads" else shape(capacity(n))


def split_decoder(n, w, kind):
    cap = capacity(n)
    dims = split_dims(n, kind)
    state = tensor(dims)
    ko, vo = tensor(dims, "next_k"), tensor(dims, "next_v")

    def initialize(old, a):
        tail = ai.slice_(ai.reshape(old, list(shape(cap))), [0, 0, 0, n],
                         list(shape(cap)), [1]*4)
        return ai.reshape(ai.concat(3, [a, tail]), list(dims))

    @ai.graph
    def prefill(x: tensor(shape(n)), k: state, v: state) -> tuple[tensor(shape(n), "y"), ko, vo]:
        y, pk, pv = causal(x, w, n)
        return y, initialize(k, pk), initialize(v, pv)

    @ai.graph
    def decode(x: tensor(shape(1)), k: state, v: state, mask: tensor((1, cap, 1)),
               slot: tensor((1, 1, 1, cap))) -> tuple[tensor(shape(1), "y"), ko, vo]:
        q, pk, pv = project(x, w)
        nk, nv = [reuse.replace_slot(ai.reshape(old, list(shape(cap))), val, slot)
                  for old, val in ((k, pk), (v, pv))]
        y = finish(x, attend(q, nk, nv, 1, mask=mask), w)
        return y, ai.reshape(nk, list(dims)), ai.reshape(nv, list(dims))


def graph(n, kind):
    if kind not in ENCODERS + DECODERS or n <= 0:
        raise ValueError("invalid graph")
    configs = None
    if kind == "multi":
        configs = {"main": {f"s{i}": {"x": shape(i)} for i in (n, n+1)}}
    if kind in ("dynamic", "multi"):
        n = -1
    state = {} if kind in ("full", *EXPLICIT) else {"kv": ["float16", 1, 1536, 1, capacity(n)]}
    entries = {"main": {}} if kind in ENCODERS else {"prefill": state, "decode": state}
    deps = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (Path(__file__), Path(state_compat.__file__))}
    if kind in FIXED:
        deps["reuse"] = hashlib.sha256(Path(reuse.__file__).read_bytes()).hexdigest()
    if kind in CHUNKED:
        deps["attention"] = hashlib.sha256(Path(attention.__file__).read_bytes()).hexdigest()
    return Graph("pre-norm-v1", build, deps,
                 {"x": dict(shape=shape(n), layout="BCHW", dtype="float16")},
                 entries, reference.weights(), static_shapes=configs)


def entry_name(n, kind):
    return f"main_s{n}" if kind == "multi" else "main"


def options(kind, long_context=False):
    flags = {"variant": kind}
    if long_context and kind in CHUNKED:
        # Explicit stress test. The generic builder retains its lower default.
        flags["max_products"] = 384
    return flags
