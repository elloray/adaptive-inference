"""NumPy oracle, independent of all Core AI graph operations."""
from functools import cache
import numpy as np


@cache
def weights():
    rng = np.random.default_rng(42)

    def matrix(out, inp):
        return (rng.standard_normal((out, inp), dtype=np.float32) / np.float32(np.sqrt(inp))).astype(np.float16)

    return dict(up=matrix(3072, 768), down=matrix(768, 3072),
                **{name: matrix(768, 768) for name in "qkvo"})


def inputs(length, seed):
    return np.random.default_rng(seed).standard_normal((1, 768, 1, length), dtype=np.float32).astype(np.float16)


def forward(x, causal=False):
    """Use token-major FP32, conventional Q Kᵀ and query chunks to limit scratch."""
    w = {k: v.astype(np.float32).T for k, v in weights().items()}
    x = x[0, :, 0].T.astype(np.float32)

    def norm(a):
        return a / np.sqrt(np.mean(a * a, axis=1, keepdims=True) + 1e-5)

    h = norm(x)
    q, k, v = [(h @ w[name]).reshape(-1, 12, 64).transpose(1, 0, 2) for name in "qkv"]
    result = np.empty_like(q)
    for i in range(0, len(x), 256):
        score = (q[:, i:i+256] @ k.transpose(0, 2, 1)) / 8
        if causal:
            score[:, np.arange(len(x))[None, :] > np.arange(i, i + score.shape[1])[:, None]] = -np.inf
        prob = np.exp(score - score.max(axis=-1, keepdims=True))
        result[:, i:i+256] = (prob / prob.sum(axis=-1, keepdims=True)) @ v

    residual = x + result.transpose(1, 0, 2).reshape(-1, 768) @ w["o"]
    f = norm(residual) @ w["up"]
    g = 0.5 * f * (1 + np.tanh(np.float32(np.sqrt(2 / np.pi)) * (f + 0.044715 * f**3)))
    return (residual + g @ w["down"]).T[None, :, None, :]


def error(output, expected):
    y = output.numpy() if hasattr(output, "numpy") else output
    if y.shape != expected.shape or y.dtype != np.float16 or not np.isfinite(y).all():
        raise ValueError(f"invalid output {y.shape} {y.dtype}, expected FP16 {expected.shape}")
    value = float(np.linalg.norm(y.astype(np.float32) - expected) / max(np.linalg.norm(expected), 1e-12))
    if not value < .005:
        raise ValueError(f"relative L2 {value}")
    return value


def projected_cache(x):
    """Independent token-major FP32 keys/values for inspecting every state write."""
    a = x[0, :, 0].T.astype(np.float32)
    a /= np.sqrt(np.mean(a*a, axis=-1, keepdims=True) + 1e-5)
    return np.stack([(a @ weights()[key].astype(np.float32).T).T for key in ("k", "v")])


def cache_error(session, projected, valid):
    if session.kv is None:
        return 0.
    if isinstance(session.kv, dict):
        actual = np.stack([session.kv[k].numpy().reshape(768, -1) for k in ("k", "v")])
    else:
        actual = session.kv.numpy().reshape(2, 768, -1)
    if np.any(actual[..., valid:] != 0):
        raise AssertionError("wrote outside valid prefix")
    return max(error(a[..., :valid], p[..., :valid]) for a, p in zip(actual, projected))
