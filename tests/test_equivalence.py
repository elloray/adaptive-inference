"""Small algebra tests, independent of the installed SDK and accelerator."""
import sys
from types import SimpleNamespace
import numpy as np
import pytest

from adaptive_apple.attention import AttentionPlan
from adaptive_apple.layout import windows_nhwc
from adaptive_apple.reuse import replace_slot


@pytest.fixture
def algebra(monkeypatch):
    def softmax(z, axis):
        p = np.exp(z-z.max(axis, keepdims=True))
        return p/p.sum(axis, keepdims=True)

    def split(x, sizes, axis):
        assert x.shape[axis] == sum(sizes)
        return np.split(x, np.cumsum(sizes)[:-1].astype(int), axis=axis)

    ops = SimpleNamespace(reshape=np.reshape, transpose=np.transpose, add=np.add,
                          broadcasting_add=np.add, broadcasting_mul=np.multiply,
                          broadcasting_sub=np.subtract, batch_matmul=np.matmul,
                          concat=lambda axis, parts: np.concatenate(parts, axis=axis),
                          split=split, softmax=softmax,
                          expand_dims=lambda x, axes: np.expand_dims(x, tuple(axes)),
                          shrink_dims=lambda x, axes: np.squeeze(x, tuple(axes)))
    monkeypatch.setitem(sys.modules, "coreai", SimpleNamespace(authoring=ops))


@pytest.mark.parametrize("per_head", [True, False])
@pytest.mark.parametrize("block", [2, 7, 9, 20])
@pytest.mark.parametrize("nk", [7, 11, 17])
def test_masked_cross(algebra, block, per_head, nk):
    rng = np.random.default_rng(42)
    b, h, d, nq = 2, 3, 4, 11
    q, k, v = [rng.normal(size=(b, h, n, d)).astype(np.float32) for n in (nq, nk, nk)]
    mask = rng.integers(0, 3, (b, nq, nk)) == 1
    mask |= np.arange(nk) > (np.arange(nq)[:, None]+2)
    mask[:, :, 0] = False
    z = (q @ k.swapaxes(-1, -2))/np.sqrt(np.float32(d))
    z = np.where(mask[:, None], -np.inf, z)
    p = np.exp(z-z.max(-1, keepdims=True))
    expected = p/p.sum(-1, keepdims=True) @ v

    def channels(a):
        return a.swapaxes(-1, -2).reshape(b, h*d, 1, -1)

    actual = AttentionPlan(b, h, d, nq, nk, block, per_head).build(
        channels(q), channels(k), channels(v), mask=np.where(mask, -1e4, 0).astype(np.float32).swapaxes(1, 2),
        dtype=np.float32)
    np.testing.assert_allclose(actual, channels(expected), atol=2e-6)


def test_window_indices(algebra):
    x = np.arange(2*6*15*31).reshape(2, 6, 15, 31)
    w = windows_nhwc(x, x.shape, (2, 5))
    expected = np.stack([batch[i:i+2, j:j+5] for batch in x for i in range(0, 6, 2) for j in range(0, 15, 5)])
    np.testing.assert_array_equal(w, expected)
    np.testing.assert_array_equal(windows_nhwc(w, x.shape, (2, 5), reverse=True), x)
    with pytest.raises(ValueError):
        windows_nhwc(x, x.shape, (2, 7))


def test_fixed_slot(algebra):
    old = np.arange(16*64, dtype=np.float16).reshape(1,16,1,64)
    for pos in (0, 1, 31, 32, 63):
        slot = np.zeros((1,1,1,64), dtype=np.float16)
        slot[..., pos] = 1
        new = np.full((1,16,1,1), -5, np.float16)
        actual = replace_slot(old, new, slot)
        expected = old.copy()
        expected[..., pos:pos+1] = new
        np.testing.assert_array_equal(actual, expected)
