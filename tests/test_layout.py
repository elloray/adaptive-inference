import numpy as np
import pytest

from adaptive_apple.layout import Layout


@pytest.mark.parametrize("length", [1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129])
def test_strides(length):
    x = np.empty((length, 8), np.float16).T
    l = Layout.inspect(x)
    assert l.strides == (1, 8)
    assert l.estimate_bytes() == 8 * ((length+31)//32) * 64
    assert l.estimate_bytes(axis=0) == length * 64
    assert Layout.inspect(x[:, ::-1]).strides == (1, -8)


def test_opaque_storage_does_not_invent_strides():
    from types import SimpleNamespace

    layout = Layout.inspect(SimpleNamespace(dtype="float16", shape=[3, 5]))
    assert layout.strides is None and layout.estimate_bytes() == 3 * 64
