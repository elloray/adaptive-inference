from dataclasses import replace

import pytest


def test_backend_import_without_site_packages():
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    script = """
import sys
sys.path.insert(0, sys.argv[1])
from adaptive_apple.coreai import Graph, Runtime
assert not set(sys.modules) & {'coreai', '_adaptive_apple_coreai', 'numpy', 'torch'}
"""
    subprocess.run([sys.executable, "-B", "-I", "-S", "-c", script, str(root)], check=True)


def test_constraint_identity():
    from adaptive_apple.coreai import Graph

    pytest.importorskip("numpy")
    g = Graph("id", None, {"rev": 1}, {}, {"main": {}}, {})
    assert g.snapshot()[0] != replace(g, constraints={"main": {"x": {}}}).snapshot()[0]


def test_detached_descriptor_export(monkeypatch):
    from types import SimpleNamespace
    import sys
    from adaptive_apple.coreai.layout import bind

    np = pytest.importorskip("numpy")

    class Array:
        def __init__(self, value):
            self.value = value

        @classmethod
        def from_descriptor(cls, descriptor):
            return cls(np.zeros(descriptor.shape, descriptor.dtype))

        def numpy(self):
            return self.value.copy().view()  # writable, non-owning, detached

    monkeypatch.setitem(sys.modules, "coreai", SimpleNamespace(runtime=SimpleNamespace(NDArray=Array)))
    x = np.arange(66, dtype=np.float16)[::-2]
    descriptor = SimpleNamespace(shape=(33,), dtype="float16")
    b = bind(x, descriptor, mode="descriptor")
    assert b.method == "bytes-fallback" and b.packed
    np.testing.assert_array_equal(b.value.numpy(), x)
    with pytest.raises(TypeError):
        bind(x.astype(np.float32), descriptor)
    with pytest.raises(ValueError):
        bind(x[:-1], descriptor)
