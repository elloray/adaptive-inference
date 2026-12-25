import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")


def example():
    from adaptive_apple.coreai import Graph

    return Graph("add", None, {"rev": 1}, {"x": {"shape": [1, -1]}},
                 {"main": {}}, {"w": np.arange(6).reshape(2, 3).T},
                 static_shapes={"main": {"a": {"x": [1, 4]}, "b": {"x": [1, 5]}}})


def test_frozen():
    g = example()
    frozen = g.freeze()
    source, w = frozen.snapshot()
    assert set(json.loads(source)["entries"]) == {"main_a", "main_b"}
    with pytest.raises(ValueError):
        w["w"].flags.writeable = True
    with pytest.raises(TypeError):
        w["w"] = np.ones(3)
    g.weights["w"][:] = 0
    g.dependencies["rev"] += 1
    assert w["w"].reshape(6).shape == (6,)
    src, again = frozen.snapshot()
    assert src == source and src != g.snapshot()[0]
    assert np.shares_memory(again["w"], w["w"])
    np.testing.assert_array_equal(again["w"], np.arange(6).reshape(2, 3).T)


def test_weight_identity():
    values = {"z": np.ones(2), "a": np.zeros(2)}
    original = replace(example(), weights=values).freeze()
    reverse = replace(example(), weights=dict(reversed(list(values.items())))).freeze()
    assert list(original.snapshot()[1]) == ["z", "a"]
    assert list(reverse.snapshot()[1]) == ["a", "z"]
    assert original.source != reverse.source
    for bad in (0, "", None):
        with pytest.raises(ValueError, match="weight names"):
            replace(example(), weights={bad: np.ones(2)}).freeze()


@pytest.mark.parametrize("cfg", [{"wrong": {}}, {"main": {}}, {"main": {"bogus!": {"x": [1, 3]}}},
                                {"main": {"a": {"x": [1, 0]}}}, {"main": {"a": {"x": [2, 3]}}}])
def test_bad_shapes(cfg):
    with pytest.raises(ValueError):
        replace(example(), static_shapes=cfg).freeze()


@pytest.mark.parametrize("failure", ["unavailable", "wrong shape"])
def test_entry_isolation(failure):
    pytest.importorskip("coreai")
    from adaptive_apple.coreai._sdk import Executable

    def load(name):
        if name == "main_b" and failure == "unavailable":
            raise RuntimeError("unavailable")
        # main_b needs width 5. A mismatched descriptor should only disable it.
        desc = SimpleNamespace(state_names=[], input_names=["x"],
                               input_descriptor=lambda _: SimpleNamespace(shape=(1, 4)))
        return SimpleNamespace(desc=desc)

    e = Executable(SimpleNamespace(load_function=load), json.loads(example().snapshot()[0]), "auto")
    assert e.function("main_a")
    with pytest.raises(RuntimeError, match="unavailable" if failure == "unavailable" else "input x"):
        e.function("main_b")


def test_scalar_type_identity():
    ml = pytest.importorskip("ml_dtypes")

    def source(dtype):
        return replace(example(), weights={"w": np.zeros(2, dtype)}).snapshot()[0]

    assert source(ml.int4) != source(ml.uint4)
    if hasattr(ml, "bcomplex32"):
        assert source(ml.bcomplex32) != source(ml.complex32)


def test_weight_dtype_metadata():
    for scale in (2, [2]):
        dtype = np.dtype("float32", metadata={"scale": scale})
        with pytest.raises(TypeError, match="dtype metadata"):
            replace(example(), weights={"w": np.ones(2, dtype=dtype)}).freeze()


def test_unsupported_scalar():
    class LocalScalar(np.void):
        pass

    for dtype in ("V0", np.dtype((LocalScalar, "V4"))):
        with pytest.raises(TypeError, match="plain"):
            replace(example(), weights={"w": np.zeros(2, dtype=dtype)}).freeze()


def test_input_byte_order():
    native = np.dtype("float32")
    for order in ("=", "<" if np.little_endian else ">"):
        replace(example(), inputs={"x": {"dtype": order + "f4"}}, static_shapes=None).freeze()
    with pytest.raises(ValueError, match="input x requires native byte order"):
        replace(example(), inputs={"x": {"dtype": native.newbyteorder("S").str}}, static_shapes=None).freeze()
