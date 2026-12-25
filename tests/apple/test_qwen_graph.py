"""Portable Qwen2 graph contract checks. Native calls are exercised by the model suite."""
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from adaptive_apple.qwen2 import Dimensions, rotary, _read_weights


def config():
    return dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"], hidden_act="silu",
                hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, intermediate_size=32, vocab_size=32,
                max_position_embeddings=2048, rms_norm_eps=1e-6)


@pytest.mark.parametrize("bad", [
    {"num_key_value_heads": 3}, {"num_attention_heads": 0}, {"hidden_size": 20},
    {"use_sliding_window": True}, {"hidden_act": "gelu"}, {"quantization": "int8"},
    {"model_type": "deepseek_v2"}, {"rope_parameters": {"rope_type": "dynamic"}},
    {"rms_norm_eps": 0}, {"layer_types": ["full_attention", "sliding_attention"]},
])
def test_unsupported_qwen(bad):
    with pytest.raises(ValueError):
        Dimensions.parse(dict(config(), **bad))


def test_rope_and_kv_geometry():
    dims = Dimensions.parse(config())
    assert dims.kv_shape(32) == (8, 32, 4)
    cos, sin = rotary(dims, 9, np.float32)
    assert cos.shape == (1, 9, 4)
    np.testing.assert_array_equal(cos[..., :2], cos[..., 2:])
    np.testing.assert_array_equal(sin[..., :2], sin[..., 2:])
    np.testing.assert_allclose(sin[0, 7], np.sin([7., .07, 7., .07]), rtol=2e-6)
    np.testing.assert_allclose(cos*cos + sin*sin, 1, atol=2e-7)


def test_loader_rejects_bad_shards_and_nonfinite_constants(tmp_path):
    save = pytest.importorskip("safetensors.numpy").save_file
    dims = Dimensions.parse(config())
    weights = {k: np.zeros(shape, np.float32) for k, shape in dims.expected().items()}
    output = tmp_path / "model.safetensors"
    save(weights, output)
    dtype = np.dtype("float32")
    tensors, size = _read_weights(tmp_path, config(), dims, dtype, 1<<20)
    assert size == sum(x.nbytes for x in tensors.values())
    with pytest.raises(MemoryError):
        _read_weights(tmp_path, config(), dims, dtype, size)
    weights["lm_head.weight"][0, 0] = np.inf
    save(weights, output)
    with pytest.raises(ValueError, match="non-finite"):
        _read_weights(tmp_path, config(), dims, dtype, 1<<20)
    index = tmp_path/"model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"model.norm.weight": "../model.safetensors"}}))
    with pytest.raises(ValueError, match="shard"):
        _read_weights(tmp_path, config(), dims, dtype, 1<<20)
