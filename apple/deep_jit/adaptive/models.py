"""Offline inspection. Do not follow repository IDs to a network client."""
import json
from pathlib import Path


def inspect_model(path):
    path = Path(path).expanduser().absolute()
    if path.suffix.lower() == ".gguf" and path.is_file():
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError(f"invalid GGUF header in {path}")
        sidecar = path.with_suffix(".json")
        meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        size = path.stat().st_size
        return dict(path=str(path), format="gguf", bytes=size,
                    repository=meta.get("repository"), revision=meta.get("revision"),
                    declared_sha256=meta.get("sha256"), digest_verified=False,
                    size_matches=meta.get("size") == size if "size" in meta else None,
                    eligible=False, reason="GGUF is inspection-only")
    config = path / "config.json"
    if not config.is_file():
        raise ValueError(f"expected a local HF directory with config.json or a GGUF file: {path}")
    cfg = json.loads(config.read_text())
    family = cfg.get("model_type")
    index = path / "model.safetensors.index.json"
    if index.exists():
        names = set(json.loads(index.read_text())["weight_map"].values())
    else:
        names = {"model.safetensors"}
    if not names or any(Path(n).name != n or not n.endswith(".safetensors") for n in names):
        raise ValueError("invalid safetensors shard index")
    missing = [n for n in sorted(names) if not (path/n).is_file() or (path/n).stat().st_size < 8]
    reason = None
    if family != "qwen2" or cfg.get("architectures") != ["Qwen2ForCausalLM"]:
        reason = "requires dense Qwen2ForCausalLM"
    elif cfg.get("quantization_config") or cfg.get("quantization"):
        reason = "quantized checkpoint requires a qualified loader"
    elif cfg.get("use_sliding_window") or any(t != "full_attention" for t in (cfg.get("layer_types") or [])):
        reason = "sliding or hybrid attention requires a different state contract"
    elif missing:
        reason = "missing or truncated weights"
    elif not (path / "tokenizer.json").is_file():
        reason = "missing tokenizer.json"
    return dict(path=str(path), format="hf", architecture=family,
                routed_experts=cfg.get("n_routed_experts"), layers=cfg.get("num_hidden_layers"),
                quantization=cfg.get("quantization_config", cfg.get("quantization")),
                missing_shards=missing, bytes=sum((path/n).stat().st_size for n in names if n not in missing),
                eligible=reason is None, reason=reason)


def inventory(roots):
    candidates = set()
    for root in map(Path, roots):
        if root.is_file() or (root / "config.json").exists():
            candidates.add(root)
        elif root.is_dir():
            for pattern in ("*/config.json", "models--*/snapshots/*/config.json", "*.gguf", "gguf/*.gguf"):
                for file in root.glob(pattern):
                    candidates.add(file.parent if file.name == "config.json" else file)
    results = []
    for path in sorted(candidates):
        try:
            results.append(inspect_model(path))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            results.append(dict(path=str(path), eligible=False, reason=str(exc)))
    return results
