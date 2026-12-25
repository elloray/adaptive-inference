# Adaptive Inference

An experimental, offline Python engine for local dense Qwen2 checkpoints.
It owns model inspection, hardware inventory, CPU and PyTorch MPS execution,
session-local paged KV storage and experimental CPU attention specialization.
The engine uses no DeepJIT runtime. The optional [multi-layer experiment](experiments/layers.py)
is the only client of DeepJIT. It uses its public Core AI graph API.

## Try it locally

From a source checkout with Python 3.11 or later, inventory and the archived
report work with the standard library. The following commands do not fetch models.

```sh
python -m adaptive_inference --help
python -m adaptive_inference profile --cache-dir build/profile --output build/inventory.json
python -m unittest discover -s tests -v
python -m experiments.check_evidence
python -m experiments.report --out build/report
```

Install the model extras in an isolated environment to enable the full CPU
tests and the synthetic, two-layer correctness fixture. A compatible existing
environment can also run the commands directly.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install '.[model]'
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m unittest discover -s tests -v
python -m experiments.validate --output build/boundaries.json
```

The CLI and `adaptive_inference` package are installed by the wheel.
Tests, experiments and archived evidence stay in the checkout. The optional
`probe` extra enables separate Core AI profiling on supported Macs. Running
the engine does not require that extra.

## Use local weights

Set `MODEL` to a complete local, unquantized Qwen2 directory with its tokenizer
and Safetensors files. Inspection reads metadata. Generation is greedy.

```sh
python -m adaptive_inference inspect "$MODEL"
python -m adaptive_inference generate "$MODEL" "Hello" --device cpu --max-new-tokens 8
```

```python
from adaptive_inference import Engine

with Engine(model=local_path, devices=["cpu"]) as engine:
    for fragment in engine.generate("Hello", max_new_tokens=8):
        print(fragment, end="")
```

The default is CPU. `--device gpu` requests PyTorch MPS. `--jit` requires CPU FP32.
Whole-model ANE, quantized formats, MoE and cross-device scheduling remain
outside the implemented engine. A synthetic fixture cannot establish real-model
quality or throughput.

## Project scope and history

* [Architecture](docs/ARCHITECTURE.md) and [roadmap](docs/ROADMAP.md)
* [Reproduction and reporting](docs/BENCHMARKS.md) and [hardware contracts](docs/HARDWARE.md)
* [Historical observations](docs/FINDINGS.md) and [status](docs/PROGRESS.md)

This project was extracted by path from the DeepJIT fork at `2da3d13`.
The [MIT license](LICENSE) is preserved. Earlier commits have new IDs in
this repository. Original IDs in historical records refer to the fork.
The companion `deepjit-apple` checkout owns single-layer Core AI benchmarks
and their audit tooling. Neither project is needed to run the engine tests.
