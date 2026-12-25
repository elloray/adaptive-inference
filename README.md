# Adaptive Inference

Adaptive runs local dense Qwen2 checkpoints on CPU, PyTorch MPS and Apple
Core AI. The same [Engine](adaptive_inference/engine.py) owns tokenization,
greedy generation, request state and memory limits. The optional Apple path
uses the bundled [adaptive_apple](docs/APPLE.md) modules for graph construction,
caching and native execution. [Run the offline comparison](docs/QWEN2.md) with the
existing two-layer checkpoint. No model download is needed.

For real speech, [transcribe a WAV](docs/QWEN3_ASR.md) with an existing
Qwen3-ASR-1.7B Core AI export. This path shares the native loader and keeps
each utterance's interleaved decoder state separate.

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

The wheel includes the CLI, `adaptive_inference`, `adaptive_apple` and the
Swift/C++ sources. Build the optional native extension on the target Mac.
Tests, experiments and archived evidence stay in the checkout. The optional
`probe` extra enables separate Core AI profiling on supported Macs. Running
the engine does not require that extra.

For Core AI, follow the [three-path setup](docs/QWEN2.md) or run the
[standalone graph checks](docs/README.md) with `./run.sh --check-only`.
The engine, model programs, router, recovery helpers and benchmarks are all
in this checkout. CPU-only use never imports the Apple SDK.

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

Without a compatible calibration plan, auto starts on CPU. `--device mps`
and its alias `gpu` select PyTorch MPS. `coreai`, `coreai-gpu`, `coreai-ane`
and `coreai-cpu` select Core AI with the requested preference. The OS may
distribute work across compute units. `--jit` is the optional CPU FP32
attention specialization. For text generation, quantized models, MoE and live cross-device
migration are out of scope. Tiny synthetic inputs cannot establish real-model
quality or throughput.

## Transcribe local speech

After building the device extension, set `ASR` to a supported model package
and `PIN` to its trusted inventory digest. The command writes the text to stdout.

```sh
python -m adaptive_inference transcribe "$ASR" "$WAV" --digest "$PIN" --encoder ane
```

The decoder always prefers ANE. The encoder supports CPU-only, GPU-preferred
and ANE-preferred Core AI specializations. The [speech experiment](docs/QWEN3_ASR.md)
reports word errors, differences in generated tokens and energy separately.

## Project scope and history

* [Architecture](docs/ARCHITECTURE.md) and [roadmap](docs/ROADMAP.md)
* [Reproduction and reporting](docs/BENCHMARKS.md) and [hardware contracts](docs/HARDWARE.md)
* [Historical observations](docs/FINDINGS.md) and [status](docs/PROGRESS.md)

This project was extracted by path from the DeepJIT fork at `2da3d13`.
The graph runtime and Apple experiments now live in this repository.
Building, testing and running them requires no external DeepJIT checkout,
headers, Python modules, shared libraries or cache.
The [MIT license](LICENSE) is preserved. Earlier commits have new IDs in
this repository. Original IDs in historical records refer to the fork.
