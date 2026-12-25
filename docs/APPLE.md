# Adaptive Apple

Adaptive includes a Core AI authoring, caching and inference package for Apple silicon.
This tree contains its own Swift library, a native C++ API and an optional
Python host. Graph optimization, device calibration and specialization
recovery are separate from the generic runtime.

## Start with the portable checks

Run these commands from this repository with Python 3.11 or later.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install '.[test]'
python -m pytest -q tests/apple
```

Device-dependent tests are skipped when the SDK, backend or explicit test
flag is absent. Routing and report replay do not load Core AI or PyTorch.

## Run on a Mac

Use Apple silicon, macOS 27, a Swift toolchain with the Core AI SDK,
Apple Clang and Python 3.12.
Only this checkout is required.
Install `adaptive-inference[device]` in a clean environment. The interim
standalone Apple wheel and the combined wheel both provide `adaptive_apple`.
Installing both into the same environment can replace files from one with
files from the other. The combined package contains all the Apple code.

The [Qwen2 regression](QWEN2.md) and [Qwen3-ASR frontend](QWEN3_ASR.md)
are independent workloads. The ASR decoder uses device-specific interleaved
state. Keep it native for the lifetime of the utterance. Exporting interleaved
state with `.numpy()` is intentionally rejected.

```sh
export D="$PWD/build"
./run.sh --check-only
```

The [runner](../run.sh) builds the extension inside a new run directory, checks
a weighted graph through the C++ runtime, runs portable tests, then exercises
13 workload cases including fresh-process disk reload, plus isolated recovery
checks. It uses `uv` to create
a private environment by default. To reuse an environment with coreai-core
1.0.0, NumPy, ml_dtypes, pybind11 and pytest, set `ADAPTIVE_COREAI_VENV` to its root.
The [binding guide](../adaptive_apple/coreai/README.md) shows how to migrate
imports, build against these headers and choose an executor. Native execution
is the default. To check the SDK adapter, run
`COREAI_JIT_EXECUTOR=python ./run.sh --check-only`.
Plain workload checks require both a cold load and an unaided reload.
To allow one targeted repair before inference, run
`./run.sh --check-only --invalidate-ane-cache`. The runner compiles
[this package's Swift helper](../adaptive_apple/ane_cache.swift) in the run
directory. Both modes use the same local build command.
The [recovery guide](README.md#ane-specialization-recovery) includes
Python usage and a subprocess alternative that skips the extra helper.
Run one suite at a time.
The scripts share `/tmp/ane-optimization-benchmark.lock`.

[Reproduction guide](README.md) covers calibration, independent evaluation,
the report viewer and replay from archived inputs.

## Modules

| Module | Responsibility |
| --- | --- |
| [coreai](../adaptive_apple/coreai/README.md) | Graphs, input binding, C++ extension and optional Python SDK adapter |
| [qwen2](../adaptive_apple/qwen2.py) | Dense Qwen2 graph author, Safetensors validation and two native entries |
| [attention](../adaptive_apple/attention.py) | Head grouping and query tiles with all keys visible |
| [layout](../adaptive_apple/layout.py) | Strides, estimated storage and window transforms |
| [reuse](../adaptive_apple/reuse.py) | Request-scoped reuse and slot updates |
| [routing](../adaptive_apple/routing.py) | Plan persistence, candidate ranking and runtime selection |
| [runtime](../adaptive_apple/runtime.py) | Opt-in recovery during Core AI model loading |
| [recovery](../adaptive_apple/recovery.py) | Verified, serialized recheck and one targeted repair |
| [diagnostics](../adaptive_apple/diagnostics.py) | Optional SDK model and function inspection |
| [benchmarks](../adaptive_apple/benchmarks/) | Transformer builders, numerical validation, workers, power and reports |

The [Qwen2 author](../adaptive_apple/qwen2.py) exposes a two-entry dense decoder
to the Adaptive Inference engine. Its FP32 path accepts float Safetensors
without materializing a PyTorch model. Model applications supply the tokenizer,
session, position controls and KV budget. No model weights are distributed.
A device preference does not identify operator placement.

## Provenance

Extracted by path from the DeepJIT fork at `2da3d13` with the [MIT license](../LICENSE).
Filtered commits have new IDs. IDs and observations in [design notes](DESIGN.md),
[baseline](RESULTS.zh.md), [ablations](OPTIMIZATIONS.zh.md)
and [long-context experiments](LONG_CONTEXT.zh.md) refer to the original
fork and its hardware. The wheel includes the Python package, binding sources,
the Swift recovery helper and the HTML template.
Historical measurements, tests and the runner remain in the source checkout.
