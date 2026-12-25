# Running the Apple workloads

## Reproduce from the repository root

The [runner](../run.sh) is the shortest path. See the [quick start](../README.md).
For manual steps, set `D` to a fresh absolute output directory.
Use a dedicated shell so other projects keep their environment.

```sh
mkdir -p "$D/build" "$D/tmp" "$D/home/Library/Caches"
uv venv --python 3.12 "$D/venv"
. "$D/venv/bin/activate"
uv pip install coreai-core==1.0.0 numpy==2.5.5 pybind11==3.1.0 ml_dtypes==0.6.0 pytest==9.2.0
export TMPDIR="$D/tmp" CLANG_MODULE_CACHE_PATH="$D/modules"
export PYTHONPATH="$PWD:$D/build"
export HOME="$D/home" CFFIXED_USER_HOME="$D/home" XDG_CACHE_HOME="$D/home/Library/Caches"
export COREAI_JIT_CACHE_DIR="$D/cache" USE_OS_COREAI=1 VECLIB_MAXIMUM_THREADS=1
unset USE_LOCAL_COREAI
python -m adaptive_apple.coreai.build "$D/build"
python -m adaptive_apple.benchmarks.basic
python -m pytest -q
ADAPTIVE_COREAI_TEST_DEVICE=1 python -m pytest -q tests/apple/test_workloads.py tests/apple/test_recovery_device.py
```

The [Python API](../adaptive_apple/coreai/README.md) defaults to native
loading and inference. Set `COREAI_JIT_EXECUTOR=python` before construction
to use the SDK adapter. The executor participates in the calibration key.
Keep results from different executors in different output directories.
The optional `--ablate` runner uses the Python SDK for profiling and the
entire storage backing comparison, including its baseline.

## ANE specialization recovery

The [Apple runtime](../adaptive_apple/runtime.py) subclasses the public
`adaptive_apple.coreai.Runtime`. Use the same standalone build above for every
mode. Recovery is off by default. Only an explicit `device="ane"`
is eligible. The benchmark runner builds and selects the helper automatically
when passed `--invalidate-ane-cache`.

For manual use, build this package's helper once in a trusted, private
directory. The command prints its absolute library path. The Python process
loads it only when targeted invalidation is requested.

```sh
ADAPTIVE_APPLE_ANE_LIBRARY="$(python -m adaptive_apple.ane_cache "$D/build")"
export ADAPTIVE_APPLE_ANE_LIBRARY
python -m adaptive_apple.benchmarks.validate 1024 original ane 907 --invalidate-ane-cache
```

```python
import asyncio
import numpy as np
from adaptive_apple.benchmarks.basic import graph
from adaptive_apple.runtime import Runtime


async def run():
    jit = Runtime(device="ane", invalidate_ane_cache=True)
    kernel, origin = await jit.compile(graph())
    print(origin, jit.load_recovery(kernel))
    x = np.arange(4, dtype=np.float32)
    result = await jit.launch(kernel, {"x": x})
    np.testing.assert_array_equal(result["y"].numpy(), x + 1)


asyncio.run(run())
```

Alternatively, pass `recovery_dir=path` instead of `invalidate_ane_cache=True`
to use an isolated child with a temporary home. The directory must exist
and be writable. This mode skips the Swift invalidation helper. Both options work with
`Router.compile`. Launches, state allocation and input binding stay on the
original native or SDK kernel. Use `jit.load_recovery(kernel)` for diagnostics.
It returns `None` for an ordinary load, or a copy of the original recovery
record, including on memory hits. A `reopen` means the locked recheck
succeeded without invalidation. `invalidate` and `prime` identify actual
repairs. The initial SDK error and elapsed recovery time are recorded.
To diagnose an already cached 1024-token original encoder, use
`python -m adaptive_apple.benchmarks.recovery_check "$D/check.json" 1024 original --invalidate-ane-cache`.
Omit the flag for isolated priming. The diagnostic refuses cache misses and
the GPU-only `slice` variant before opening an ANE model. Inspect the JSON
for per-variant errors. See [failure handling](DESIGN.md#specialization-recovery-and-energy-routing).

## Optional graph and request APIs

* A `adaptive_apple.coreai.Graph` supplies a stable ID, dependency digests, tensor specs and an entry schema. Freeze it for an immutable weight snapshot. The [weighted graph](../adaptive_apple/benchmarks/basic.py) shows compile, explicit load and launch. [Transformer graphs](../adaptive_apple/benchmarks/graphs.py) declare their own state, shapes and variants.
* The binding owns `Runtime.bind` and hardware constraints. [Layout](../adaptive_apple/layout.py) inspects exposed strides and estimates aligned storage. Opaque native storage reports unknown strides. These estimates do not measure physical traffic.
* [AttentionPlan](../adaptive_apple/attention.py) receives projected Q, K, V in channel-first layout and an optional additive mask shaped `[batch, keys, queries]`. It partitions queries only. Each query must see at least one key.
* [RequestScope](../adaptive_apple/reuse.py) memoizes deterministic functions. Bind each dependency and rebind after changes. Keep results immutable and avoid hidden dependencies or recursive scope calls. [Cross-attention](../adaptive_apple/benchmarks/cross.py) reuses the SDK projection outputs directly.
* [Diagnostics](../adaptive_apple/diagnostics.py) open a separate verified model handle for optional SDK function tracing. Tracing runs outside timed invocations. Normal inference uses the standalone runtime.

## Calibration and independent evaluation

For energy measurements put [macmon 0.12.3](https://github.com/vladkens/macmon/releases/tag/v0.12.3) on PATH. The power monitor is optional. Do not mix outputs from different machines or runs in one results directory.

```sh
R="$D/build/results"
python -m adaptive_apple.benchmarks.lifecycle "$R"
python -m adaptive_apple.benchmarks.layouts "$R" 32
python -m adaptive_apple.benchmarks.benchmark calibrate --out "$R"
python -m adaptive_apple.benchmarks.benchmark evaluate --out "$R"
python -m adaptive_apple.benchmarks.report "$R"
python -m adaptive_apple.benchmarks.route encoder 256 --goal energy --out "$R"
python -m adaptive_apple.benchmarks.route decoder 32 --steps 16 --device auto --out "$R"
```

For a single command, `python -m adaptive_apple.benchmarks.benchmark all --out "$R"` calibrates and evaluates each length. Add `--encoder 256 --decoder 32` for a smaller matrix. An empty length list skips that workload. Mode `validate` runs only the numerical checks. The default matrix covers encoder 256, 512, 1024, 2048 and 4096 and decoder 32, 64, 128, 256, 1024 and 2048. Each length takes the shared exclusive lock at `/tmp/ane-optimization-benchmark.lock`. Allow time for other jobs in the queue. Rerun a single interrupted group with the same length filters. The controller checks free space, records failures and imposes a 150 s worker timeout, adjustable with `--timeout`.

[Router](../adaptive_apple/routing.py) is SDK-independent until compilation. Supply an ordered list of `gpu/name`, `ane/name`, `default/name` and/or `cpu/name` IDs with a safe baseline first. Use a context containing the toolchain, hardware, power source, candidate revision, model digest, length, phase and step count as in [benchmark.py](../adaptive_apple/benchmarks/benchmark.py). The plan filename hashes this context and the candidate list. Keep the Router to reuse per-device Runtimes. `Router.compile(factory, goal=..., device=...)` returns a Choice, Runtime, Kernel and cache source. A factory maps a variant to a Graph and its options. Resolve once before creating state. Pass `required=` with the function names or a Choice-to-names callable and optionally `eligible=` with the independently verified candidate IDs. The router can try a qualified alternative before a request begins. A forced device never selects a different preference. The OS may still fall back internally.

Plans rank per-round means by latency, chip energy or their product, then take the median. A gain under 3% or overlapping ranges against the stable baseline retains that baseline. For decoder plans the model estimates prefill plus expected steps times isolated decode, then uses separately timed complete requests for the decision. The default calibration and evaluation seeds are 71 and 907. Override them with `--calibration-seed` and `--evaluation-seed`. Evaluation checks the actual calibration file for the same shape and rejects overlapping session seeds. It reloads plans and replays the selected and forced candidates. Identical choices share one measurement per phase. Plans contain the predictions and measured scores. No plan means an explicitly uncalibrated baseline. Missing power can trigger an explicit latency fallback. The default sample calibrates 1 and 16 steps. The separate `--ablate` mode calibrates 16 steps and replays all candidates that passed calibration. It includes a host copy for each cached decode result to match full recomputation. Other counts in 1–16 can execute with the baseline until a matching plan is supplied. An independent evaluation can veto candidates in both default and ablation modes. It never ranks them again. A session serializes whole requests and cannot migrate state.

### Measurements and limitations

Version 3 preserves candidate order for gains below 3% among optimized variants. Complete decoder requests use matched energy rounds for the energy objective. Both rules keep the initial baseline guard. For the decision rule and a focused rerun see [specialization recovery and energy routing](DESIGN.md#specialization-recovery-and-energy-routing). The report replays version 1 and both historical version 2 policies by suite. Runtime selection ignores these archived plans. Recalibrate before using the new policy. The graph cache format is unchanged.

Each worker independently checks FP16 outputs after every load and before timing. The per-round error vector and per-step maximum across workers are stored with the run. The reference compares FP16 outputs against a token-major NumPy FP32 oracle with the quantized weights, using relative L2 below 0.005. For causal inference, one triangular reference over prompt and all distinct future vectors gives every prefix result. The driver validates two interleaved sessions, reset, prompt replacement, bad requests and every generated token. It warms for at least 450 ms and 12 calls, times at least two seconds per window and rotates order over three rounds. Each call waits for completion. The full baseline recomputes a causal, padded length L+16, including future masked slots, and extracts the current output. Decode-only windows rewind logical length and mask all stale slots before reuse. Complete requests include fresh state, input binding, prefill and each decode.

The report audits each raw `macmon pipe -i 100` JSONL against wall-clock timestamps, discards 300 ms at the start and 100 ms at the end and requires ten valid samples. Chip watts times mean ms gives mJ per call. Medians of energy and EDP use paired values from the same round. System power includes background processes. No idle subtraction, dispatch counts, ANE utilization percentages or physical byte estimates are inferred. Machine load averages and power supply are recorded. Measurements describe one layer.

Open `index.html` offline. `summary.csv` and `summary.json` contain medians, ranges, rates and minimum sample counts. The per-group JSON contains windows, errors, route choices, environment and failures. Raw JSONL, `plans/`, `failures.json`, `environment.json`, `layouts.json` and `lifecycle.json` support independent review. With Playwright installed and a Chromium binary available, run `CHROMIUM=/path/to/chromium python tests/apple/check_report.py "$R/index.html"` to test the controls offline. See [design evidence](DESIGN.md) and [local results](RESULTS.zh.md).

## Offline replay

The report command takes a directory of completed benchmark runs and
writes its HTML and summaries there. For historical replay use a copy
of the input JSON, JSONL and plan directory. The following read-only
audit expects the original two verified workload pairs and the CSV
archives in this checkout. It checks SHA-256 digests for the archived
CSVs, recomputes power windows and replays the saved plans.

```sh
python -m adaptive_apple.benchmarks.history "$VERIFIED" --measurements docs/measurements
python tests/apple/check_report.py "$R/index.html"
```

The second command requires Playwright with Chromium. The audit never
needs to open a model. Historical plans are for offline analysis only.
