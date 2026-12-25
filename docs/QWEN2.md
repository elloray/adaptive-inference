# Qwen2 on CPU, MPS and Core AI

The [seeded model generator](../experiments/validate.py) creates a local
random-weight Qwen2 checkpoint with seed 11, two layers, hidden width 16,
FFN width 32, four query heads, two KV heads of dimension four, a vocabulary
of 32 and no stop token. All runs read the same tokenizer and Safetensors
files. This fixture exercises the complete execution path. Its latency and
power do not predict large-model throughput or answer quality.

## Set up the experiment

Use Apple silicon, macOS 27, a Swift and Clang toolchain with the Core AI SDK,
Python 3.12 and uv. Make macmon 0.12.3 available on PATH for power collection.
The CPU and MPS paths require the model extras. The Core AI path requires the
device extras from the same package. Combined validation uses both
to run Hugging Face as a reference. Run the commands from the source checkout
in a fresh shell. Select a volume with enough free space for the dependencies
and the asset caches. The output directories must be new.

```sh
mkdir -p build
export D="$(mktemp -d "$PWD/build/qwen.XXXXXXXX")"
mkdir -p "$D/native" "$D/tmp" "$D/home/Library/Caches"
export TMPDIR="$D/tmp" UV_CACHE_DIR="$D/uv" CLANG_MODULE_CACHE_PATH="$D/modules"
export SWIFT_MODULECACHE_PATH="$D/modules"
uv venv --python 3.12 "$D/venv"
. "$D/venv/bin/activate"
uv pip install '.[model,device,test]' numpy==2.5.5
export HOME="$D/home" CFFIXED_USER_HOME="$D/home" XDG_CACHE_HOME="$D/home/Library/Caches"
export PYTHONPATH="$PWD:$D/native" COREAI_JIT_CACHE_DIR="$D/cache"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_OS_COREAI=1 COREAI_JIT_EXECUTOR=native
unset USE_LOCAL_COREAI
python -m adaptive_apple.coreai.build "$D/native"
python -m experiments.validate --create-fixture "$D/model"
ADAPTIVE_QWEN_TEST_DEVICE=1 python -m pytest -q tests/qwen
```

When a copy of the exact fixture already exists, use its directory instead
of generating it again. Generation refuses to overwrite an existing directory.
The graph path reads NumPy arrays directly. It never needs a second Torch
model or a translation of the graph through PyTorch. The Python application
and Core AI authoring API still use Python. The native graph loader and
executor use C++20, Swift and the system Core AI runtime.

## Run one request

```sh
for path_name in cpu mps coreai coreai-gpu coreai-ane
do
  python -m adaptive_inference generate "$D/model" "a b c v7 v4 v9 v19 v27" \
      --device "$path_name" --max-new-tokens 16 --output "$D/$path_name.json"
done
```

```python
from adaptive_inference import Engine

with Engine(model, devices=["coreai"]) as engine:
    text = engine.generate("a b c", 16, stream=False)
    print(text, engine.last["generated_ids"])
    print(engine.last["steps"][0]["cache"])
```

* `gpu` is the original alias for `mps`. `coreai-gpu` means a GPU preference
  for Core AI. `coreai` delegates specialization to the system. Neither a
  preference nor a power channel establishes physical operator placement.
* CPU and MPS store paged KV. They retain the existing causal, grouped-query
  attention path. The optional `--jit` applies only to CPU FP32.
* Core AI supports batch one, dense unquantized Qwen2, full attention,
  SiLU, default RoPE and F16/F32 Safetensors. The validated fixture uses FP32.
  The Core AI graph takes token IDs, embeds them and applies all blocks,
  final RMS normalization and the vocabulary head. Each layer has biased
  Q/K/V projections, RoPE, GQA, causal attention and a gated SiLU MLP.
  The output gives the last logits and a native explicit KV value. Python
  reads logits for greedy selection. Only diagnostics materialize KV as NumPy.
* A prefill with a known request size selects capacity rounded up to 32 slots
  and bounded by the context limit. Decode consumes one token. A direct session
  caller should call `session.check_length(prompt_tokens + new_tokens - 1)`
  before prefill. The retained tensor belongs to that session. Each successful
  call publishes its successor. `reset()` drops both state and reservation.
  A launch error invalidates the session. A request never migrates state.
* The memory guard accounts for the frozen weight snapshot and two KV
  buffers per live Core AI session. Compilation scratch, framework allocators
  and device-specialized weights can raise process memory above this budget.
* The raw graph cache keys include author source, weights and dimensions,
  prompt width, capacity, dtype, graph options and toolchain. The system
  specializes the saved model when a preference opens it. Model handles stay
  local to the runtime. Slots and plans are separate from those assets.

## Calibrate, evaluate and replay

```sh
python -m experiments.qwen_compare "$D/model" --out "$D/results" --half
python -m experiments.qwen_report "$D/results"
python -m experiments.qwen_replay "$D/model" "$D/results" --out "$D/replay"
python -m adaptive_inference generate "$D/model" "a b c v7 v4 v9 v19 v27" \
    --plans "$D/results/plans" --goal energy --max-new-tokens 16 --output "$D/auto.json"
```

Omit `--half` for the five FP32 paths only. The optional FP16 GPU and ANE
preferences have independent correctness gates. They must match the original
FP32 checkpoint, including every selected token. Low average error alone is
insufficient. The comparison serializes measurement under
`/tmp/ane-optimization-benchmark.lock`. Run the parent commands to keep that
lock in force through asynchronous completion. No prior calibration is needed.

The ANE-preferred FP16 variant multiplies the embedding and both residual
projections by 32 and scales the RMS epsilon by 32 squared. For positive
`s`, `RMSNorm(s*x, s*s*eps)` equals `RMSNorm(x, eps)` in exact arithmetic.
It also computes SiLU as `0.5*x*(1 + tanh(x/2))`. These changes keep small
residuals and the normalization epsilon away from the FP16 subnormal range.
The option changes the graph key. Scaled weights that would overflow fail at
authoring time. Activations and rounding still need validation on each model.
The FP32 baselines and GPU preference keep the unscaled graph.

1. For each of two prompt lengths (8 and 32) and two prompt seeds (71 and
   907), interleave greedy and teacher-forced sessions for 16 positions.
   Compare logits and each layer's K and V with Hugging Face CPU FP32
   recomputing the full history. Require matching shapes, finite values,
   relative L2 below 0.005, equal top-1 IDs and equal greedy output. Check
   the one-token request separately. Reject worker failures and timeouts.
2. Run calibration and independent evaluation separately, rotating order
   across three rounds. Each window has at least 12 warmups and 450 ms
   of warmup, then at least 3.6 s of measurement by default. A complete
   16-token request includes tokenization, one prefill, 15 decode calls,
   input binding, state management, greedy selection, synchronization and
   text output. The single-step window always starts from the same prompt
   history, excluding prefill. Model loading is measured separately.
3. Record macmon JSONL at 100 ms. Discard the first 300 ms and final 100 ms
   of each window. Require at least 10 valid samples to calculate energy.
   If the meter stalls, keep the same series running in one-second increments
   for up to 12 extra seconds. The stopping rule depends only on coverage.
   Each record retains the full durations, wall interval and extension count.
   Re-read the complete log before publishing any plan. A live meter with
   insufficient data fails the audit.
   Multiply mean chip watts by mean request milliseconds in the same round.
   Compute EDP from that round's latency and mJ. Report medians and ranges
   across rounds. P95 uses nearest rank within each round. The measurements
   include system background activity and idle power. Without macmon use
   `qwen_report --allow-no-power`. The plan records a latency fallback.
4. Fit only on seed 71. For 16 outputs, compare prefill plus 15 isolated
   decodes against measured complete requests and apply the stability rules
   of the shared router. Replay verifies the stored choices on a third seed
   (1234). Goals selecting the same executor and shape share a timing series.
   The report distinguishes plan resolution from hot generation.
5. The CLI accepts `--plans` in automatic mode. A plan must match model
   contents, tokenizer, runtime sources, OS, SDK, power supply, package
   versions, thread settings, candidate list, prompt length and requested
   output count. The comparison publishes plans after auditing independent
   measurements. An unknown shape, stale plan or absent calibration selects
   the CPU baseline with an explicit reason. A forced executor failure
   propagates to the caller. Selection precedes model loading and never
   repeats on token launches.

Open `results/index.html` offline. `summary.csv` and `summary.json` have
per-group data. `results.json` records the execution environment, failures,
windows and choices. Per-device JSON files contain every numerical check.
The stage logs and compressed timing arrays are inputs to the report auditor.
Keep these files and the plan directory. Generated model files and the
`assets` directory are unnecessary for offline report replay.

Use the [ASR guide](QWEN3_ASR.md) to evaluate recognition on real speech
separately. A prebuilt quantized speech decoder does not expose Qwen2 logits,
unquantized weights or an equivalent PyTorch MPS execution path.
