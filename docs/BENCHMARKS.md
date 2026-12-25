# Reproduction guide

Run from the [source checkout](../README.md). Use a separate environment for each
dependency group if desired. All model commands read local files only.

## Archive replay

The single-layer replay tool lives in the companion `deepjit-apple` checkout.
Set `DEEPJIT_APPLE` to its root. `VERIFIED` names the original
`reload-energy/verified` directory with JSON, JSONL, plans and summary.csv.
The tool checks three CSV files from that checkout against the digests recorded
for `c5ce05b`. The [saved replay](evidence/audit.json) is sufficient to view the
report without either external input.

```sh
(cd "$DEEPJIT_APPLE" && python -m deepjit_apple.benchmarks.history "$VERIFIED") > audit.json
```

For the separate M5 Max snapshot run `python3 -B -m experiments.audit_m5 "$M5_ZIP" > m5-history.json` with Python 3.11+. The [recorded output](evidence/m5-history.json) fingerprints the exact archive. The replay verifies every file before parsing the tables and power data in memory. It does not import historical scripts or unpack assets. The untracked snapshot describes a different machine, OS and harness.

## Device and multi-layer probes

Use the SDK environment with NumPy and coreai-core. The unmeasured profile also works without these dependencies. Optional psutil supplies an estimate of available memory. For the layers experiment only, build the Core AI backend with `$DEEPJIT_ROOT/csrc/coreai/build.sh "$EXTENSION_DIR"` and set `USE_OS_COREAI=1` before loading the SDK. Use absolute paths.

```sh
python -B -m adaptive_inference profile --cache-dir build/adaptive --output build/inventory.json
python -B -m adaptive_inference profile --cache-dir build/adaptive --output build/inventory-warm.json
python -B -m adaptive_inference profile --benchmark --refresh --rounds 9 \
  --cache-dir build/adaptive --output build/profile.json
PYTHONPATH="$PWD:$DEEPJIT_ROOT:$EXTENSION_DIR" VECLIB_MAXIMUM_THREADS=1 \
  python -B -m experiments.layers --rounds 15 --seed 203 --output build/layers.json
```

Measured profiles, multi-layer comparisons and model benchmarks take an exclusive flock on `/tmp/ane-optimization-benchmark.lock`. Wait time is outside the measurement. Run only the parent commands. Use distinct result files and avoid concurrent device work. The probe checks the first invocation and retains it separately at index zero of each `ns` array. The median excludes that invocation. On the recorded run the native host timer returned values in 1 µs increments. The 1–2 µs BLAS samples have insufficient resolution to rank implementations by effective throughput. SDK and GPU startup do not establish cold system caches.

* Host copy records bytes delivered per nanosecond with two 8 MiB buffers. Caches and repeated buffer reuse affect it. No off-chip bandwidth inference.
* Accelerate SGEMM and simple runtime-compiled Metal matrix kernels use a 64×64×64 workload with dyadic operands. Every element is checked against a scalar product. Metal records source compilation plus pipeline creation, command encoding through submit, host wait and available GPU intervals. The effective rate uses 2MNK and includes the fence. This kernel is a capability probe, not a tuned speed comparison.
* Core AI performs FP32 addition on four values with an ANE preference. Save, model load, function resolution and calls are separate. Each call awaits completion and reads its output. It tests the installation and that exact graph only.
* Multi-layer stacks use independent weights at each depth, causal attention with four heads, pre-norm, QKV and output projections, SwiGLU, residuals and shape [1,64,1,8]. The single graph and repeated calls consume identical FP16 parameters, reuse input bindings, pass intermediate NDArrays directly, and deliver the final array to the host. Both paths use the integrated DeepJIT runtime. Each output must satisfy relative L2 < 0.005 versus the independent FP32 reference. Alternate order within pairs after one excluded pair. The one-layer case is a same-handle control. Compare per-depth distributions, fit latency against depth with an intercept, and report the gap per removed call. Fusion, transfers and compiler choices confound pure launch cost. These short probes do not establish a steady-state energy ranking.

## Offline dense model

Use the existing model environment with PyTorch, Transformers, Tokenizers and Safetensors. No MLX, CUDA or Ascend dependencies are loaded by the adaptive entry point. The small validator creates and removes its own fixture.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s tests -v
python -B -m experiments.validate --output build/boundaries.json
python -B -m adaptive_inference inspect "$SHARED_MODELS" "$HOME/.cache/huggingface/hub"
python -B -m adaptive_inference generate "$LOCAL_HF_QWEN2" '解释一下量子力学' \
  --max-new-tokens 16 --output build/request.json
python -B -m adaptive_inference benchmark "$LOCAL_HF_QWEN2" '解释一下量子力学' \
  --rounds 3 --max-new-tokens 16 --output build/paired.json
```

`LOCAL_HF_QWEN2` must be a complete local dense Qwen2ForCausalLM directory with tokenizer.json and unquantized Safetensors. No remote code. Prompt strings are passed literally through the checkpoint tokenizer. Add the model's required chat template before calling for a chat benchmark. Loading a model and profiling the host are independent.

```python
from adaptive_inference.engine import Engine

with Engine(model=local_path, devices=["cpu"]) as engine:
    engine.warmup("测试")
    for fragment in engine.generate("解释一下量子力学", max_new_tokens=16):
        print(fragment, end="", flush=True)
    stats = engine.report()
```

The current implementation uses an explicit CPU baseline for auto mode, greedy sampling, one page manager per session and online softmax across pages. Explicit GPU selects torch MPS where available. Whole-model ANE and combined devices fail with diagnostics. Set `jit=True` or `--jit` only for the experimental FP32 CPU decode specialization. TorchScript is used for tiny page graphs. The loaded weights stay outside these graphs. Use `session.forward` with uniform-length, unpadded batches for lower-level tests. The memory budget covers parameters and KV storage across active sessions of one engine. Runtime allocations, activations, compilation scratch and other engines consume additional memory. Close a low-level session to release its pages immediately. Leave headroom.

The paired command shares one model across HF eager with its own KV and the explicit paged path. It runs the same token IDs, EOS rule, precision and greedy selection in alternating order. First token includes session setup. Model load and prompt tokenization are separate. One warmup pair is retained and excluded. Decode throughput excludes token one. Percentiles use nearest ranks on pooled token gaps. Timings stop at host-visible token IDs, excluding text rendering. Peak RSS is process-wide. Token mismatch rejects the result. A matching greedy stream is weaker than per-layer numerical verification. [Boundary evidence](evidence/boundaries.json) uses full recomputation, FP32 tolerances, per-layer K/V and attention, final hidden output, logits and top five. None of the synthetic outputs are a DeepSeek benchmark.

## Offline report

```sh
python3 -B -m experiments.report --out build/adaptive/report
```

Open `build/adaptive/report/index.html`. The default view reads the checked-in M4 replay, inventory, synchronized probes, multi-layer comparison, synthetic boundary evidence and separate M5 snapshot. Run `python3 -B -m experiments.check_evidence` to validate the saved M4 timing arithmetic, sample counts, error gates and fitted coefficients offline. Each historical group is filtered independently. The CSV beside the HTML contains just the evaluation medians. Optional arguments `--profile build/profile.json`, `--layers build/layers.json` and `--request build/request.json` add new measurements. Supply files from the same machine. A request adds steps.csv and trace.json for Perfetto or Chrome Trace, using monotonic host times and clipping the selection of compiler jobs to those overlapping the request. The compiler lane is shared across sessions. The report embeds the supplied JSON, including generated token IDs. Keep private request data local.
