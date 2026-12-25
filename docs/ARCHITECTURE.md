# Adaptive Inference on Apple silicon

This standalone project grew out of the DeepJIT fork. [Progress](PROGRESS.md)
distinguishes executable paths from proposals. [Hardware](HARDWARE.md)
describes the probe contract and [benchmarks](BENCHMARKS.md) covers reproduction.

## Integration boundaries

* [Engine](../adaptive_inference/engine.py) loads one local model per instance.
  CPU and MPS use PyTorch with paged attention and an optional CPU graph pool.
  Inventory, the command parser and the original report need only Python.
* [CoreSession](../adaptive_inference/coreai_session.py) keeps a native explicit
  K/V tensor for one caller. A single graph has prefill and decode functions.
  The graph cache and bounded model pool are independent of request state.
  The session reserves space for both KV buffers before any launch.
* [Qwen3-ASR](QWEN3_ASR.md) checks an existing Core AI export against
  an application-provided inventory digest. A separate speech frontend builds
  log-Mel frames, combines audio embeddings with prompt embeddings and decodes
  the fused token outputs. Each request gets fresh descriptor-backed native
  state. The speech path shares the loader and benchmark protocol with Qwen2.
  Their weights, cache layouts, reference checks and plans are incompatible.
* [Request planning](../adaptive_inference/planning.py) uses the Apple router
  to choose a validated execution path once, before state allocation. A missing
  or incompatible plan selects CPU. A forced route cannot silently change to
  another executor. Device preference alone cannot identify physical placement.
* The [profiler](../adaptive_inference/hardware.py) launches isolated probes.
  The [multi-layer comparison](../experiments/layers.py) and [Qwen2 comparison](QWEN2.md)
  share the standalone graph runtime and a system-wide benchmark lock.
  A historical [audit](evidence/audit.json) remains read-only report input.

## Proposed extensions

1. **Inventory** discovers local models and toolchains without loading weights. Resolve architecture, revision, quantization, tokenizer, shards and memory headroom before selecting. A dense R1 Qwen distill and a routed DeepSeek model need different frontends. Do not fetch missing files or execute remote model code.
2. **Registry** records observed devices, compiled workloads and correctness by operator, shape, dtype, layout and backend. Keep requested preference, planned device and verified execution separate. Missing evidence is unknown. A profile identifies the environment. Live free memory, thermal state and load are sampled at use time.
3. **Frontend and IR** identify input, constant, intermediate, output and mutable state edges, dimension ranges, dtype, layout, lifetime, cost and legal lowerings. Propagate shapes, eliminate dead pure nodes, fold constants, fuse only numerically qualified patterns, partition at supported boundaries. No mutation reordering. Keep a generic reference for every optimized path.
4. **Backends** expose probe, supports, compile, compile_async, specialize, load, execute, synchronize, benchmark and release as appropriate. Reject unsupported operations explicitly. CPU Accelerate and Metal runtime libraries operate on kernels. MLX can transform functions. Core AI and Core ML accept programs or models. Their device preferences are constraints or hints as documented per API. A completion boundary includes host-visible output when the next stage consumes it.
5. **Session** owns KV, positions, generated tokens and pending writes. Share immutable weights only. Track prefill width, incoming width, used KV, allocated KV, visible prefix and static graph capacity independently. Decode one new token. Commit writes only after completion. Invalidate ambiguous partial writes. Two concurrent requests have disjoint states.
6. **Capacity routing** derives a feasible set from model geometry, memory budget and measured compilation and decode times. Start the next compile when estimated time to capacity falls below its lead time. Pin the current plan through completion. At each token boundary use a verified ready plan covering all keys, otherwise use a generic implementation. Reject an unaffordable append before mutation. Keep the same global RoPE positions and causal mask across switches. Explicit KV permits reuse. Opaque native state stays pinned unless export/import is tested.
7. **Cache** separates hardware evidence, code/graph artifacts, loaded handles and request state. Key code by normalized IR and model architecture, embedded weight fingerprint, device/profile, backend, shapes and ranges, dtype, layout, quantization, toolchain/OS/framework and effective options. Bound resident graphs and pending jobs. Publish verified data atomically. Never deserialize executable Python from profile data.
8. **Scheduling** filters measured candidates by validity and requested devices before comparing end-to-end costs. Include loading, amortized compile, binding, transfer, synchronization, contention and state movement. Use paired calibration, independent evaluation and hysteresis. Missing power disqualifies energy claims. Preserve the option of a single device. For KV blocks merge local max, exponential sum and weighted value under the running maximum. For experts preserve top-k, weights and shared-expert semantics.
9. **Reporting** retains raw inputs to every statistic, errors and fallback reasons, identifies estimated fields, and exports JSON first. Later CSV, traces and offline HTML derive from the same events. No telemetry implies no attribution.

## Public API checks

Reviewed 2026-12-24 against the installed SDK. [Metal device](https://developer.apple.com/documentation/metal/mtldevice) creates source libraries and pipelines. [Command completion](https://developer.apple.com/documentation/metal/mtlcommandbuffer/waituntilcompleted%28%29) is a host fence. [Accelerate BLAS](https://developer.apple.com/documentation/accelerate/blas) provides GEMM. [Core ML enumeration](https://developer.apple.com/documentation/coreml/mlcomputedevice) and [plan preference](https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n/deviceusage/preferred) give different evidence. [Core AI specialization](https://developer.apple.com/documentation/coreai/specializationoptions/preferredcomputeunitkind) can vary by fused pattern. Check the installed Python facade against [the runtime tutorial](https://apple.github.io/coreai-torch/main/coreai-core/tutorials/run-an-aimodel.html). Do not depend on underscored compiler imports, the example's private state annotation, system cache paths or privileged telemetry. [MLX compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html) can retrace on shape changes. Shapeless mode requires auditing shape-dependent control flow. [MLX-LM](https://github.com/ml-explore/mlx-lm) supplies streaming and prompt caches. A rotating cache changes history semantics and is excluded from full-context comparisons.
