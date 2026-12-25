# Hardware profile and capability matrix

[Recorded inventory](evidence/inventory.json) from the original experiment on 2026-12-24. Values describe a single run. No model name or system build is a scheduling key on its own.

| Component | Observed on this host | Scope |
|---|---|---|
| CPU | arm64, 10 physical and 10 logical, NEON, FP16, BF16, dot product, I8MM sysctls set | Instruction flags alone cannot qualify operators |
| Memory | 17,179,869,184 physical bytes, unified memory, nominal thermal state | Current availability is a psutil estimate. The OS free percentage is reported independently. Pressure category, die temperature and power remain unknown |
| GPU | Metal default Apple M4, applegpu_g16g, Metal 3 support, maximum buffer 9,534,832,640 bytes, recommended working set 12,713,115,648 | Working set is advisory. Native worker tests FP16 or FP32 inputs with FP32 accumulation and output. GPU execution requires a completed command and a checked output |
| Neural Engine | Core ML reports one available ANE device with 16 cores | Core AI preference does not prove execution on ANE. Quantization, state migration, device-only throughput and per-op attribution remain unknown |
| Build | macOS 27.0.1 (26A434), SDK 27.3, Xcode 27.3, clang 21, Swift 6.4.4 | Actual SDK and toolchain probes decide availability. No CUDA or Ascend device validation on this host |
| SDK Python | Existing CPython 3.12.12, coreai-core 1.0.0, NumPy 2.5.5 | Shared read-only environment with a private temporary HOME for new SDK runs. No new dependency installation |
| Model Python | Existing CPython 3.11, torch 2.9.0, transformers 5.12.1, tokenizers 0.22.2, safetensors 0.7.0 | Optional torch extension emits an incompatibility warning and is skipped. CPU eager and TorchScript tests pass. No MLX or mlx-lm found in checked environments |

## Lifetime and failure behavior

`DeviceRegistry.probe` reads system and package versions and compiles a small Objective-C inventory helper on Darwin. The helper is ephemeral. A profile lookup repeats enumeration to detect capability changes. The cache saves repeated measured work. It does not skip hardware discovery. No Python extension is loaded on import.

`HardwareProfiler.profile` separates inventory from each requested benchmark round count, rechecks the full identity and validates the JSON checksum. OS build, kernel, compiler, SDK, framework bundles, installed packages, thread setting, hardware capabilities and source digests participate. A separately versioned Metal driver could not be identified on this system. OS and Metal framework versions are the available invalidation signals. Use `--refresh` after out-of-band changes. Real-time pressure and resource readings are never reused. If an SDK or compiler fails, its diagnostic remains visible and the failed run is excluded from successful cache publication.

The Metal helper omits the device registry identifier. The profiler keeps only approved Metal capabilities before computing the fingerprint, checking the cache or exporting JSON. Older cache entries containing extra Metal fields are ignored and replaced on a successful profile of that mode. Use `--refresh` after swapping devices with identical capabilities.

The three published M4 inventories have been sanitized and their fingerprints recomputed from the retained fields. Probe source digests still describe the original experiment. Timings and numerical results are unchanged.

Measurements use a temporary private directory and publish only small JSON files via a same-directory replacement. Use a trusted cache. Unknown fields do not qualify a plan. The native helper uses public SDK headers, Metal runtime compilation, Accelerate and Core ML enumeration. A failing native worker cannot crash the parent. Core AI is imported in a separate worker. No Instruments recordings, global cache resets, private compiler annotations or elevated system counters are required.
