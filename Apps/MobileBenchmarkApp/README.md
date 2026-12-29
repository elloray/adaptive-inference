# Adaptive Mobile Benchmark App (iOS 27 / iPadOS 27)

Reference SwiftUI harness for profiling and calibrating `AdaptiveInference` on
physical **iPhone 18 Pro+ (A20 Pro, 12 GB WMCM, GPU Neural Accelerators, Dual 32-core ANE)**
and **M-series iPads**.

## Setup in Xcode 27+

1. Create a new iOS App target in Xcode targeting **iOS 27.0** (Swift 6).
2. Add the local Swift Package at the repository root (`Adaptive`) and link the
   `AdaptiveInference` library product.
3. Replace the generated app entry point with
   [`MobileBenchmarkApp.swift`](MobileBenchmarkApp.swift).
4. In **Info.plist**, add `BGTaskSchedulerPermittedIdentifiers` containing
   `com.adaptive.inference.background-calibration` (for overnight charging
   calibration via `MobileRuntime.shared.bootstrap()`), and optionally enable
   **Increased Memory Limit** (`com.apple.developer.kernel.increased-memory-limit`)
   when benchmarking 4B–8B Safetensors weights on 12 GB devices.

## What it measures & calibrates

- **Metal 4 MPP & memory bandwidth**: FP16 `mpp::tensor_ops::matmul2d` TFLOPS,
  Q4 / Q8 SIMD GEMV effective GB/s, GPU submission overhead, and Split-K
  FlashDecoding latency at 512+ context.
- **End-to-end LLM pipeline**: runs either the built-in 8-layer Qwen2 synthetic
  model or any user-selected HuggingFace Safetensors directory (Qwen2 / Qwen3 /
  Llama / Mistral) in Q4, Q8, or zero-copy `mmap` FP16 with FP16 or INT8 GPU KV,
  comparing single-command-buffer GPU-resident execution against CPU-sync.
- **120Hz ProMotion contention & thermal guard**: optional live 120Hz Canvas
  stress strip + live `ThermalTier`, `os_proc_available_memory()`, Low Power
  Mode, and `GPUContentionMonitor` queue wait telemetry.
- **Closed-loop `SiliconPriors` calibration**: automatically persists calibrated
  priors via `SiliconPriors.saveCalibrated(...)` so `dpCoarsePlacement`,
  `ColdCosts`, `StreamCosts`, and `HeterogeneousPhaseRouter` use real silicon
  measurements on subsequent launches, and exports `DeviceBenchmarkReport` JSON
  via Share Sheet.
