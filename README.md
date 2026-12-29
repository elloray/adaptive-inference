<div align="center">

# Adaptive Inference

**Zero-dependency native Swift heterogeneous inference engine for Apple Silicon — Mac, iPhone 18 Pro+, and iPad.**

[Swift Package (`AdaptiveInference`)](#option-1-embed-the-swift-package-ios-27--ipados-27--macos-27) · [macOS CLI (`adaptive-inference`)](#option-2-run-the-macos-cli) · [iOS 27 Benchmark App](Apps/MobileBenchmarkApp/README.md)

**English** · [简体中文](README.zh-CN.md)

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb.svg" alt="License: MIT" height="20" /></a>
  <a href="Package.swift"><img src="https://img.shields.io/badge/Swift-6.2%2B-ea580c.svg" alt="Swift 6.2+" height="20" /></a>
  <a href="Package.swift"><img src="https://img.shields.io/badge/macOS-27%2B-111827.svg" alt="macOS 27+" height="20" /></a>
  <a href="Package.swift"><img src="https://img.shields.io/badge/iOS%20%2F%20iPadOS-27%2B-0284c7.svg" alt="iOS / iPadOS 27+" height="20" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Backends-Metal%204%20MPP%20%2B%20ANE%20%2B%20AMX-7c3aed.svg" alt="Backends: Metal 4 MPP + ANE + AMX" height="20" /></a>
  <a href="#benchmarks--validation"><img src="https://img.shields.io/badge/Tests-347%20passed-16a34a.svg" alt="Tests: 347 passed" height="20" /></a>
</p>

[Why Adaptive](#why-adaptive) · [Quick Start](#quick-start) · [Supported Workloads](#supported-workloads) · [Benchmarks & Validation](#benchmarks--validation) · [Architecture](#architecture) · [Documentation](#documentation)

</div>

---

## Why Adaptive

Running local models on Apple Silicon usually forces a hard-coded choice: pin everything to GPU and risk battery drain, thermal throttling, or 120Hz ProMotion frame drops; or pin everything to CPU / ANE and give up peak decode bandwidth or dynamic shapes. Desktop-first LLM runtimes also inflate FP32 weight copies and ignore iOS jetsam limits and background Metal restrictions.

**Adaptive Inference** unifies Core AI, Core ML (Neural Engine), Metal 4 `MetalPerformancePrimitives` (GPU & GPU Neural Accelerators), Accelerate AMX, and an evidence-backed scheduler into a **single zero-dependency native Swift package** — give it a supported model and a goal (`.performance`, `.energy`, or `.balanced`), supply ordinary inputs, and receive both the output and an auditable `Receipt`.

- **Zero external runtime dependencies** — Calls macOS 27 and iOS/iPadOS 27 system frameworks directly. No Python, PyTorch, DeepJIT, external Swift packages, or background daemon.
- **Single-command-buffer GPU-resident LLMs** — `CompactDenseDecoder` loads zero-copy `mmap` FP16 or streamed Q8/Q4 weights without FP32 heap bloat and runs all transformer layers (RMSNorm, head-RMSNorm, RoPE, FP16/INT8 GPU KV with `O(1)` rollback, Split-K FlashDecoding, SwiGLU, residuals) plus `lm_head` parallel argmax in **one `MTLCommandBuffer` per step** (**5.8×** faster release decode vs. CPU-sync on Apple M4; **72.3 GB/s** Q8 and **35.7 GB/s** Q4 GEMV).
- **True ANE + GPU heterogeneous execution** — Combines `O(N * D^2)` DP coarse graph placement (`dpCoarsePlacement`), bucketed Core ML / Core AI ANE prompt prefill (`ANEBucketedPrefill` / `CoreAITextPrefill`) handing off KV state to GPU-resident decode, and ANE-draft / GPU-target speculative decoding (`HeterogeneousSpeculativeDecoder`).
- **Engineered for iPhone 18 Pro+ (A20 Pro) & iPadOS 27** — `MobileRuntime` coordinates `SiliconCapabilities` (12 GB WMCM, GPU Neural Accelerators, Dual 32-core ANE), `ThermalTier`, 120Hz ProMotion `GPUContentionMonitor`, foreground/background Metal gating (`ExecutionLifecycle`), crash quarantine (`CrashSentinel`), 0 ms cold start via `PrebakedPlanRegistry`, and overnight charging `BGProcessingTask` calibration.
- **Evidence-backed & private by construction** — Route choices are backed by paired local measurements or explicit analytical cold-start forecasts. Model interpretation stays in the importer; the planner never sees user text, expected outputs, or file names, and never records user requests without explicit application opt-in.

| | Static Single-Backend Runners | Desktop-First LLM Runtimes | **Adaptive Inference** |
| :--- | :--- | :--- | :--- |
| **Dependencies** | Python / C++ / daemon stacks | Custom C++ runtimes & glue | **Zero-dependency native Swift** on Apple system frameworks |
| **Memory & Weights** | Full-precision copies or fixed formats | Eager host buffers ignore iOS jetsam | **Zero-copy `mmap` FP16 + streamed Q4/Q8** + `MTLHeap` pool + FP16/INT8 GPU KV |
| **Heterogeneous Routing** | Manually pinned CPU / GPU / ANE | GPU-only decode loops | **DP graph cuts + ANE prefill / GPU decode + ANE draft / GPU verify** |
| **Mobile Thermal & UI** | Unaware of ProMotion or backgrounding | Drops frames or crashes on background GPU | **`ThermalTier` + 120Hz `GPUContentionMonitor` + `ExecutionLifecycle` + `CrashSentinel`** |

---

## Quick Start

Adaptive Inference can be used in **three ways** sharing the same Swift core, scheduler, and plan format:

| Mode | Best For | Requirements |
| :--- | :--- | :--- |
| **1. Swift Package SDK** (`AdaptiveInference`) | Embedding directly in iOS 27 (iPhone 18 Pro+), iPadOS 27, or macOS 27 apps | Swift 6.2+, macOS 27 / iOS 27 SDK |
| **2. macOS CLI** (`adaptive-inference`) | Profiling, inspecting, estimating, benchmarking, calibrating, and running models locally | Apple Silicon Mac, macOS 27+ |
| **3. iOS 27 Benchmark App** ([`Apps/MobileBenchmarkApp`](Apps/MobileBenchmarkApp/README.md)) | On-device A20 Pro / iPad throughput, thermal, 120Hz contention profiling & `SiliconPriors` calibration | Xcode 27+, iPhone 18 Pro+ or M-series iPad |

---

### Option 1: Embed the Swift Package (iOS 27 / iPadOS 27 / macOS 27)

Add the package to `Package.swift` (or link it directly in Xcode):

```swift
dependencies: [
    .package(url: "https://github.com/elloray/adaptive-inference.git", branch: "main"),
]
```

#### Compact GPU-Resident LLM on iPhone 18 Pro+ / iPadOS 27

On iOS 27+, `Adaptive.load` defaults to `CompactTextWorkload` (`preferCompactText: true`), loading Q4/Q8/zero-copy `mmap` FP16 weights without FP32 inflation and executing single-command-buffer GPU-resident decode:

```swift
import AdaptiveInference

// Call once at app startup (lifecycle Metal gate, BGProcessingTask, calibrated priors)
_ = MobileRuntime.shared.bootstrap()

let model = try await Adaptive.load(
    model: modelURL,
    goal: .energy,
    options: .init(preferCompactText: true, compactWeightMode: .quantizedQ4())
)
let result = try await model.generate(Prompt(promptTokens, maximum: 64))
print(result.output.text)
print(result.receipt.decision.route, result.receipt.decision.reason)
```

#### Speech, Tensor Graphs & Streaming Sessions

```swift
import AdaptiveInference
import Foundation

// Speech transcription with per-call goal override
let asr = try await Adaptive.load(model: packageURL, goal: .energy)
let transcript = try await asr.transcribe(Waveform(url: wavURL))
let fast = try await asr.transcribe(Waveform(url: wavURL), goal: .performance)
print(transcript.output.text, fast.receipt.decision.route)

// Named tensor calls & stateful streams (Core ML, Core AI, ONNX, editable packages)
let graph = try await Adaptive.load(model: onnxOrCoreMLURL, goal: .performance)
let output = try await graph.call(inputs)          // [String: NDArray]
let stream = try graph.stream()                    // prefill / decode / reset
```

<details>
<summary>Advanced: ANE + GPU Heterogeneous Prefill &amp; Speculative Decoding</summary>

Pair bucketed Core ML / Core AI ANE prompt prefill (`ANEBucketedPrefill` or `CoreAITextPrefill`) with single-command-buffer Metal 4 GPU decode, or run ANE-draft / GPU-target speculative decoding with `O(1)` GPU KV rollback:

```swift
import AdaptiveInference

// 1) Heterogeneous phase execution: Dual ANE Prefill -> KV Handoff -> Metal 4 GPU Decode
let dense = try DenseDecoder(at: modelURL)
let compact = try DenseDecoder.openCompact(at: modelURL, mode: .mappedFP16)
let anePrefill = ANEBucketedPrefill(decoder: dense, buckets: .canonical)
let engine = HeterogeneousLLMEngine(compact: compact, anePrefill: anePrefill)
let gen = try await engine.generate(Prompt(promptTokens, maximum: 64), goal: .energy)
print(gen.prefillBackend, "->", gen.decodeBackend, String(format: "%.1f tok/s", gen.decodeTokensPerSecond))

// 2) Compact speculative decoding (or pair a Core AI `.ane` TextProgram draft via makeANESpeculativeDecoder)
let draft = try DenseDecoder.openCompact(at: draftURL, mode: .quantizedQ4())
let spec = try CompactDenseDecoder.makeSpeculativeDecoder(draft: draft, target: compact, kvPrecision: .float16)
let specOut = try await spec.generate(prompt: promptTokens, maximumTokens: 64)
print("Accepted:", specOut.acceptanceRate, "Tokens/target call:", specOut.tokensPerTargetStep)
```

</details>

---

### Option 2: Run the macOS CLI

Build the release CLI, run the on-device Metal 4 & compact LLM benchmark, inspect models, and execute generations or transcriptions:

```sh
swift build -c release --product adaptive-inference
BIN="$(swift build -c release --show-bin-path)/adaptive-inference"

# Hardware profile & Metal 4 / GEMV / compact LLM benchmark
"$BIN" profile
"$BIN" benchmark --mode q4 --kv f16 --prompt-len 32 --decode-steps 24
"$BIN" benchmark --model "$MODEL" --mode q4 --kv f16 --install-priors --save report.json

# Inspect, estimate graph placement, calibrate, generate & transcribe
"$BIN" inspect "$MODEL"
"$BIN" estimate "$MODEL" --rows 128 --uses 8
"$BIN" generate "$MODEL" "Summarize on-device inference:" --compact q4 --max 32
"$BIN" calibrate "$MODEL" samples.json --save plan.json
"$BIN" transcribe "$MODEL" "$WAV" --goal energy --plan plan.json --private --report receipt.json
```

<details>
<summary>How route selection, qualification, privacy &amp; calibration work</summary>

1. **Load & lookup** — Verifies package integrity (`--digest` checks an external SHA-256 trust pin; nothing is ever downloaded by the library), inspects hardware and available operators, and looks up a matching plan keyed by model, implementation revision, hardware, OS build, power conditions, and route definitions (or power-decoupled plans / `PrebakedPlanRegistry` under `.mobileAdaptive`).
2. **Paired qualification gate** — On each call, classifies the input without reading future results. A measured choice requires a complete, qualified set of paired measurements; close results keep the baseline unless both latency and energy improve in every round and their paired product clears the noise margin.
3. **Goals & receipts** — `.performance` minimizes mean latency, `.energy` minimizes chip energy per request, and `.balanced` minimizes per-round `latency × energy`. With an energy plan, `measuredGoal` is `.energy`; with only latency evidence, `.performance`; with no plan, `nil` (analytical cold-start placement never populates metered timing or energy fields).
4. **Dynamic adaptation & state handoff** — Responds to thermal transitions, memory pressure, admission failures, 120Hz UI GPU contention, and sustained regressions. Eligible editable streams and Core AI sessions can migrate state between completed steps after a round-trip comparison. Compatible causal models support [prefix scheduling](docs/API.md#pipelining-causal-producers).
5. **Cold start & learning controls** — Bundled samples calibrate once on first dynamic load (use `learning: .disabled` for deadline-sensitive loads, or schedule overnight charging calibration via `MobileRuntime.shared.enqueueOvernightCalibration(...)`). Eligible Core AI functions can derive [safe integer inputs](docs/STREAMING.md#providing-safe-input-domains) from public signatures without replaying application data. Recording real requests requires explicit application opt-in; the CLI never records user requests.
6. **Privacy & CLI flags** — `--private` suppresses text/tensor output while keeping timing, shape, route, and machine class in receipts. `--token-fingerprint` is an explicit opt-in for public fixture comparisons. `ADAPTIVE_PLAN_DIRECTORY` overrides the plan directory for CLI runs only.
7. **Speech plan compatibility** — Native speech calibration verifies both encoder values consumed by the decoder and the complete generated token sequence; recalibrate after upgrading from legacy token-only plans.

</details>

---

### Option 3: iOS 27 Benchmark App (iPhone 18 Pro+ & iPad)

Open [`Apps/MobileBenchmarkApp`](Apps/MobileBenchmarkApp/README.md) in Xcode 27+, link the local `Adaptive` package, and run on physical hardware to measure Metal 4 MPP TFLOPS, Q4/Q8 GEMV bandwidth, 120Hz ProMotion contention, live `os_proc_available_memory()` headroom, and end-to-end 3B–8B Safetensors LLM performance — then export `DeviceBenchmarkReport` JSON or persist calibrated `SiliconPriors` with one tap.

---

## Supported Workloads

| Input | Public Operation | Scheduling Boundary |
| :--- | :--- | :--- |
| [Dense Qwen2, Qwen3, Llama or Mistral](docs/API.md#text) | `generate(Prompt)`, `Adaptive.load(..., preferCompactText: true)`, `DenseDecoder.openCompact(at:mode:)` | Single-CB GPU-resident `CompactDenseDecoder` (zero-copy `mmap` FP16 / Q8 / Q4, FP16/INT8 GPU KV with `O(1)` rollback, Split-K FlashDecoding, GPU `lm_head` argmax), `CompactTextWorkload` (default on iOS 27), bucketed ANE prefill + GPU decode (`HeterogeneousLLMEngine`), and speculative decoding |
| [Core ML spec, package or compiled model](docs/STREAMING.md#core-ml-models) | `call(FunctionInput("main", tensors))`, `coreMLSession()` | Default function with array features, system-owned `MLState`, and whole-model compute-unit choices |
| [Core AI export directory](docs/COREAI-INFERENCE.md#model-export-directories) | `Adaptive.load(model: url)`, optional `coreAIComponent: .embedding` | Tensor calls on the selected component with manifest-bound metadata |
| Stateless `.aimodel` | `call(FunctionInput)` | Function and shape, optional discovery of equivalent chains, Core AI preferences |
| Graph family directory | `call(FunctionInput)` | Dynamic reference, static functions, registered whole graphs, and compatible pipelines |
| [Stateful Core AI program](docs/STREAMING.md#opaque-core-ai-assets) | `stream()`, `nativeSession()`, `sequenceSession()`, `call(.recurrent(prefill:decode:))` | Qualify a whole sequence or a compatible change of program between completed interactive steps |
| [ONNX subset, editable JSON & graph Safetensors](docs/EDITABLE.md) | `call(FunctionInput)`, [`session()`](docs/STREAMING.md) | Typed Swift graph, inferred KV/recurrent state, DP coarse cuts, generated CPU / Metal / MPSGraph / Core ML candidates |
| [Encoder-decoder package](docs/ENCODER-DECODER.md) | `call(.encoderDecoder(source:prompt:continuation:))`, `stream()` | Joint placement of encoding, prefill, and continuation with prefix or retained cross-attention memory |
| [Shared & routed MoE experts](docs/MOE.md) | `.mixture` in `TensorProgram` or `moe` in editable manifest | CPU, all-GPU, or concurrent Core ML shared experts + Metal routed experts |
| Swift `TensorProgram` or `TensorGraph` | `Adaptive.load(model: program)` or `Engine.run(Matrix)` | Region search, `O(N * D^2)` DP coarse placement, plus optional prebuilt Core AI variants |
| Supported quantized Qwen3-ASR export | `transcribe(Waveform)` | Accelerate features, joint encoder/decoder preferences, prefill strategy, one state owner per utterance |
| Custom model | `Workload` and `Engine.run` | Application-defined operations sharing the common qualification and scheduling protocol |

> Adaptive inspects exposed function signatures and declared data dependencies. It cannot recover private operators from opaque compiled programs; a new weights-only architecture requires an importer. For graph workloads, a split must beat both the reference and the lowest-cost feasible intact graph ([when to split a graph](docs/API.md#when-to-split-a-graph)).

---

## Benchmarks & Validation

### Measured on Apple M4 (macOS 27.3 & iOS 27.3 SDK)

Measured locally via `adaptive-inference benchmark --mode q4 --kv f16 --prompt-len 32 --decode-steps 24` and verified across the full test and cross-compilation suite:

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **Metal 4 MPP FP16 GEMM** (`1024³`) | **1.59 TFLOPS** | Native MSL 4.0 `mpp::tensor_ops::matmul2d` (`metal4MPPAvailable = true`, M4 without GPU NA) |
| **Sustained Q8 SIMD GEMV** (`4096²`) | **72.3 GB/s** | 128-bit coalesced loads + power-of-2 group shift (**3.6×** over scalar kernel) |
| **Sustained Q4 SIMD GEMV** (`4096²`) | **35.7 GB/s** | 128-bit coalesced `uchar4` unpack + 1-cycle shift (**3.5×** over scalar kernel) |
| **Split-K FlashDecoding** (`512+` ctx) | **0.38 ms** | Parallel threadgroup KV partitioning + exact FP32 online softmax merge |
| **Single-CB GPU-Resident Decode** (8L Q4) | **801.4 tok/s** (**5.8×** vs. CPU-sync) | Release build: `1` `MTLCommandBuffer` / step across all layers + argmax, `exactTokenMatch = true` |
| **Test Suite & iOS 27 Build** | **347 / 347 passed** | Zero warnings / zero errors across macOS release CLI, iOS 27.3 SDK library & `MobileBenchmarkApp` |

<sub>These Apple M4 checks validate numerical correctness, single-command-buffer GPU execution, Metal 4 MPP compilation, Core ML `.ane` `ANEBucketedPrefill` handoff, and iOS 27.3 SDK compilation. Physical iPhone 18 Pro+ (A20 Pro) GPU Neural Accelerator, Dual 32-core ANE, battery, thermal, and 3B–8B model numbers require on-device profiling via [`Apps/MobileBenchmarkApp`](Apps/MobileBenchmarkApp/README.md) or `adaptive-inference benchmark --model MODEL --install-priors`. Long-context Q4 prefill currently dispatches multi-row SIMD GEMV (FP16 prefill uses Metal 4 MPP `matmul2d`, leaving fused W4A16 MPP prefill GEMM as future work).</sub>

<details>
<summary>Built-in Apple Silicon Roofline &amp; Power Priors (<code>SiliconPriors</code>)</summary>

Used strictly for analytical cold-start ranking and `O(N * D^2)` DP coarse cuts (never reported as metered energy), and automatically overridden when real on-device calibration is saved via `SiliconPriors.saveCalibrated(...)` or `adaptive-inference benchmark --install-priors`:

| Profile | GPU Tier | ANE Tier | Memory / BW Prior | Default Thermal / Adaptation Policy |
| :--- | :--- | :--- | :--- | :--- |
| **iPhone 18 Pro+ (A20 Pro)** | 7-core Metal 4 + GPU NA (Apple11) | Dual 16-core = 32-core ANE | 12 GB WMCM / ~115 GB/s | `.mobileAdaptive` + `.mobileMicroProbe` |
| **iPad Pro (M5+)** | 10-core Metal 4 + GPU NA (Apple10+) | 16-core ANE | Unified / ~150 GB/s | `.mobileAdaptive` + `.mobileMicroProbe` |
| **Apple M4 Baseline** | 10-core Metal 4 (Apple9) | 16-core ANE | Unified / ~120 GB/s | `.strictDesktop` (macOS) / `.mobileAdaptive` (iPad) |

</details>

---

## Architecture

```mermaid
flowchart LR
    In["Model Importers\n(Safetensors / Core ML / Core AI / ONNX)"] --> Plan["Adaptive Scheduler\n& O(N·D²) DP Planner"]
    Mobile["MobileRuntime\n(Lifecycle · Thermal · 120Hz · CrashSentinel)"] --> Plan
    Plan --> GPU["Metal 4 MPP & Compact GPU\n(Single-CB Decode · Split-K · Q4/Q8)"]
    Plan --> ANE["Core ML / Core AI ANE\n(ShapeBucket Prefill · Draft · Regions)"]
    Plan --> CPU["Accelerate AMX\n(cblas_sgemm · Fallback)"]
    GPU --> Out["Output + Auditable Receipt"]
    ANE --> Out
    CPU --> Out
```

- **Importers & Semantic IR** — Normalizes HuggingFace Safetensors (`DenseDecoder` / `CompactDenseDecoder`), ONNX subsets, editable packages, Core ML, Core AI `.aimodel`, encoder-decoder pairs, and MoE graphs into a shared semantic boundary without leaking model details into the scheduler.
- **Adaptive Scheduler, DP Placement & Calibration** — Combines paired measurement screening, `O(N * D^2)` Roofline DP cuts (`Dataflow.dpOptimalPlacement` / `TensorGraph.dpCoarsePlacement`), power-decoupled plans, `PrebakedPlanRegistry`, and `BackgroundCalibrationCoordinator` (`BGProcessingTask`).
- **Metal 4 MPP, Compact GPU Runtime & ANE Bridge** — Pairs `Metal4MPPExecutor` (`mpp::tensor_ops::matmul2d` + vectorized Q4/Q8/FP16 GEMV), `CompactGPUPipeline` (single-CB GPU-resident layers + FP16/INT8 GPU KV + `MetalLanguageHead` argmax), `MetalBufferPool` (`MTLHeap`), refcounted `MTLResidencySet`, and `ANEBucketedPrefill` / `CoreAIZeroCopyBridge`.
- **Mobile Lifecycle & Crash Resilience** — `ExecutionLifecycle` gates foreground/background Metal submissions, drains in-flight GPU work via `beginBackgroundTask`, and triggers memory-warning cache eviction; `CrashSentinel` quarantines failed ANE/Metal/Core ML compiles across launches; `GPUContentionMonitor` detects 120Hz ProMotion contention from `MTLCommandBuffer` timestamps.

---

## Documentation

| Document | Language | Covers |
| :--- | :--- | :--- |
| [API Guide](docs/API.md) | English | Public operations, decision receipts, graph splitting, energy meters, caching & concurrency contracts |
| [Streaming & Stateful Models](docs/STREAMING.md) | English | Core ML, opaque Core AI sessions, editable streams, safe input domains & step-boundary migration |
| [Editable Graphs & ONNX](docs/EDITABLE.md) | English | Supported ONNX operators, fixed NCHW images, analytical cold-start placement & custom graphs |
| [Core AI Inference](docs/COREAI-INFERENCE.md) | English | `.aimodel` export directories, component selection, inferred feedback & native shapes |
| [Encoder-Decoder Models](docs/ENCODER-DECODER.md) | English | Joint encoder/prefill/continuation placement and retained cross-attention memory |
| [Mixture of Experts](docs/MOE.md) | English | Shared and routed experts across CPU, GPU, and concurrent Core ML + Metal |
| [iOS 27 Benchmark App](Apps/MobileBenchmarkApp/README.md) | English | Xcode 27 setup, 120Hz stress profiling, real Safetensors benchmarking & `SiliconPriors` calibration |
| [Migration Guide](docs/MIGRATION.md) | English | Migrating from the earlier Python package (CLI, state ownership, asset reuse & plan compatibility) |
| [Apple Research Notes](docs/APPLE-RESEARCH.zh.md) | zh-CN | Design tradeoffs separating measured results from future work |
| [Capabilities & Limits](docs/CAPABILITIES.zh.md) | zh-CN | Mapping of the 40 research items to Swift implementation and tests |
| [Local Results](docs/RESULTS.zh.md) | zh-CN | Separating accuracy, latency, energy, and negative results |
| [Experiment Guide](experiments/README.md) | English | Independent numerical references, power recording, raw audits & [speech routing](experiments/speech/ROUTING.md) / [placement](experiments/speech/PLACEMENT.md) |

---

## Development & License

```sh
# Run the full macOS test suite (347 tests)
swift test --no-parallel

# Build release CLI
swift build -c release --product adaptive-inference

# Cross-compile AdaptiveInference for iOS 27 / iPadOS 27
xcodebuild -scheme AdaptiveInference -destination 'generic/platform=iOS' build
```

Production entry points live in `Sources/`. The iOS 27 benchmark harness lives in `Apps/MobileBenchmarkApp/`, while `experiments/` and `Tests/` can be omitted from downstream apps. Licensed under the [MIT License](LICENSE).
