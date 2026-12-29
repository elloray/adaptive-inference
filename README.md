<div align="center">

# Adaptive Inference

**Choose a goal, not a device.**

An on-device inference runtime in native Swift for Apple Silicon.

[English](README.md) · [简体中文](README.zh-CN.md) · [API Guide](docs/API.md) · [Mobile Benchmark App](Apps/MobileBenchmarkApp/README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb.svg)](LICENSE)
[![Swift 6.2+](https://img.shields.io/badge/Swift-6.2%2B-ea580c.svg)](Package.swift)
[![Apple platforms](https://img.shields.io/badge/macOS%20%2F%20iOS%20%2F%20iPadOS-27%2B-111827.svg)](Package.swift)

</div>

## Why Adaptive?

Apple Silicon has three places to run a model: the CPU, GPU, and Neural Engine (ANE). The best choice depends on the model, the input, the device, and what the application needs at that moment. Processing a long prompt can favor a different device than generating the next token. Moving data between devices also has a cost.

Adaptive lets an application express its goal and leaves the execution decision to the runtime. It uses Apple's system frameworks directly, with no external runtime dependencies, Python environment, or separate inference service.

```swift
import AdaptiveInference

let model = try await Adaptive.load(model: modelURL, goal: .energy)
let result = try await model.generate(Prompt(promptTokens, maximum: 64))

print(result.output.text)
let decision = result.receipt.decision
print(decision.route, decision.measuredGoal?.rawValue ?? "unmeasured", decision.reason)
```

Here `modelURL` points to a supported local model, and `promptTokens` contains its tokenized input. Retain the returned model handle across requests. The same entry point also supports speech recognition and tensor models.

## How it works

```mermaid
flowchart LR
    A[Local model + input + goal] --> B[Adaptive]
    B --> C[CPU]
    B --> D[GPU]
    B --> E[Neural Engine]
    C --> F[Output + decision receipt]
    D --> F
    E --> F
```

1. **Understand the model.** Identify the operations and execution alternatives exposed by supported model formats.
2. **Choose how to run it.** Compare feasible whole-model and split execution paths, taking memory, preparation, and transfer costs into account. Retain the simpler path when a split is not worth the cost.
3. **Keep learning from the device.** Reuse local calibration, respond to sustained regressions and resource pressure, and report the selected route and the evidence behind it.

Three goals are available: `.performance` minimizes mean request latency, `.energy` minimizes measured chip energy per request, and `.balanced` considers both. Without comparable energy measurements, Adaptive can use latency evidence instead. Without a matching plan, it starts from a reference path and may test candidates suggested by a cost model; forecasts are not measured savings. The receipt’s `measuredGoal` reports the objective backed by measurements, or `nil` when unmeasured. The [decision and calibration guide](docs/API.md#reading-a-decision) explains how to tell them apart.

The runtime can keep text generation on the GPU to reduce synchronization and memory overhead, or combine eligible ANE prompt processing with GPU decoding. It also provides mobile lifecycle, thermal, and memory safeguards. These are execution capabilities, not promises that every workload will run faster or use less energy. Models and user inputs stay local by default; request recording is opt-in.

## Quick start

Requires Swift 6.2+ and the macOS 27 / iOS 27 SDK. The runtime targets macOS 27 and iOS/iPadOS 27 or later.

### Swift package

Add the package to your project and link the `AdaptiveInference` library:

```swift
dependencies: [
    .package(url: "https://github.com/elloray/adaptive-inference.git", branch: "main"),
]
```

For supported dense language models, iOS defaults to the compact text runtime, which provides GPU-resident generation and fallback routes. Opt in on macOS with `LoadOptions(preferCompactText: true)`. On mobile, see the [app setup guide](Apps/MobileBenchmarkApp/README.md) for lifecycle initialization and background calibration.

### macOS CLI

```sh
git clone https://github.com/elloray/adaptive-inference.git
cd adaptive-inference
swift build -c release --product adaptive-inference
BIN="$(swift build -c release --show-bin-path)/adaptive-inference"

"$BIN" profile
"$BIN" benchmark --mode q4 --kv f16 --prompt-len 32 --decode-steps 24
```

This benchmark runs locally using a small synthetic model, so no model download is required. To inspect or run your own supported local model:

```sh
"$BIN" inspect "$MODEL"
"$BIN" generate "$MODEL" "Hello" --goal performance --compact q4 --max 32
"$BIN" benchmark --model "$MODEL" --save report.json
```

Set `MODEL` to the appropriate model directory. For calibration, transcription, streaming, and advanced options, see the [API guide](docs/API.md) or run `"$BIN" --help`.

### iPhone and iPad

The [Mobile Benchmark App](Apps/MobileBenchmarkApp/README.md) is a SwiftUI reference for profiling real devices and exporting their calibration results. It is intended for iPhone 18 Pro+ and M-series iPads. Physical-device validation is still pending.

## What models can I run?

| Workload | Interface / format |
| --- | --- |
| Language models | `generate` · supported dense Qwen2, Qwen3, Llama, and Mistral Safetensors packages |
| Speech recognition | `transcribe` · supported quantized Qwen3-ASR export |
| Tensor models | `call` · Core ML, Core AI, supported ONNX operators, and editable graphs |
| Stateful models | `stream` · compatible Core ML, Core AI, and editable model sessions |
| Custom or composed models | [Encoder-decoder](docs/ENCODER-DECODER.md), [Mixture of Experts](docs/MOE.md), and Swift-defined workloads |

Adaptive can optimize visible graph structure and registered equivalent programs. It cannot infer arbitrary model architectures from weights alone or inspect private operators in an opaque compiled model. See [model recognition](docs/API.md#package-recognition) and [editable graphs](docs/EDITABLE.md) for the exact boundaries.

## Benchmarks and validation

The current implementation reports the following on an Apple M4, macOS 27.3, in a release build:

| Measurement | Result |
| --- | ---: |
| Decode throughput (synthetic 8-layer Qwen2, width 256, Q4 weights, FP16 KV) | 801.4 tok/s |
| Decode time improvement vs. the same model's CPU-synchronized path | 5.8×, identical generated tokens |
| Effective Q8 / Q4 matrix-vector bandwidth (4096²) | 72.3 / 35.7 GB/s |
| FP16 matrix multiplication (1024³) | 1.59 TFLOPS |
| Attention decode microbenchmark (512+ tokens) | 0.38 ms |
| macOS tests | 347 passed |

The decode benchmark uses a synthetic model with a 32-token prompt and a 24-token generation limit. It is not a throughput claim for a production-size LLM. The iOS 27.3 SDK library and benchmark harness were also compiled; 3B–8B model throughput, battery, thermal behavior, and GPU/ANE performance on physical iPhone and iPad hardware still require measurement.

Earlier [measured experiments](docs/RESULTS.zh.md) include latency and chip-energy comparisons, incorrect candidate routes rejected by validation, and workloads where a fixed route remains preferable. The larger question is whether adaptive execution can consistently beat a well-tuned single-device path. That is still being evaluated.

## Go deeper

| Topic | Reference |
| --- | --- |
| Model loading, goals, calibration, and receipts | [API Guide](docs/API.md) |
| Streaming, state ownership, and migration | [Stateful Models](docs/STREAMING.md) |
| Visible graphs and how splitting decisions are made | [Editable Graphs & ONNX](docs/EDITABLE.md) · [Graph splitting](docs/API.md#when-to-split-a-graph) |
| Accelerators and Core AI packages | [Core AI Inference](docs/COREAI-INFERENCE.md) |
| Specialized architectures | [Encoder-Decoder](docs/ENCODER-DECODER.md) · [Mixture of Experts](docs/MOE.md) |
| Mobile profiling and calibration | [Mobile Benchmark App](Apps/MobileBenchmarkApp/README.md) |
| Research, evidence, and reproduction | [Apple Research Notes](docs/APPLE-RESEARCH.zh.md) · [Capabilities & Limits](docs/CAPABILITIES.zh.md) · [Local Results](docs/RESULTS.zh.md) · [Experiment Guide](experiments/README.md) |
| Migrating from the earlier Python package | [Migration Guide](docs/MIGRATION.md) |

## Development

```sh
swift test --no-parallel
swift build -c release --product adaptive-inference
xcodebuild -scheme AdaptiveInference -destination 'generic/platform=iOS' build
```

The runtime lives in `Sources/`; `Tests/` and `experiments/` contain verification and research code. The project is licensed under the [MIT License](LICENSE).
