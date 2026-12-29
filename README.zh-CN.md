<div align="center">

# Adaptive Inference

**应用选择目标，框架选择设备。**

面向 Apple Silicon 的原生 Swift 端侧推理运行时。

[English](README.md) · [简体中文](README.zh-CN.md) · [API 文档](docs/API.md) · [移动端基准 App](Apps/MobileBenchmarkApp/README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb.svg)](LICENSE)
[![Swift 6.2+](https://img.shields.io/badge/Swift-6.2%2B-ea580c.svg)](Package.swift)
[![Apple platforms](https://img.shields.io/badge/macOS%20%2F%20iOS%20%2F%20iPadOS-27%2B-111827.svg)](Package.swift)

</div>

## 为什么需要 Adaptive？

Apple Silicon 提供了三种模型执行资源：CPU、GPU 和神经网络引擎（ANE）。如何选择，取决于模型、输入、设备，以及应用此刻更看重什么。处理一段长提示词和生成下一个 token，适合的设备可能不同；在设备之间传递数据也有成本。

Adaptive 让应用只需表达目标，将执行方式交给框架决定。它以原生 Swift 直接调用 Apple 系统框架，无外部运行时依赖，不需要 Python 环境或独立推理服务。

```swift
import AdaptiveInference

let model = try await Adaptive.load(model: modelURL, goal: .energy)
let result = try await model.generate(Prompt(promptTokens, maximum: 64))

print(result.output.text)
let decision = result.receipt.decision
print(decision.route, decision.measuredGoal?.rawValue ?? "unmeasured", decision.reason)
```

其中，`modelURL` 指向受支持的本地模型，`promptTokens` 为经过该模型分词的输入。可以保留 `model`，在后续请求中继续使用。同一个入口也支持语音识别与张量推理。

## 它如何工作？

```mermaid
flowchart LR
    A[本地模型 + 输入 + 目标] --> B[Adaptive]
    B --> C[CPU]
    B --> D[GPU]
    B --> E[神经网络引擎]
    C --> F[推理结果 + 决策记录]
    D --> F
    E --> F
```

1. **理解模型。** 根据受支持的模型格式，识别可见的计算结构及可选执行路线。
2. **选择执行方式。** 比较整模型执行与分段协作的成本，将内存、准备和数据传递的开销一并计算。如果切分得不偿失，就保留完整路线。
3. **在设备上持续适应。** 复用本地校准结果，感知持续性能退化和资源压力，并返回实际选路与决策依据。

应用可以选择三种目标：`.performance` 优化平均请求延迟，`.energy` 优化每次请求的实测芯片能耗，`.balanced` 兼顾两者。没有可比能耗数据时，可以依据延迟选路。没有匹配的校准计划时，从参考路线开始，也可测试成本模型推荐的候选路线；预测收益不等同于实测收益。回执中的 `measuredGoal` 表示有实测依据的目标；没有实测依据时为 `nil`。[决策与校准文档](docs/API.md#reading-a-decision)说明了三种情况如何区分。

框架能够让文本生成留在 GPU 上，以减少同步与内存开销——包括 `.aqpack` 零拷贝权重缓存、GPU 自治单 CB 多 token 解码、零草稿后缀投机解码、多序列并发批解码（`CompactBatchSession`）以及带多轮 KV 复用的流式 `ChatSession`——符合条件时也可由 ANE 处理提示词、GPU 完成解码。针对移动端，它提供前后台切换、温度和内存保护机制。这些是已有执行能力，不代表每个模型都会加速或更省电。模型与输入默认在本地处理，记录请求须由应用显式开启。

## 快速开始

需要 Swift 6.2+ 及 macOS 27 / iOS 27 SDK。支持的目标系统为 macOS 27、iOS/iPadOS 27 或更高版本。

### Swift Package

将依赖加入项目，并引用 `AdaptiveInference` 库：

```swift
dependencies: [
    .package(url: "https://github.com/elloray/adaptive-inference.git", branch: "main"),
]
```

对于受支持的稠密语言模型，iOS 默认使用紧凑文本运行时，提供 GPU 驻留生成与回退路线。macOS 可通过 `LoadOptions(preferCompactText: true)` 启用。移动端生命周期初始化和后台校准的配置见[应用接入指南](Apps/MobileBenchmarkApp/README.md)。

### macOS CLI

```sh
git clone https://github.com/elloray/adaptive-inference.git
cd adaptive-inference
swift build -c release --product adaptive-inference
BIN="$(swift build -c release --show-bin-path)/adaptive-inference"

"$BIN" profile
"$BIN" benchmark --mode q4 --kv f16 --prompt-len 32 --decode-steps 24
```

基准测试使用本地生成的小型合成模型，不需要下载模型。也可以检查并运行自己的受支持模型：

```sh
"$BIN" inspect "$MODEL"
"$BIN" generate "$MODEL" "Hello" --goal performance --compact q4 --stream --temp 0.7 --top-p 0.9 --max 64
"$BIN" chat "$MODEL" --compact q4 --kv f16 --temp 0.7 --top-p 0.9 --top-k 40
"$BIN" benchmark --model "$MODEL" --mode q4 --kv f16 --prompt-len 256 --decode-steps 32 --save report.json
```

将 `MODEL` 设置为模型目录即可。在 Swift 中，`ModelHandle` 提供 `generate(_:maxTokens:sampling:)`、`stream(_:maxTokens:sampling:)` 与多轮 `chat(systemPrompt:)`；`CompactDenseDecoder` 提供 `generateSpeculativeLookup(_:maxDraftTokens:)` 与 `generateBatch(prompts:maxTokens:)`。校准、语音转写、流式会话等用法见 [API 文档](docs/API.md)，或执行 `"$BIN" --help`。

### iPhone 与 iPad

[Mobile Benchmark App](Apps/MobileBenchmarkApp/README.md) 是一个双标签 SwiftUI 参考应用（**Live Chat** 支持 `ChatSession` 实时流式对话与 `O(1)` 撤回，**Benchmark** 支持真机测量并导出校准 `SiliconPriors`），面向 iPhone 18 Pro+ 与 M 系列 iPad。目前尚未完成真机验证。

## 支持哪些模型？

| 工作负载 | 入口与格式 |
| --- | --- |
| 语言模型 | `generate` · 受支持的稠密 Qwen2、Qwen3、Llama、Mistral Safetensors 模型包 |
| 语音识别 | `transcribe` · 受支持的 Qwen3-ASR 量化导出模型 |
| 张量推理 | `call` · Core ML、Core AI、受支持的 ONNX 算子及可编辑计算图 |
| 有状态模型 | `stream` · 兼容的 Core ML、Core AI 及可编辑模型会话 |
| 自定义与组合模型 | [编码器-解码器](docs/ENCODER-DECODER.md)、[混合专家模型](docs/MOE.md)及 Swift 自定义工作负载 |

Adaptive 可以优化可见的计算结构和已注册的等价程序，但不能从任意裸权重自动恢复模型架构，也不能打开不透明编译模型的内部算子。完整能力边界见[模型识别](docs/API.md#package-recognition)与[可编辑计算图](docs/EDITABLE.md)。

## 基准与验证

以下数据在空闲 Apple M4（16 GB，macOS 27.3）上使用 Release 构建，在同一份合成 Qwen2 Safetensors 模型文件（`p=256, d=32`，FP16 KV）上与基线 `aaff284` 交替运行 3 轮取中位数实测得到：

| 测试项目（`p=256, d=32`, FP16 KV） | 基线 `aaff284` | 当前版本 | 实测倍率 |
| --- | ---: | ---: | ---: |
| 12L-1024d Q4（290 MB → 81.6 MB）— `.aqpack` 热加载 | 911.6 ms（81.6 MB 堆） | **27.08 ms**（**0 MB 堆**） | **33.7×** |
| 12L-1024d Q4 — GPU Prefill（256 tokens） | 283.91 ms（902 tok/s） | **43.99 ms**（**5,819 tok/s**） | **6.45×** |
| 12L-1024d Q4 — 单流 GPU 自治解码（`32 CB → 2 CB`） | 164.0 tok/s（CPU-sync 52.9） | **511.4 tok/s** | **3.12×**（较 CPU-sync **9.7×**） |
| 12L-1024d Q4 — 自治并发批解码（`B=16` 总吞吐） | 164.0 tok/s | **4,305.8 tok/s** | **26.3×**（较 CPU-sync **81.4×**） |
| 12L-1024d Q8（290 MB → 154 MB）— `.aqpack` 热加载 | 865.0 ms（154 MB 堆） | **38.99 ms**（**0 MB 堆**） | **22.2×** |
| 12L-1024d Q8 — GPU Prefill / 单流自治 / `B=16` | 173.1 ms / 148.1 tok/s | **51.9 ms** / **373.1** / **3,825.9 tok/s** | **3.33×** / **2.52×** / **25.8×** |
| 8L-256d Q4（9.0 MB → 3.0 MB）— Prefill / 单流自治 / `B=16` | 24.65 ms / 524.0 tok/s | **6.18 ms** / **1,698.0** / **19,698.6 tok/s** | **3.99×** / **3.24×** / **37.6×** |
| 内核微基准（Q4 带宽 / FP16 MPP / W4A16-W8A16 GEMM / Split-K 512） | 37.6 GB/s / 1.75 T / — / 0.439 ms | **74.7 GB/s**（纯 GPU `80.7–90.5`）/ **2.27 T** / **1.95–2.52 T** / **0.235 ms** | **1.99×** / **1.30×** / — / **1.79×** |
| macOS 测试 | 347 项通过 | **351 项通过** | 自治解码与后缀投机逐 token 严格一致 |

上述解码基准使用本地生成的合成 Qwen2 模型（`8L-256d` 与 `12L-1024d`），并非下载的真实预训练大模型；它们准确反映同等维度下的稠密算子与显存带宽表现，而零草稿后缀投机解码（`generateSpeculativeLookup`，合成测试中 `1.03×–7.75×/步`）的真实收益取决于输入与输出的 N-Gram 重复度。iOS 27.3 SDK 下的库与 SwiftUI 应用已通过 Swift 6 编译检查；真实 3B–8B 模型吞吐、电池、热态以及 iPhone/iPad 真机 GPU 与 ANE 性能仍待实测。

[历史实测报告](docs/RESULTS.zh.md)也保留了延迟与芯片能耗的对照、被判定数值不正确的候选路线，以及固定路线表现更好的案例。我们仍在验证一个核心问题：自动调度能否稳定胜过已经充分优化的单设备执行方式。

## 深入阅读

| 主题 | 文档 |
| --- | --- |
| 模型加载、优化目标、校准与决策记录 | [API 文档](docs/API.md) |
| 流式会话、状态拥有者与迁移 | [有状态模型](docs/STREAMING.md) |
| 可见计算图与切分决策 | [可编辑图与 ONNX](docs/EDITABLE.md) · [何时切分计算图](docs/API.md#when-to-split-a-graph) |
| 加速硬件与 Core AI 模型包 | [Core AI 推理](docs/COREAI-INFERENCE.md) |
| 专项模型结构 | [编码器-解码器](docs/ENCODER-DECODER.md) · [混合专家](docs/MOE.md) |
| 移动端测量与校准 | [移动端基准 App](Apps/MobileBenchmarkApp/README.md) |
| 研究、证据与复现 | [Apple 研究笔记](docs/APPLE-RESEARCH.zh.md) · [能力与限制](docs/CAPABILITIES.zh.md) · [本地实测](docs/RESULTS.zh.md) · [实验指南](experiments/README.md) |
| 从早期 Python 包迁移 | [迁移指南](docs/MIGRATION.md) |

## 开发

```sh
swift test --no-parallel
swift build -c release --product adaptive-inference
xcodebuild -scheme AdaptiveInference -destination 'generic/platform=iOS' build
```

运行库位于 `Sources/`，`Tests/` 与 `experiments/` 保留验证和研究代码。项目采用 [MIT License](LICENSE)。
