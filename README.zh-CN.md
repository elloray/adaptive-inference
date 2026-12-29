<div align="center">

# Adaptive Inference

**面向 Apple Silicon 的零依赖原生 Swift 异构推理引擎 —— 覆盖 Mac、iPhone 18 Pro+ 与 iPad。**

[Swift Package（`AdaptiveInference`）](#方式一嵌入-swift-packageios-27--ipados-27--macos-27) · [macOS CLI（`adaptive-inference`）](#方式二运行-macos-cli) · [iOS 27 真机基准 App](Apps/MobileBenchmarkApp/README.md)

[English](README.md) · **简体中文**

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb.svg" alt="License: MIT" height="20" /></a>
  <a href="Package.swift"><img src="https://img.shields.io/badge/Swift-6.2%2B-ea580c.svg" alt="Swift 6.2+" height="20" /></a>
  <a href="Package.swift"><img src="https://img.shields.io/badge/macOS-27%2B-111827.svg" alt="macOS 27+" height="20" /></a>
  <a href="Package.swift"><img src="https://img.shields.io/badge/iOS%20%2F%20iPadOS-27%2B-0284c7.svg" alt="iOS / iPadOS 27+" height="20" /></a>
  <a href="#系统架构"><img src="https://img.shields.io/badge/Backends-Metal%204%20MPP%20%2B%20ANE%20%2B%20AMX-7c3aed.svg" alt="Backends: Metal 4 MPP + ANE + AMX" height="20" /></a>
  <a href="#基准数据与验证"><img src="https://img.shields.io/badge/Tests-347%20passed-16a34a.svg" alt="Tests: 347 passed" height="20" /></a>
</p>

[为什么选 Adaptive](#为什么选-adaptive) · [快速开始](#快速开始) · [支持的工作负载](#支持的工作负载) · [基准数据与验证](#基准数据与验证) · [系统架构](#系统架构) · [文档导航](#文档导航)

</div>

---

## 为什么选 Adaptive

在 Apple Silicon 上运行端侧模型通常意味着硬编码后端：全部绑死 GPU，在移动端容易触发高功耗、热降频或 120Hz ProMotion 掉帧；全部绑死 CPU / ANE，则会牺牲解码带宽或动态序列支持。而偏重桌面端的推理引擎往往将权重全量膨胀为 FP32，缺乏对 iOS Jetsam 内存红线与后台 Metal 提交限制的防护。

**Adaptive Inference** 将 Core AI、Core ML（Neural Engine）、Metal 4 `MetalPerformancePrimitives`（GPU 与 GPU Neural Accelerators）、Accelerate AMX 以及基于实测证据的调度器整合进一个**零外部依赖的原生 Swift Package** —— 只需传入受支持的模型与目标（`.performance`、`.energy` 或 `.balanced`）以及常规输入，即可同时获得推理输出与可审计的决策回执 `Receipt`。

- **零外部运行时依赖** —— 直接调用 macOS 27 与 iOS/iPadOS 27 系统框架，无需 Python、PyTorch、DeepJIT、第三方 Swift 依赖或后台守护进程。
- **单 Command Buffer 全 GPU 驻留 LLM 引擎** —— `CompactDenseDecoder` 支持零拷贝 `mmap` FP16 与流式 Q8/Q4 权重加载（零 FP32 堆膨胀），将整模型所有层（RMSNorm、Head-RMSNorm、RoPE、支持 `O(1)` 回滚的 FP16/INT8 GPU KV、Split-K FlashDecoding、SwiGLU、残差）与 `lm_head` 并行 argmax 合并在**单步 1 个 `MTLCommandBuffer`** 内执行（Apple M4 实测 release 解码相对 CPU-sync 提速 **5.8×**，Q8/Q4 GEMV 持续带宽达 **72.3 / 35.7 GB/s**）。
- **真正的 ANE + GPU 异构协同** —— 集成 `O(N * D^2)` 动态规划粗粒度图切分（`dpCoarsePlacement`）、基于规范 `ShapeBucket` 分桶的 Core ML / Core AI ANE Prefill（`ANEBucketedPrefill` / `CoreAITextPrefill`）向 GPU Decode 交接 KV，以及 ANE Draft + GPU Target 投机解码（`HeterogeneousSpeculativeDecoder`）。
- **专为 iPhone 18 Pro+（A20 Pro）与 iPadOS 27 打造** —— `MobileRuntime` 统一协调 `SiliconCapabilities`（12GB WMCM、GPU Neural Accelerators、双 16 核 = 32 核 ANE）、`ThermalTier` 热态分级、120Hz `GPUContentionMonitor`、前后台 Metal 门控与排空（`ExecutionLifecycle`）、崩溃隔离（`CrashSentinel`）、`PrebakedPlanRegistry` 0 ms 冷启动及夜间充电 `BGProcessingTask` 校准。
- **基于证据、默认隐私安全** —— 路由决策依赖配对实测或显式冷启动分析模型；模型语义解析隔离在 importer 内部，调度器从不读取用户文本、期望输出或文件名，且未经应用显式开启绝不记录真实请求。

| | 静态单后端推理器 | 桌面优先的 LLM 运行时 | **Adaptive Inference** |
| :--- | :--- | :--- | :--- |
| **部署依赖** | Python / C++ / 常驻服务栈 | 独立 C++ 引擎与胶水层 | **零外部依赖原生 Swift**，直连 Apple 系统框架 |
| **内存与权重** | 全精度拷贝或固定格式 | 忽略 iOS Jetsam 与后台内存压力 | **零拷贝 `mmap` FP16 + 流式 Q4/Q8** + `MTLHeap` 池 + FP16/INT8 GPU KV |
| **异构调度** | 手工固定 CPU / GPU / ANE | 单一 GPU 解码循环 | **DP 图切分 + ANE Prefill / GPU Decode + ANE Draft / GPU Verify** |
| **移动端热态与 UI** | 不感知 ProMotion 掉帧与前后台切换 | 高负载下掉帧或后台 Metal 崩溃 | **`ThermalTier` + 120Hz `GPUContentionMonitor` + `ExecutionLifecycle` + `CrashSentinel`** |

---

## 快速开始

Adaptive Inference 提供**三种使用方式**，底层共享同一套 Swift 内核、调度器与计划格式：

| 使用形态 | 适用场景 | 环境要求 |
| :--- | :--- | :--- |
| **方式一：Swift Package SDK**（`AdaptiveInference`） | 直接嵌入 iOS 27（iPhone 18 Pro+）、iPadOS 27 或 macOS 27 应用进程内 | Swift 6.2+，macOS 27 / iOS 27 SDK |
| **方式二：macOS CLI**（`adaptive-inference`） | 本机硬件探查、模型检查、放置预估、基准测试、校准与推理 | Apple Silicon Mac，macOS 27+ |
| **方式三：iOS 27 真机基准 App**（[`Apps/MobileBenchmarkApp`](Apps/MobileBenchmarkApp/README.md)） | 真机 A20 Pro / iPad 吞吐、热态、120Hz 竞争实测与 `SiliconPriors` 闭环校准 | Xcode 27+，iPhone 18 Pro+ 或 M 系列 iPad |

---

### 方式一：嵌入 Swift Package（iOS 27 / iPadOS 27 / macOS 27）

在 `Package.swift` 中添加依赖（或在 Xcode 中直接引用仓库）：

```swift
dependencies: [
    .package(url: "https://github.com/elloray/adaptive-inference.git", branch: "main"),
]
```

#### iPhone 18 Pro+ / iPadOS 27 低内存 GPU 驻留大模型推理

在 iOS 27+ 上，`Adaptive.load` 默认启用 `CompactTextWorkload`（`preferCompactText: true`），以零 FP32 膨胀方式加载 Q4/Q8/零拷贝 `mmap` FP16 权重，并走单 Command Buffer 全 GPU 驻留解码流水线：

```swift
import AdaptiveInference

// App 启动时调用一次（初始化前后台 Metal 门控、BGProcessingTask 与实测校准先验）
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

#### 语音转写、张量图与流式会话

```swift
import AdaptiveInference
import Foundation

// 语音转写（支持按次临时覆盖优化目标）
let asr = try await Adaptive.load(model: packageURL, goal: .energy)
let transcript = try await asr.transcribe(Waveform(url: wavURL))
let fast = try await asr.transcribe(Waveform(url: wavURL), goal: .performance)
print(transcript.output.text, fast.receipt.decision.route)

// 命名张量调用与有状态流（Core ML、Core AI、ONNX、可编辑图包）
let graph = try await Adaptive.load(model: onnxOrCoreMLURL, goal: .performance)
let output = try await graph.call(inputs)          // [String: NDArray]
let stream = try graph.stream()                    // prefill / decode / reset
```

<details>
<summary>进阶用法：ANE + GPU 异构 Prefill 与投机解码</summary>

将分桶 Core ML / Core AI ANE 预填充（`ANEBucketedPrefill` 或 `CoreAITextPrefill`）与单 Command Buffer Metal 4 GPU 解码衔接，或组合 ANE Draft + GPU Target 投机解码与 `O(1)` GPU KV 回滚：

```swift
import AdaptiveInference

// 1) 异构分阶段执行：双 ANE Prefill -> KV 状态交接 -> Metal 4 GPU Decode
let dense = try DenseDecoder(at: modelURL)
let compact = try DenseDecoder.openCompact(at: modelURL, mode: .mappedFP16)
let anePrefill = ANEBucketedPrefill(decoder: dense, buckets: .canonical)
let engine = HeterogeneousLLMEngine(compact: compact, anePrefill: anePrefill)
let gen = try await engine.generate(Prompt(promptTokens, maximum: 64), goal: .energy)
print(gen.prefillBackend, "->", gen.decodeBackend, String(format: "%.1f tok/s", gen.decodeTokensPerSecond))

// 2) 紧凑模型投机解码（亦可通过 makeANESpeculativeDecoder 接入 Core AI `.ane` Draft）
let draft = try DenseDecoder.openCompact(at: draftURL, mode: .quantizedQ4())
let spec = try CompactDenseDecoder.makeSpeculativeDecoder(draft: draft, target: compact, kvPrecision: .float16)
let specOut = try await spec.generate(prompt: promptTokens, maximumTokens: 64)
print("接受率:", specOut.acceptanceRate, "单次目标步产出:", specOut.tokensPerTargetStep)
```

</details>

---

### 方式二：运行 macOS CLI

编译 release CLI，执行 Metal 4 与紧凑 LLM 基准测试、模型检查、放置预估、校准与推理：

```sh
swift build -c release --product adaptive-inference
BIN="$(swift build -c release --show-bin-path)/adaptive-inference"

# 硬件画像与 Metal 4 / GEMV / 紧凑 LLM 基准实测
"$BIN" profile
"$BIN" benchmark --mode q4 --kv f16 --prompt-len 32 --decode-steps 24
"$BIN" benchmark --model "$MODEL" --mode q4 --kv f16 --install-priors --save report.json

# 检查模型、无推理预估图切分、校准、生成与语音转写
"$BIN" inspect "$MODEL"
"$BIN" estimate "$MODEL" --rows 128 --uses 8
"$BIN" generate "$MODEL" "Summarize on-device inference:" --compact q4 --max 32
"$BIN" calibrate "$MODEL" samples.json --save plan.json
"$BIN" transcribe "$MODEL" "$WAV" --goal energy --plan plan.json --private --report receipt.json
```

<details>
<summary>路由选择、配对验证、隐私边界与校准机制说明</summary>

1. **加载与计划匹配** —— 校验模型包完整性（`--digest` 校验外部 SHA-256 信任钉；引擎不会自动下载任何内容），探测硬件与可用算子，并按模型、实现版本、硬件、系统版本、供电状态与路由定义查找本地计划（移动端 `.mobileAdaptive` 下支持供电解耦计划与 `PrebakedPlanRegistry` 预烘焙计划）。
2. **配对实测门槛** —— 每次调用在不预读未来输出的前提下对请求分类。实测决策要求完整通过配对验证；收益接近时默认保留基线，除非每轮延迟与能耗同时改善且配对乘积显著超出噪声裕度。
3. **优化目标与回执** —— `.performance` 优化平均延迟，`.energy` 优化单次芯片能耗，`.balanced` 优化每轮 `latency × energy`。具备能耗计划时 `measuredGoal` 为 `.energy`，仅有延迟证据时为 `.performance`，无计划时为 `nil`（冷启动分析估算绝不会伪造实测延迟或能耗字段）。
4. **动态适应与状态迁移** —— 动态响应热态跃迁、内存压力、准入失败、120Hz UI GPU 竞争与持续性能退化。支持的可编辑流与 Core AI 会话可在完成步边界经过往返对比后迁移状态拥有者；兼容因果模型支持[前缀流水调度](docs/API.md#pipelining-causal-producers)。
5. **冷启动与学习控制** —— 附带样例的模型在首次动态加载时校准一次（对启动时延敏感可传 `learning: .disabled`，或在移动端通过 `MobileRuntime.shared.enqueueOvernightCalibration(...)` 排入夜间充电校准）。符合条件的 Core AI 函数可从公开签名自动推导[安全整数输入域](docs/STREAMING.md#providing-safe-input-domains)而无需回放业务数据。记录真实请求必须由应用显式开启，CLI 永不记录用户输入。
6. **隐私与 CLI 选项** —— `--private` 隐藏文本与张量输出，仅在回执中保留耗时、形状、路由和机型类别；`--token-fingerprint` 仅用于公开基准比对且默认关闭；`ADAPTIVE_PLAN_DIRECTORY` 仅作用于 CLI 计划目录隔离。
7. **语音校准兼容说明** —— 原生语音校准同时验证解码器消费的编码器数值与完整生成 token 序列；从旧版仅校验 token 的计划升级后需重新校准。

</details>

---

### 方式三：iOS 27 真机基准 App（iPhone 18 Pro+ & iPad）

在 Xcode 27+ 中参考 [`Apps/MobileBenchmarkApp`](Apps/MobileBenchmarkApp/README.md) 链接根目录 `Adaptive` Swift Package 并部署到真机，即可实测 A20 Pro / iPad 的 Metal 4 MPP TFLOPS、Q4/Q8 GEMV 带宽、120Hz ProMotion 渲染压力下的帧率保护、实时 `os_proc_available_memory()` 余量与真实 3B–8B Safetensors 模型吞吐，并一键导出 `DeviceBenchmarkReport` JSON 或持久化校准后的 `SiliconPriors`。

---

## 支持的工作负载

| 输入类型 | 公开操作入口 | 调度边界 |
| :--- | :--- | :--- |
| [稠密 Qwen2、Qwen3、Llama 或 Mistral](docs/API.md#text) | `generate(Prompt)`、`Adaptive.load(..., preferCompactText: true)`、`DenseDecoder.openCompact(at:mode:)` | 单 CB 全 GPU 驻留 `CompactDenseDecoder`（零拷贝 `mmap` FP16 / Q8 / Q4、支持 `O(1)` 回滚的 FP16/INT8 GPU KV、Split-K FlashDecoding、GPU `lm_head` argmax）、`CompactTextWorkload`（iOS 27 默认）、分桶 ANE Prefill + GPU Decode（`HeterogeneousLLMEngine`）及投机解码 |
| [Core ML 规格、Package 或编译模型](docs/STREAMING.md#core-ml-models) | `call(FunctionInput("main", tensors))`、`coreMLSession()` | 默认函数数组输入、系统持有 `MLState` 与整模型计算单元选择 |
| [Core AI 导出目录](docs/COREAI-INFERENCE.md#model-export-directories) | `Adaptive.load(model: url)`、可选 `coreAIComponent: .embedding` | 指定组件张量调用与 manifest 绑定元数据校验 |
| 无状态 `.aimodel` | `call(FunctionInput)` | 函数与形状分类、等价链自动发现、Core AI 设备偏好 |
| 图族目录（Graph Family） | `call(FunctionInput)` | 动态基线、静态特化、已注册整图与兼容流水线 |
| [有状态 Core AI 程序](docs/STREAMING.md#opaque-core-ai-assets) | `stream()`、`nativeSession()`、`sequenceSession()`、`call(.recurrent(prefill:decode:))` | 整序列验证或交互步边界上的兼容程序切换 |
| [ONNX 子集、可编辑 JSON 与含图 Safetensors](docs/EDITABLE.md) | `call(FunctionInput)`、[`session()`](docs/STREAMING.md) | 类型化 Swift 图、自动推导 KV/循环状态、DP 粗粒度切分与 CPU / Metal / MPSGraph / Core ML 候选生成 |
| [编解码器包（Encoder-Decoder）](docs/ENCODER-DECODER.md) | `call(.encoderDecoder(source:prompt:continuation:))`、`stream()` | 编码、预填充与续写的联合放置，支持前缀或跨注意力状态保留 |
| [共享与路由专家（MoE）](docs/MOE.md) | `TensorProgram` `.mixture` 或可编辑 manifest `moe` | CPU、全 GPU，或 Core ML 共享专家 + Metal 路由专家并发执行 |
| Swift `TensorProgram` / `TensorGraph` | `Adaptive.load(model: program)` 或 `Engine.run(Matrix)` | 区域搜索、`O(N * D^2)` DP 粗粒度切分与可选预构建 Core AI 变体 |
| 受支持的量化 Qwen3-ASR 导出包 | `transcribe(Waveform)` | Accelerate 声学特征、编解码联合偏好、预填充策略、单句单一状态拥有者 |
| 自定义模型 | `Workload` 与 `Engine.run` | 应用自定义算子接入统一的验证、准入与调度协议 |

> 引擎仅检查公开函数签名与声明的数据依赖，不会从不透明编译产物中逆向私有算子；新增纯权重架构需要对应 importer。对于图切分负载，混合切分方案必须同时优于基线与最优可行整图（详见[何时切分计算图](docs/API.md#when-to-split-a-graph)）。

---

## 基准数据与验证

### Apple M4 实测结果（macOS 27.3 & iOS 27.3 SDK）

以下数据在 **Apple M4（macOS 27.3）** 上通过 `adaptive-inference benchmark --mode q4 --kv f16 --prompt-len 32 --decode-steps 24` 与完整测试/交叉编译流程实测得到：

| 指标 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **Metal 4 MPP FP16 GEMM**（`1024³`） | **1.59 TFLOPS** | 原生 MSL 4.0 `mpp::tensor_ops::matmul2d`（`metal4MPPAvailable = true`，M4 无 GPU NA） |
| **持续 Q8 SIMD GEMV 带宽**（`4096²`） | **72.3 GB/s** | 128-bit 合并加载 + 2 的幂分组位移（相对标量核提速 **3.6×**） |
| **持续 Q4 SIMD GEMV 带宽**（`4096²`） | **35.7 GB/s** | 128-bit 合并 `uchar4` 解包 + 单周期位移（相对标量核提速 **3.5×**） |
| **Split-K FlashDecoding**（`512+` 上下文） | **0.38 ms** | 多线程组并行 KV 切分 + FP32 精确在线 Softmax 归约 |
| **单 CB 全 GPU 驻留解码**（8 层 Q4） | **801.4 tok/s**（相对 CPU-sync **5.8×**） | release 构建：全层 + argmax 每步仅 `1` 个 `MTLCommandBuffer`，`exactTokenMatch = true` |
| **测试集与 iOS 27 交叉编译** | **347 / 347 通过** | macOS release CLI、iOS 27.3 SDK 库与 `MobileBenchmarkApp` Swift 6 检查均零警告零错误 |

<sub>上述 M4 验证覆盖数值正确性、单 Command Buffer GPU 流水线、Metal 4 MPP 编译执行、Core ML `.ane` `ANEBucketedPrefill` 交接与 iOS 27.3 SDK 编译。实体 iPhone 18 Pro+（A20 Pro）上的 GPU Neural Accelerator、双 32 核 ANE、电量、热降频以及 3B–8B 真实权重表现需通过 [`Apps/MobileBenchmarkApp`](Apps/MobileBenchmarkApp/README.md) 或 `adaptive-inference benchmark --model MODEL --install-priors` 在真机采数。当前 Q4 长上下文 Prefill 走多行 SIMD GEMV（FP16 Prefill 已走 Metal 4 MPP `matmul2d`，融合 W4A16 MPP Prefill GEMM 留作后续进阶优化）。</sub>

<details>
<summary>内置 Apple Silicon Roofline 与功耗先验（<code>SiliconPriors</code>）</summary>

仅用于冷启动候选排序与 `O(N * D^2)` DP 粗粒度切分（绝不作为实测能耗上报）；通过 `SiliconPriors.saveCalibrated(...)` 或 `adaptive-inference benchmark --install-priors` 写入真机实测结果后会自动覆盖默认先验：

| 芯片档位 | GPU 能力 | ANE 规格 | 内存与带宽先验 | 默认移动端调度与校准预设 |
| :--- | :--- | :--- | :--- | :--- |
| **iPhone 18 Pro+（A20 Pro）** | 7 核 Metal 4 + GPU NA（Apple11） | 双 16 核 = 32 核 ANE | 12 GB WMCM / ~115 GB/s | `.mobileAdaptive` + `.mobileMicroProbe` |
| **iPad Pro（M5+）** | 10 核 Metal 4 + GPU NA（Apple10+） | 16 核 ANE | 统一内存 / ~150 GB/s | `.mobileAdaptive` + `.mobileMicroProbe` |
| **Apple M4 基线** | 10 核 Metal 4（Apple9） | 16 核 ANE | 统一内存 / ~120 GB/s | `.strictDesktop`（macOS）/ `.mobileAdaptive`（iPad） |

</details>

---

## 系统架构

```mermaid
flowchart LR
    In["模型导入层\n(Safetensors / Core ML / Core AI / ONNX)"] --> Plan["自适应调度器\n与 O(N·D²) DP 规划器"]
    Mobile["MobileRuntime\n(前后台门控 · 热态 · 120Hz · CrashSentinel)"] --> Plan
    Plan --> GPU["Metal 4 MPP 与紧凑 GPU 运行时\n(单 CB 解码 · Split-K · Q4/Q8)"]
    Plan --> ANE["Core ML / Core AI ANE\n(ShapeBucket 预填充 · Draft · 区域编译)"]
    Plan --> CPU["Accelerate AMX\n(cblas_sgemm · 兜底回退)"]
    GPU --> Out["推理输出 + 可审计 Receipt"]
    ANE --> Out
    CPU --> Out
```

- **模型导入与语义 IR** —— 将 HuggingFace Safetensors（`DenseDecoder` / `CompactDenseDecoder`）、ONNX 子集、可编辑图包、Core ML、Core AI `.aimodel`、编解码器对与 MoE 图统一为规范语义边界，保持调度器与具体模型解耦。
- **自适应调度、DP 图切分与校准** —— 整合配对筛选机制、`O(N * D^2)` Roofline DP 切分（`Dataflow.dpOptimalPlacement` / `TensorGraph.dpCoarsePlacement`）、供电解耦计划、`PrebakedPlanRegistry` 以及 `BackgroundCalibrationCoordinator`（`BGProcessingTask`）。
- **Metal 4 MPP、紧凑 GPU 流水线与 ANE 桥接** —— 结合 `Metal4MPPExecutor`（`mpp::tensor_ops::matmul2d` + 向量化 Q4/Q8/FP16 GEMV）、`CompactGPUPipeline`（单 CB 全 GPU 层计算 + FP16/INT8 GPU KV + `MetalLanguageHead` argmax）、`MetalBufferPool`（`MTLHeap`）、引用计数 `MTLResidencySet` 以及 `ANEBucketedPrefill` / `CoreAIZeroCopyBridge`。
- **移动端生命周期与崩溃容错** —— `ExecutionLifecycle` 负责前后台 Metal 提交门控、`beginBackgroundTask` GPU 排空与内存警告缓存驱逐；`CrashSentinel` 跨进程隔离失败的 ANE/Metal/Core ML 编译；`GPUContentionMonitor` 基于 `MTLCommandBuffer` 时间戳检测 120Hz ProMotion 抢占。

---

## 文档导航

| 文档 | 语言 | 内容涵盖 |
| :--- | :--- | :--- |
| [API 指南](docs/API.md) | English | 公开入口、决策回执、图切分条件、能耗计费、缓存与并发契约 |
| [流式与有状态模型](docs/STREAMING.md) | English | Core ML、不透明 Core AI 会话、可编辑流、安全输入域与步边界迁移 |
| [可编辑图与 ONNX](docs/EDITABLE.md) | English | 受支持 ONNX 算子、固定 NCHW 图像、冷启动分析放置与自定义图 |
| [Core AI 推理说明](docs/COREAI-INFERENCE.md) | English | `.aimodel` 导出目录、组件选择、反馈推导与原生形状检查 |
| [编解码器模型](docs/ENCODER-DECODER.md) | English | 编码 / 预填充 / 续写联合调度与跨注意力状态保留 |
| [混合专家（MoE）](docs/MOE.md) | English | CPU、全 GPU 以及 Core ML 共享专家 + Metal 路由专家并发执行 |
| [iOS 27 真机基准 App](Apps/MobileBenchmarkApp/README.md) | English | Xcode 27 接入指南、120Hz 压测、真实 Safetensors 基准与 `SiliconPriors` 校准 |
| [迁移指南](docs/MIGRATION.md) | English | 从旧版 Python 包迁移（CLI 变化、状态所有权、资产复用与计划兼容） |
| [Apple 研究笔记](docs/APPLE-RESEARCH.zh.md) | 简体中文 | 设计权衡说明，明确区分实测结论与未来工作 |
| [能力与边界清单](docs/CAPABILITIES.zh.md) | 简体中文 | 40 项研究能力到 Swift 实现与测试的逐项映射 |
| [本地实测记录](docs/RESULTS.zh.md) | 简体中文 | 区分精度、延迟、能耗与负向结果的实测档案 |
| [实验与评测指南](experiments/README.md) | English | 独立数值基准、功耗采集、原始数据审计与[语音路由](experiments/speech/ROUTING.md) / [放置实验](experiments/speech/PLACEMENT.md) |

---

## 开发与开源协议

```sh
# 运行完整 macOS 测试集（347 项）
swift test --no-parallel

# 构建 release CLI
swift build -c release --product adaptive-inference

# 交叉编译 iOS 27 / iPadOS 27 库目标
xcodebuild -scheme AdaptiveInference -destination 'generic/platform=iOS' build
```

生产代码位于 `Sources/`，iOS 27 真机基准工程位于 `Apps/MobileBenchmarkApp/`，`experiments/` 与 `Tests/` 可在应用集成时排除。本项目基于 [MIT License](LICENSE) 开源。
