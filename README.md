# Adaptive Inference

Adaptive is a native Swift package for running local models across Apple
silicon — macOS 27, iOS 27 (iPhone 18 Pro+ / A20 Pro), and iPadOS 27 (M-series
iPad). Give the engine a supported model and a goal, then supply ordinary inputs.
The engine checks which routes fit the request and current hardware, uses a
matching local plan if one exists, and returns both the output and a decision
receipt. Model interpretation stays in the importer. The planner never sees
the input text, expected output or file name.

```swift
import AdaptiveInference
import Foundation

let model = try await Adaptive.load(model: packageURL, goal: .energy)
let result = try await model.transcribe(Waveform(url: wavURL))
print(result.output.text)
let decision = result.receipt.decision
print(decision.route, decision.measuredGoal?.rawValue ?? "unmeasured", decision.reason)
```

The system-only default starts no power sampler. With an energy plan for
this model, hardware and request class, `measuredGoal` is `.energy`.
With only latency evidence it is `.performance`. With no plan, the first
request runs the reference and `measuredGoal` stays `nil`. Repeated visible
graph calls and bounded generations may use [an analytical placement](docs/EDITABLE.md#placement-without-a-timing-plan)
after generated numerical checks. See [the decision receipt](docs/API.md#reading-a-decision).

Use `model.transcribe(waveform, goal: .performance)` for an occasional
latency-sensitive request. This reuses the loaded model and in-memory plan.
The next ordinary request still uses the original objective.

For tensor models, use `let result = try await model.call(inputs)` where
`inputs` is a dictionary of named NDArrays. The loader resolves a unique
entry or rejects an ambiguous interface. A streamable model also accepts
`let stream = try model.stream()` followed by `prefill`, `decode` and
`reset`, with the same dictionary boundary on every supported backend.
See [tensor calls and streams](docs/API.md#tensor-calls-and-streams).

## What runs

| Input | Public operation | Scheduling boundary |
| --- | --- | --- |
| [Core ML specification, package or compiled model](docs/STREAMING.md#core-ml-models) | `call(FunctionInput("main", tensors))`, `coreMLSession()` | Default function with array features, system-owned state and whole-model compute-unit choices |
| [Core AI export directory](docs/COREAI-INFERENCE.md#model-export-directories) | `Adaptive.load(model: url)`, optional `coreAIComponent: .embedding` | Tensor calls on the selected component, with manifest-bound metadata |
| Stateless `.aimodel` | `call(FunctionInput)` | Function and shape, optional discovery of equivalent chains, Core AI preferences |
| Graph family directory | `call(FunctionInput)` | Dynamic reference, static functions, registered whole graphs and compatible pipelines |
| [Stateful Core AI program](docs/STREAMING.md#opaque-core-ai-assets) | `stream()`, `nativeSession()`, `sequenceSession()`, `call(.recurrent(prefill:decode:))` | Qualify a whole sequence or a compatible change of program between completed interactive steps |
| [ONNX subset, editable JSON and graph-bearing Safetensors](docs/EDITABLE.md) | `call(FunctionInput)`, [`session()`](docs/STREAMING.md) | Typed Swift graph, inferred KV and recurrent state, generated CPU, Metal, MPSGraph and Core ML candidates |
| [Encoder and decoder package](docs/ENCODER-DECODER.md) | `call(.encoderDecoder(source:prompt:continuation:))`, `stream()` | Joint placement of encoding, prefill and continuation, with a prefix or retained cross-attention memory. |
| [Shared and routed experts](docs/MOE.md) | `.mixture` in a Swift program or `moe` in an editable manifest | CPU, all-GPU or concurrent Core ML shared experts and Metal routed experts. |
| Swift `TensorProgram` or `TensorGraph` | `Adaptive.load(model: program)` or `Engine.run(Matrix)` | Same region search, plus optional prebuilt Core AI variants for `TensorGraph` |
| [Dense Qwen2, Qwen3, Llama or Mistral](docs/API.md#text) | `generate(Prompt)`, `DenseDecoder.openCompact(at:mode:)` | Shared causal graph, FP16/Int8 `PagedKV` with `O(1)` rollback, zero-copy `mmap` FP16 / Q8 / Q4 compact weights, GPU `lm_head` argmax, mobile routes (`cpu/f16-kv`, `gpu/f16-kv`, `gpu/q4-head`), and speculative decoding |
| Supported quantized Qwen3-ASR export | `transcribe(Waveform)` | Accelerate features, joint encoder and decoder preferences, prefill strategy, one state owner per utterance |
| Custom model | `Workload` and `Engine.run` | Application-defined operations with a common qualification and scheduling protocol |

The library inspects exposed function signatures and declared data dependencies.
A [single asset](docs/API.md#discovering-paths-in-one-program) can include
samples and an unordered set of equivalent parts. Adaptive derives chains
and branched graphs from named interfaces, then tests device preferences.
It cannot recover private operators from an opaque compiled program. A new
weights-only architecture needs an importer. A Core AI device preference can
allow fallback. A decision receipt describes the requested placement.

For graph workloads, Adaptive compares a split with the lowest-cost feasible
intact graph as well as the reference. A mixed placement must also beat
a qualified pipeline that uses one preference. See [the comparison in the
decision receipt](docs/API.md#when-to-split-a-graph) for matched savings,
noise and the reason a boundary was accepted or rejected.

For a supported ONNX sequence or [fixed NCHW image](docs/EDITABLE.md#fixed-size-images),
`adaptive-inference estimate MODEL --rows N --uses K` compares a whole graph
with split placements without inference. Omit `--rows` for fixed shapes. The
scores are dimensionless. They cannot establish latency or energy savings.

Use `Adaptive.load(model:goal:)` for [supported ONNX graphs](docs/EDITABLE.md),
editable packages and Core ML models. For an ONNX graph with one input named `X`, use
`try await model.call(FunctionInput("forward", ["X": tensor]))`. Inspect the
file for its input names, axis order, channel counts and state slots. For
a causal sequence, use `let stream = try model.session()` followed by
`try await stream.prefill(prompt)` and `try await stream.decode(row)`.
See the [end-to-end example](docs/STREAMING.md#a-complete-example).
Eligible adjacent regions can share Metal-backed activations. Generated
Core ML routes permit CPU fallback. The optional `receipt.residency`
describes transfers visible to the executor.
The [Apple research notes](docs/APPLE-RESEARCH.zh.md) explain the design tradeoffs
and separate ideas for future work from measured results.

If you use the earlier Python package, see [the migration guide](docs/MIGRATION.md)
for CLI changes, state ownership, existing asset reuse and plan compatibility.

## Mobile heterogeneous engine (iPhone 18 Pro+ & iPadOS 27)

On iOS 27 and iPadOS 27, `AdaptiveInference` adds a mobile-first runtime and
scheduler tailored for iPhone 18 Pro+ (Apple A20 Pro, 12 GB WMCM, GPU Neural
Accelerators, Dual 32-core ANE) and M-series iPads:

- **Hardware & telemetry**: `SiliconCapabilities` detects Apple Silicon tiers
  (A20 Pro / Apple11+, M-series iPad, Mac Apple Silicon) and computes
  jetsam-safe memory budgets. Live `Resources` tracking combines `UIDevice`
  battery/Low Power Mode, `os_proc_available_memory()`,
  `DispatchSourceMemoryPressure`, and instantaneous CPU load deltas.
- **Metal 4 MPP & zero-copy storage**: `Metal4MPPExecutor` uses Metal 4
  `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) for FP16/FP32
  projections with fused bias/activation, batched Q/K/V and gate/up dispatch,
  multi-row Q4/Q8/FP16 SIMD GEMV, and Split-K FlashDecoding for long contexts
  (`>= 512` tokens). Supporting infrastructure includes `MetalBufferPool`
  (`MTLHeap`), refcounted `MTLResidencySet` leases, OS-versioned
  `MetalBinaryCache`, `ShapeBucket` canonical shape bucketing for ANE/Core ML,
  and Accelerate AMX BLAS (`ACCELERATE_NEW_LAPACK`).
- **Low-memory LLM runtime & speculative decoding**:
  `DenseDecoder.openCompact(at:mode:)` opens a `CompactDenseDecoder` in
  `.mappedFP16` (page-aligned `mmap` zero-copy `MTLBuffer` weights and
  demand-paged embeddings), `.quantizedQ8(groupSize:)`, or
  `.quantizedQ4(groupSize:)` without materializing FP32 layer copies.
  `MetalLanguageHead` runs FP16/Q8/Q4 vocabulary projection and argmax on GPU,
  `CompactTextSession` provides `O(1)` `PagedKV` rollback, and
  `HeterogeneousSpeculativeDecoder` (via `CompactDenseDecoder.makeSpeculativeDecoder`
  or `DenseDecoder.makeSpeculativeDecoder`) pairs a lightweight draft model
  with a target verifier.
- **Mobile scheduling, DP placement & lifecycle**:
  `AdaptationPolicy.mobileAdaptive` (default on iOS; `.strictDesktop` default
  on macOS) reacts to `ThermalTier` transitions, Low Power Mode, and 120Hz
  ProMotion UI GPU contention (`GPUContentionMonitor`) to steer work between
  GPU Neural Accelerators and Dual ANE. `PrebakedPlanRegistry` and
  power-decoupled plan lookup enable 0 ms cold start alongside `SiliconPriors`,
  `CalibrationPreset` (`.mobileMicroProbe`, `.overnightCharging`),
  `BackgroundCalibrationCoordinator` (`BGProcessingTask`), and `O(N * D^2)`
  coarse DP graph placement (`TensorGraph.dpCoarsePlacement` /
  `Dataflow.dpOptimalPlacement`). `ExecutionLifecycle` gates foreground/background
  Metal submissions, drains in-flight GPU work via `beginBackgroundTask`, and
  triggers memory-warning cache eviction, while `CrashSentinel` quarantines
  failed ANE/Metal/Core ML compilations across app launches.

```swift
import AdaptiveInference

let compact = try DenseDecoder.openCompact(at: modelURL, mode: .quantizedQ4())
let output = try await compact.generate(Prompt(promptTokens, maximum: 64), kvPrecision: .float16)
print(output.tokens)
```

## Build and run

The package targets Apple silicon on macOS 27 and iOS/iPadOS 27 (`platforms: [.macOS("27.0"), .iOS("27.0")]`)
with the Core AI SDK and Swift 6.2 or newer. The release library and CLI use
the system frameworks directly. They require no external Swift packages,
DeepJIT, Python, PyTorch or daemon.

```sh
# macOS 27 release CLI and test suite
swift build -c release --product adaptive-inference
swift test --no-parallel

# iOS 27 / iPadOS 27 library cross-compilation check
xcodebuild -scheme AdaptiveInference -destination 'generic/platform=iOS' build

BIN="$(swift build -c release --show-bin-path)/adaptive-inference"
"$BIN" profile
"$BIN" inspect "$MODEL"
"$BIN" transcribe "$MODEL" "$WAV" --goal performance
"$BIN" transcribe "$MODEL" "$WAV" --goal energy --private --report receipt.json
```

Use an existing, trusted model. Nothing is downloaded by the library.
`--digest` checks an external trust pin. `--private` suppresses text or tensor
output. A receipt still contains timing, shape, route and machine class.
`--token-fingerprint` is a separate, explicit opt-in for public fixture comparisons.

## Choosing a route

1. At load, verify the package, inspect the host and available operations,
   then look up a plan keyed by the model, implementation revision, hardware,
   OS build, power conditions and route definitions.
2. On each call, classify the input without reading future results. Match
   phase, dimensions and requested generation length. A measured choice
   requires a complete, qualified set of paired measurements. Keep the baseline on close results
   unless both latency and energy improve in every round and their paired
   product clears the noise margin.
3. Choose `.performance` for mean latency or `.energy` for chip energy per
   request. `.balanced` minimizes per-round latency × energy. Missing energy
   is explicit in the decision. Unseen inputs use a reference route.
4. In dynamic mode the scheduler can respond to resource changes, admission
   failures and sustained observed regressions. For mixed shapes it can
   [keep devices in use](docs/API.md#consecutive-requests-with-different-shapes)
   when a qualified resident option is competitive. Eligible [editable streams](docs/STREAMING.md#adapting-to-an-unknown-horizon)
   and [Core AI sessions](docs/STREAMING.md#changing-the-owner-of-a-core-ai-session)
   can transfer state between completed steps after a separate round-trip
   comparison. An explicit device failure is surfaced to the caller.
   Workload adapters can separate extra completed work from slower service.
   [Live energy feedback](docs/API.md#when-a-power-sample-spans-many-requests)
   accepts a reliable cumulative meter, or a chip-power reader for sustained
   traffic with comparable work. The reader runs outside the request path.

A dynamic load with no installed plan looks for [bundled samples](docs/API.md#first-use-and-learning).
Where supplied, the first load waits for local qualification and measurement.
That step can take minutes. Prepare when idle, or use `learning: .disabled`
for a deadline-sensitive load. Without samples the first call uses the
reference. Visible graphs can then use the [cold-start policy](docs/EDITABLE.md#placement-without-a-timing-plan).
[Sequence forecasts](docs/STREAMING.md#forecasting-a-fresh-sequence) include
state residency, phase-specific transfers and synchronization. For eligible
[Core AI functions and families](docs/STREAMING.md#program-selection-without-samples),
repeated calls can trigger a bounded comparison on generated inputs. The
engine can derive [safe integer inputs](docs/STREAMING.md#providing-safe-input-domains)
from supported public signatures, model metadata and observed dimensions
without replaying application data. For packaged Core AI programs,
[inspect the inferred feedback, vocabulary and native shapes](docs/COREAI-INFERENCE.md)
with `adaptive-inference inspect Model.aimodel --unit cpu`. [Growing feedback](docs/STREAMING.md#bounded-dynamic-state)
binds to actual prompt outputs and can move between qualified preferences.
These checks can delay the triggering call. Disabled
learning skips these checks and automatic calibration.
Recording real requests requires explicit application opt-in. The CLI
never records requests for learning. An application can also supply its
own plan or run explicit calibration.

For compatible causal models, [prefix scheduling](docs/API.md#pipelining-causal-producers)
can overlap an independent producer with a ready prefix while keeping one
state owner. See the [five-arm experiment and tuned fixed control](experiments/speech/ROUTING.md)
for how to separate a better graph schedule from a better routing decision.
The [separate follow-up](experiments/speech/PLACEMENT.md) checks whether
avoiding device preference changes helps with mixed-length requests.

```sh
"$BIN" calibrate "$MODEL" samples.json --save plan.json
"$BIN" transcribe "$MODEL" "$WAV" --goal performance --plan plan.json
```

For speech, the native calibrator checks both the encoder values consumed
by the decoder and the complete generated token sequence. Recalibrate
after upgrading from token-only plans. Old plans remain on disk and cannot
be selected by the current speech importer.

Omit `--save` to install under the current identity. `ADAPTIVE_PLAN_DIRECTORY`
is a CLI-only override for the plan directory. Without a trusted power
source calibration collects latency. See the [API guide](docs/API.md) for
the input formats, energy measurements, cache and concurrency contracts.

## Validation

The Swift package, release CLI, and iOS library target were checked on an Apple
M4 running macOS 27.3 and the iOS 27.3 SDK (`343` tests passing via
`swift test --no-parallel`, `swift build -c release --product adaptive-inference`,
and `xcodebuild -scheme AdaptiveInference -destination 'generic/platform=iOS' build`,
all with zero warnings and zero errors). The checks cover synthetic graphs,
DP coarse placement, an encoder and decoder package, expert routing, native and
explicit state, `CompactDenseDecoder` (`.mappedFP16`, `.quantizedQ8`,
`.quantizedQ4`), Metal 4 MPP projections and GPU `lm_head` argmax, speculative
decoding, mobile lifecycle/sentinel guards, and generated text models.
Hardware-specific tests require the corresponding fixtures or environment
flags. These correctness and compilation checks do not establish physical
iPhone 18 Pro+ (A20 Pro) thermal, battery, GPU Neural Accelerator, Dual ANE
overlap, physical zero-copy transfers, latency improvements or energy savings,
which require on-device profiling.

- [Swift capabilities and limits](docs/CAPABILITIES.zh.md) maps the 40 research items to code and tests.
- [Local results](docs/RESULTS.zh.md) separates accuracy, latency, energy and negative results.
- [Experiment guide](experiments/README.md) covers independent numerical references, isolated specialization, power recording, raw data audits and offline reports.

The production entry points live in `Sources/`. The support code in
`experiments/` and `Tests/` can be left out of applications.
