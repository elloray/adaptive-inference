# Native Swift API

`AdaptiveInference` is a SwiftPM library for Apple silicon and macOS 27 or later. The package links the system Core AI, Metal, MPS, Accelerate, Core ML, CryptoKit and IOKit frameworks. Model discovery, verification, execution, dispatch and calibration run in Swift. No model or executable plugin is fetched.

## Application entry

```swift
import AdaptiveInference
import Foundation

func recognize(model: URL, audio: URL) async throws -> String {
    let recognizer = try await Adaptive.load(model: model, goal: .energy)
    let result = try await recognizer.transcribe(Waveform(url: audio))
    let decision = result.receipt.decision
    print(decision.route, decision.measuredGoal?.rawValue ?? "unmeasured", decision.reason)
    return result.output.text
}
```

Retain the returned `ModelHandle` across requests. It has typed operations for `call(FunctionInput)`, `generate(Prompt)` and `transcribe(Waveform)`. Calling the wrong operation throws. `Goal.performance` minimizes mean request time. `.energy` minimizes chip mJ per request. `.balanced` is an advanced objective using paired time × energy per round. An energy decision without usable measurement coverage is explicitly uncalibrated.

Use `LoadOptions` to supply a trusted digest, choose a plan directory or a specific file, set an execution mode, or share a `ProgramStore` across model handles. A direct Core AI preference is `.system`, `.cpu` (CPU only), `.gpu` or `.ane`. The latter two express a preference. Core AI determines actual operation placement. A first dynamic load can prepare a model with trusted samples. Use `learning: .disabled` to skip automatic preparation.

| Mode | Dispatch |
| --- | --- |
| `.dynamic` | Use the matched plan, enforce admission and adapt to consistent degradation |
| `.frozen` | Use the same plan and resource constraints without trial switches |
| `.fixed(id)` | Select one explicitly registered route and report any failure |
| CLI `transcribe --mode direct` | Call the speech runner directly without the engine, routing table or feedback |

For [Core ML models](STREAMING.md#core-ml-models) use the same `load` entry
point. `Adaptive.inspectCoreML(model:)` exposes array and state signatures,
operation counts, available compute-unit configurations and, when available,
the system's estimate for the baseline configuration. Inspection can compile
a package. It does not execute a prediction or install a calibration.

### Tensor calls and streams

```swift
import AdaptiveInference
import CoreAI
import Foundation

func infer(_ url: URL, prompt: [String: NDArray], row: [String: NDArray]) async throws {
    let model = try await Adaptive.load(model: url, goal: .performance)
    let fresh = try await model.call(prompt)
    print(fresh.receipt.decision.route)

    // For a streamable model with compatible prompt and continuation ports.
    let stream = try model.stream()
    let first = try await stream.prefill(prompt)
    let next = try await stream.decode(row)
    print(first.keys, next.keys)
    try await stream.reset()
}
```

`call(inputs)` starts with fresh state. It uses the editable graph's
`forward` function, the Core ML default function, the graph family's
logical entry or a declared Core AI composition. An oversized input to
a streamable editable graph is sent through the tiled prompt path within
the collected-request limit. Other Core AI models need a unique match
by input names, shape and scalar type. If several functions match, use
`call(FunctionInput)`.
For Core AI entry pairs with explicit feedback, use a stream or a closed
recurrent request directly. The CLI `run` accepts an omitted `entry` in
the same cases. Calibration sample files still name the exact entry.

Each `stream()` creates a separate history. For editable graphs, the
[interactive plan](STREAMING.md#calibrating-an-unknown-continuation-length)
is visible in `await stream.graphStatus?.decision`. Copying an existing
handle shares that history. A stream accepts only public inputs.
For explicit control over an editable stream's capacity or estimated
steps, use `model.session()`.

Core AI streams expose the current `stream.preference` and
`await stream.stateCost`. With no resolved sequence and several mutable
functions, the engine can resolve each call from a unique input signature
and matching native state. The first state estimate then appears after
prefill. Use `nativeSession(startingAt:)` with named calls or supply a
[sequence contract](STREAMING.md#opaque-core-ai-assets) for ambiguous inputs.
[Output-backed dynamic slots](STREAMING.md#bounded-dynamic-state) bind from
prefill and may grow during decode. Inspect `stream.dynamicStateShapes` and
`await stream.stateCost` after a completed call. The same shapes are available
on `SequenceSession`. A positive `stateCost.unresolvedSlots` means the
reported storage is a lower bound. An explicit `stateShapes` entry pins a slot. Native
mutable buffers require a concrete initial size, resolved from the public
state descriptors, compatible peer functions, model metadata or an explicit pin.
Core ML keeps its own model-bound `MLState`.

Read `await stream.programStatus` for a [dynamic Core AI stream](STREAMING.md#changing-the-owner-of-a-core-ai-session).
Explicit `sequenceSession` and `nativeSession` handles expose the same
report through `await session.status`. It is absent before prefill, after
reset and when cold exploration is disabled. A trial describes the checked
alternatives. `decision.route` and `decision.transfers` describe actual use.
The current preference can change only after a successful operation.
`LoadOptions(programProbes:)` accepts [input domains](STREAMING.md#providing-safe-input-domains)
for generating comparisons without sampling application tensors.

### Reading a decision

The default path uses only system frameworks. It starts no meter. An app
requesting `.energy` can distinguish three cases without parsing English
messages. The same rules apply to `.balanced`.

| Evidence for the current request | `decision.measuredGoal` | `decision.calibrated` | Action |
| --- | --- | --- | --- |
| Matched energy measurements | `.energy` | true | Use the energy plan, even when no live reader is attached |
| Usable timings without comparable power | `.performance` | false | Rank by measured latency and omit the energy estimate |
| No matching measurements | `nil` | false | Use the reference without claiming a measured benefit |

`requested` always preserves the application's choice. `objective` names
the policy, which defaults to `.performance` without power. An explicit
fixed route bypasses ranking, keeps its requested objective and also
returns `nil` for `measuredGoal`. This Swift property is computed from
the existing receipt fields. In JSON, check that `estimatedMS` exists
before using `objective`. `estimatedMJ` comes from the calibration table.
Only a valid cumulative reading can populate `receipt.energyMJ`.

A power comparison needs the reference when feasible. Among multiple
eligible timed routes, an isolated energy reading for just one route is
insufficient. Routes with gaps in their matched power rounds cannot win
an energy comparison. The latency fallback still responds to sustained
latency regressions in dynamic mode. The controller discards feedback
when the measured objective changes, including late sensor callbacks
for the previous objective. Energy trials never use elapsed time in place
of joules.

### Switching goals

`Engine.run`, `ModelHandle.call`, `generate` and `transcribe` take an optional
per-request `goal`. The original objective stays unchanged. Each goal has
separate adaptation history for the same request class. A route that cannot
start due to resource pressure can remain unavailable across goals. An
override cannot move an active state, change the explicitly pinned route,
or load a new plan. Reload explicitly to pick up a newly installed plan.

## First use and learning

`Adaptive.load(model: url, goal: .energy)` verifies the model before looking
for evidence. Dynamic loads use an explicit plan first, then a matching
installed table. Without a table, the default `.bundled` policy looks for
embedded samples or a sample file. Fixed routes and frozen plans never start calibration.
`learning: .disabled` also disables preparation without disabling cached plans.
Use it on a deadline-sensitive path or when the examples have not been
trusted. For the CLI use `--learning disabled`.

### Package samples

A new `.aimodel` export can carry a JSON string under the public creator
metadata key `adaptive.samples`. Include `version` and `batches` as below,
using graph calls in both splits. Omit `model` because the enclosing model
digest already covers these bytes. Embedded data takes precedence over
sidecar files. An invalid bundle never authorizes retaining live inputs.

For an existing asset, put `net.aimodel.samples.json` beside
`net.aimodel`. Use the same adjacent `<filename>.samples.json` convention for
ONNX, standalone Safetensors and Core ML, including `.mlpackage` and
`.mlmodelc` directories. For a graph family, editable JSON, speech or text package use
`adaptive-samples.json` in the package root. The following text package
example wraps the same batches used by the explicit `calibrate` command.
Use the model digest printed by `inspect`. Digest matching prevents
accidental reuse across models. Distribute the samples with the trusted
model and verify their provenance in your application.

```json
{
  "version": 1,
  "model": "MODEL_DIGEST",
  "batches": [{
    "examples": [{"tokens":[1,2,3], "maximum":4}],
    "qualification": [{"tokens":[2,1,3], "maximum":4}]
  }]
}
```

Graph batches contain complete function calls. Speech batches contain WAV
paths relative to the package root. The bundled reader rejects absolute
paths, links and parent traversal. Only an explicit, application-supplied
input list may refer to external audio. The metadata limit is 8 MiB and
bundled audio has a combined 16 MiB limit. Use up to four request classes
and 1–8 examples in each split. A packaged text prompt accepts up to 8,192
input tokens and 256 outputs, subject to the model's smaller limits.
The two splits must be disjoint after conversion to the runtime dtype.
The examples must belong to one request class per batch.

The initial load waits for qualification and full-window measurements.
Three rounds include at least 12 warmups, 450 ms of warmup time and
2 seconds of measurement **per candidate per class per round**. This can
take minutes. Prepare trusted models at installation or when idle.
Full calibration runs outside inference. The separate no-plan path can
run bounded synthetic comparisons during a call. A per-identity lock prevents competing
automatic writers. Another caller can use the reference in the meantime.
A cancelled task does not publish partial measurements. A valid plan
survives removal of the sample file. To replace it, run explicit calibration
or choose a fresh plan directory.

`Receipt.planSource` reports `bundled`, `local`, `cached`, `explicit` or
`fixed`. Without evidence the reference runs first. `baseline` describes
initial loading. For visible graphs, dense generation and Core AI assets, inspect
`decision.coldStart` and `decision.coldStatus` for the separate
[analytical policy](EDITABLE.md#placement-without-a-timing-plan).
For [stateful estimates](STREAMING.md#forecasting-a-fresh-sequence), inspect
`candidate.state` for the initial reservation and owner. `boundaryOnly` marks
a descriptor estimate with unknown compute. `unqualified` contains diagnostic
alternatives outside the ranking. A cold recommendation never establishes
a measured latency, energy saving or device assignment.
For a [Core AI comparison](STREAMING.md#program-selection-without-samples),
`decision.programTrial` records synthetic timings, exclusions, integer input
use, observed dynamic output bytes and the minimum reuse count.
`inferredIntegerInputs` maps generated ports to a basis and safe inclusive
ranges. Explicit rules are omitted. For an editable graph, `indexRanges`
instead describes the accepted external integers before input packing. Check
`decision.route` to see whether the candidate actually ran.
A generation receipt identifies the starting route. Follow `decision.transfers`
in order for completed moves. `Generation.continuation` and the graph session's
`status?.continuation` describe the latest priced transfer, including a declined
one. `logicalBytes` describes the current copy and `projectedBytes` the
state used to forecast later work. Editable handoffs report `sourceCapacity`
and the committed `targetCapacity`. Only `movedMS` on a completed move
records a transfer duration.
`collecting` keeps the reference active. `deferred` indicates resource pressure
or an unavailable store or lock. `invalidSamples`, `calibrationFailed` and
`installFailed` distinguish setup failures. Failed explicit plans throw.
Always check `decision.calibrated` and `decision.objective` as well. A
matching table can lack a particular shape or power measurements.
`LoadOptions.calibrationPower` accepts a `Calibrator.Meter` during enrollment.
The CLI equivalent is `--power-file` with an already running log. The engine
does not start any sensor or helper. During automatic preparation a missing
reading or reader error leaves the validated timing available. Cancellation
still aborts preparation. Explicit calibration propagates reference reader
errors. Supplying a power source later does not upgrade a cached latency-only
table. To use newly measured energy, install a matching table or recalibrate
explicitly and reload the model.

### Local opt-in

No collector exists by default. An application can explicitly authorize
in-memory collection when neither a plan nor bundled samples are present.
Keep the collector private to one model and one consenting user. Call
`stop()` to discard examples and close it. Do not opt in for requests
that cannot be processed again.

```swift
let session = LocalLearning(maximumBytes: 8 << 20)
let options = LoadOptions(learning: .local(session))
var model = try await Adaptive.load(model: packageURL, goal: .performance, options: options)
// Use model normally. On an idle maintenance path after distinct successful calls
if await session.ready {
    model = try await Adaptive.load(model: packageURL, goal: .performance, options: options)
}
```

For each of at most four classes this stores the first completed reference
input and a distinct check input. Arrays use Swift value semantics.
Function inputs are copied. The budget limits retained tensor, token and
audio payloads. Extra allocations such as temporary conversion buffers are
separate. No timer or replay runs in the foreground call. The next dynamic
load with the same collector consumes complete pairs and discards any
remainder. It runs each example in its own fresh inference state. The
original handle and any requests in flight keep their old route table.
Release unused handles before preparing large models, or share a
`ProgramStore`. Cancel an already started load separately. After consuming
the samples the collector is closed even if calibration fails.

Local plans record request classes, candidates, timestamps, measurements
and per-batch random nonces. They store neither raw request content nor
reusable hashes of private samples. Automatic failure details are reduced
to categories. Use the explicit calibrator on public fixtures for more
detailed error analysis. Keep the plan directory private because shapes
and timings can be sensitive.

## Package recognition

| Source | Requirements | Initial uncalibrated execution |
| --- | --- | --- |
| `.aimodel` file or directory | Exposed function descriptions and compatible NDArrays | System default, CPU for guarded mutable updates, or an allowed explicit `preference` |
| Directory with `adaptive-graph.json` | Named reference, equivalent stateless implementations, per-asset fingerprints | The manifest's reference |
| [ONNX file](EDITABLE.md#supported-onnx-contract) | Synchronized Float32 features or integer indices, one data output, optional validated attention or recurrent state ports | Host, or a pinned graph route |
| Directory with [`adaptive-tensors.json`](EDITABLE.md) | Named operations, inline Float32 or adjacent Safetensors weights | Host, or a pinned graph route |
| Single [Safetensors file](EDITABLE.md#external-and-embedded-weights) | Embedded version 2 graph and exact parameter inventory | Host, or a pinned graph route |
| Directory with [`adaptive-encoder-decoder.json`](ENCODER-DECODER.md) | Two editable programs and a typed prefix or cross-attention connection | Host encoder, host decoder and private per-request state |
| Directory with `echo-model.json` | Verified ASR export, tokenizer, embedding scales, audio encoder and mutable decoder | System encoder, neural-engine decoder preference on hosts exposing one, greedy prefill |
| Directory with `config.json` | Supported dense Qwen2, Qwen3, Llama or Mistral configuration, tokenizer and Safetensors file or shard index | Accelerate projections and paged CPU KV |

The importer owns each architecture's semantics. An unsupported configuration throws. Treat model packages and calibration inputs as trusted application assets. Supply a separate digest pin to detect replacement. A checksum stored beside a file checks internal consistency only. The runtime checks paths, sizes and digests before loading. Keep the underlying files immutable throughout use.

### A single program

```swift
let model = try await Adaptive.load(model: assetURL, goal: .performance)
let call = try Evidence.read(FunctionCall.self, at: inputURL)
let inference = try await model.call(call.materialize())
let outputs = try inference.output.mapValues { try TensorValues($0) }
```

Applications with existing Core AI NDArrays should pass `FunctionInput("main", ["x": array])`. The optional JSON transport accepts `float16`, `float32` and signed or unsigned 8, 16, 32 and 64-bit integers (`int8` through `int64` and `uint8` through `uint64`). JSON numbers must fit the transport exactly. For both 64-bit integer types use magnitudes below 2⁵³. Native NDArrays retain the full integer width. Shape and element count must agree. For a program taking a two-element vector named `x` a request looks like this.

```json
{"entry":"main","inputs":{"x":{"dtype":"float32","shape":[2],"values":[0.5,-1]}}}
```

`adaptive-inference inspect` reads public program summaries. `run MODEL CALL.json` returns named outputs. An individual function call accepts stateless entries. For mutable buffers use a [native session](STREAMING.md#opaque-core-ai-assets). The importer excludes the system and Neural Engine preferences before specializing a program with a guarded mutable slice update.

Use `model.programInference` for [feedback, vocabulary and native shape evidence](COREAI-INFERENCE.md).
The default `inspect` does not specialize the asset. Add `--unit cpu` to
inspect the loaded interface without running inference. A supported
version 0.2 language export directory selects its main tensor program.
`LoadOptions(coreAIComponent: .embedding)` selects the separate embedding
program. Pin the component digest returned by `inspect` for that role.

An exporter may describe prefill and decode entries, feedback ports, zero initialization and a step limit in [`adaptive.sequence`](STREAMING.md#declared-explicit-feedback). Interactive clients can then use `sequenceSession()`. Pass a [complete request](STREAMING.md#scheduled-whole-requests-on-declared-assets) to qualify and schedule it by shape and continuation count.

```swift
let result = try await model.call(.recurrent(prefill: inputs, decode: [step1, step2]))
```

The declaration contains no device policy. Each closed request binds fresh state to one loaded program. The CLI and calibration samples use the same `adaptive.sequence/N` entry and namespaced input keys.


### Discovering paths in one program

The application can use the same call above with a multi-function asset.
A trusted exporter can mark pure, equivalent parts in the asset's public
creator metadata. Set `adaptive.composition` to a JSON string.

```json
{"version":1,"entry":"extract","parts":["finalise","encode","activation"]}
```

Here `extract(x) → score` is the reference. The model exposes
`encode(x) → features`, `activation(features) → mixed` and
`finalise(mixed) → score`. The author promises that a complete path in
this shared tensor namespace implements the reference. The parts are
unordered. No stage order, transfer table, devices or costs are supplied.
Public Core AI summaries expose function interfaces and operation counts.
They do not expose enough data dependencies to reconstruct an opaque graph.

Adaptive works backwards from the named outputs, checks every public
input and intermediate value has a consumer, and orders the selected
functions by dependency. A tensor can have several readers and only
one producer. For example, `gate(x) → scale` and `project(x,bias) → value`
can feed `join(x,value,scale) → result`. The two branches share `x` with
the residual. The executor awaits each function in dependency order and
retains a tensor only through its last reader. It checks types and shapes
using actual function descriptors and intersects the shape requirements
of shared inputs. Writable state and cycles are excluded.

For at most 16 declared parts the search admits up to 256 states, four
subgraphs of two to eight calls and 16 derived placements. The planner
tries uniform and mixed preferences alongside the original function.
When four or more calls exceed the enumeration budget, the search also
considers connected interior groups even when their calls are interleaved
with another branch. It prefers groups crossing fewer distinct named
values. Only full request timings can establish whether a split helps.
The ordinary device candidates remain available without this declaration.
An invalid composition declaration fails import.

Use `inspect` to list candidates. Names and compatible shapes alone cannot
qualify a path. Calibration compares outputs against the original function
on separate development and qualification inputs, then times complete
executions, including their boundaries. Only matching entry and shape classes
can use a measured path. A fixed composed route requires the corresponding
explicit `--plan`. An explicit `--unit` runs the original function. Unseen
entries and shapes continue on the reference. To use several assets or
explicitly rebind names, use a graph family.

### A family of equivalent graphs

An author can register prebuilt alternatives, including per-head attention, a static function derived from a dynamic graph, or a staged implementation of the same network. `adaptive-inference inspect FILE.aimodel` prints the fingerprint to use for each member. The family digest covers the exact manifest bytes. Example fields below use example digest names which must be replaced with actual digests.

```json
{
  "version": 1,
  "function": "classify",
  "baseline": "whole",
  "variants": [
    {"id":"whole","asset":"model.aimodel","digest":"MODEL_DIGEST","entry":"whole","unit":"cpu"}
  ],
  "pipelines": [{
    "id": "staged",
    "stages": [
      {"asset":"model.aimodel","digest":"MODEL_DIGEST","entry":"encode","units":["cpu","gpu","ane"]},
      {"asset":"model.aimodel","digest":"MODEL_DIGEST","entry":"readout","units":["cpu","gpu"],
       "bindings":{"features":"hidden"}}
    ]
  }]
}
```

You can omit `unit` and `units` entirely. Adaptive then uses the available
preferences detected on this host. A function without a unit keeps its
original ID for the system default and adds device suffixes for the other
choices. Pipeline routes append their per-stage preferences, in order.
An explicit list restricts that boundary. The runtime cannot infer a safe
split inside a closed program. Supply independently callable stages and
their tensor bindings.

The planner enumerates all combinations that fit its candidate budget.
For large open chains it tries uniform placement first, then a single
device change starting near the middle. At a restricted boundary it
uses the first listed alternative if the proposed unit is absent.
Those are candidates for qualification only. Explicit pipelines reserve
their full Cartesian product before open chains use the remaining slots.
Duplicate route IDs or oversized explicit lists reject the manifest.
A missing unit never changes the reference entry. All staged comparisons
include materializing intermediate tensors and waiting for both sides.

Each binding maps an input name in the next stage to an output of the preceding one. All boundaries must be complete, stateless and compatible in rank, type and dimensions. Each call waits for its result before handing NDArrays to the next function. Device-internal copying is opaque. The engine enumerates the allowed product, here six staged routes plus the whole graph. Pipeline length is bounded at 16, and the total family at 64 candidates. The reference is a single implementation. A family must have the same externally visible input and output contracts on each matching shape.

Only a qualified function can compete for a particular request class. A broken optional function leaves a diagnostic in `FamilyWorkload.failures`. An invalid digest rejects the package. Explicit selection such as `--route staged/ane/cpu` does not substitute a different implementation. Use a dynamic reference if unseen lengths must remain executable.

### An editable graph

File import and native Swift share `TensorProgram`. Construct
`TensorGraph(program: program)` to request automatic region generation,
or pass `generateRegions: false` to keep only the original route types.
`program.steps` contains the ordered executable operations. `program.analyze(rows:)`
checks the concrete shape. `program.inputs` lists the external ports in
declaration order. Multiple synchronous inputs become one internal matrix
and checked channel slices. `program.input` gives the name for a single port.
For a [supported file](EDITABLE.md), `Adaptive.load(model:goal:)` does this
automatically. Use `EditableModel(at:)` to inspect the IR before running it.

For both file import and `Adaptive.load(model: program)`, a live causal
graph can expose an [incremental session](STREAMING.md). Use
`handle.graphState`, `program.stateSchema` or the inspection JSON to see
the inferred slots. A closed sequence is a separate calibration class.
`receipt.residency` reports per-call materializations and device handoffs.
A nil value means this route supplies no such instrumentation.

The original `TensorGraph(inputWidth:steps:weights:...)` initializer keeps
its explicit device menu.
For example, the following two projections can share a single product
because they consume the same input. It takes no device directives to
make the engine compare CPU projections, MPS projections, partial placements
and one wider projection. Pass an initialized `MetalExecutor` to enable MPS.

```swift
func project(_ x: Matrix, left: Matrix, right: Matrix) async throws -> Matrix {
    let graph = try TensorGraph(
        inputWidth: x.columns,
        steps: [
            .init("lhs", .projection("a"), inputs: ["input"]),
            .init("rhs", .projection("b"), inputs: ["input"]),
            .init("sum", .add, inputs: ["lhs", "rhs"]),
        ],
        weights: ["a": left, "b": right],
        metal: try? MetalExecutor())
    let engine = try Adaptive.load(model: graph, goal: .performance)
    return try await engine.run(x).output.tensor
}
```

This example uses the uncalibrated `host` reference. Retain the graph, build
a separate `CalibrationSet<Matrix>` for each shape, call `Calibrator.fit`
with an output comparator such as `try $0.tensor.relativeError(to: $1.tensor) < 0.005`,
then pass the plan to `Adaptive.load`. The [rewrite tests](../Tests/AdaptiveInferenceTests/RewriteTests.swift)
exercise these calls and an independent FP64 attention reference. Short
test windows check APIs only. Use full calibration windows for ranking.

Specify an explicit `output:` to import unordered steps. The importer validates
all declarations, prunes dead branches and orders independent operations
deterministically. Omitting `output:` preserves the supplied execution order
and returns the last step. For a file-based example see [Editable models](EDITABLE.md).

`Dataflow.ordered(_:outputs:)` requires an explicit dependency between
successive uses of the same state. The ordered initializer can express a
known serial order. `analyze(specializations:)` propagates dimensions from
inputs and opaque results. Supply concrete dimensions for those dynamic
ports. Optional intermediate shapes are additional constraints. Its
per-step logical live bytes include the output before releasing inputs.
Dense MAC counts describe projections and attention. Opaque work is unknown.

`placements(on:limit:shapes:)` takes an ordered backend menu per value.
It co-locates state and nontransferable storage before exploring choices.
Small products are exhaustive. Larger products explore uniform preferences
and neighborhoods in the dependency graph under a hard candidate limit.
No preference creates an implementation that the caller did not offer.

`rank(_:costs:goal:uses:resident:shapes:available:transfer:)` consumes
one serial stage cost per implementation for this request class. A
directional transfer callback sees the cut, the two backends and the
source tensor size. Return nil for an unsupported direction. Include
conversion and synchronization once. Transfer staging is sequential.
Budget retained copies in stage scratch. The result reports execution,
transfer, amortized load, peak live plus simultaneous scratch, and logical
boundary bytes. Missing comparable energy explicitly selects performance
for the whole ranking. This is a screen, never a calibration record.

The returned `wholeIndex` identifies the lowest-cost feasible intact
placement in the supplied array. A host input binding still incurs its
transfer cost, but only compute nodes determine `isSplit`. Without an
intact comparator the corresponding index and comparisons are nil.
For each candidate, `comparison.improvement` is the net fractional saving.
A tie covers transfer but supplies no incentive to split.

For a latency objective, `transferBudgetMS` is the **total** time available
for transfers after subtracting the candidate's execution and amortized
load from the intact time. A negative budget loses even with free transfers.
The energy budget follows the same rule in mJ. For EDP the time limit is
the intact EDP divided by candidate mJ, minus candidate non-transfer time.
The energy limit holds candidate latency fixed instead. These limits
describe separate changes, so do not simultaneously spend both budgets.
A missing component makes the corresponding energy total unknown.
A stage that already measures packing and completion must declare zero
additional charge for those operations.

During unmetered enrollment, after both numerical gates, the tensor importer
can narrow more than four mixed projection placements. It alternates three
host and three MPS runs on a development example. Each MPS operation already
includes conversion and completion. The screen always keeps the cheapest
mixed estimate as a control. Other splits can be deferred if their estimated
cost exceeds the best intact placement and the observed ranges of the
differing operations are disjoint. Of the remaining splits, the four lowest
sums of stage medians and alternatives overlapping those ranges enter full
timing. Both original controls stay outside the split budget.
Expression reuse, missing observations or a power meter disable this screen.
Uniform routes, fused and layout variants, and Core AI regions are retained.
Deferred routes have no timing for that class. Only measured whole requests
can enter the automatic scheduler. Ordinary inference performs no profiling.

The planner identifies adjacent, unique projections sharing a source.
Shared expressions take priority over packing duplicate weights.
Projection fusion includes concatenating parameters and splitting the
result in each measured request. `Output.fusedGroups` counts invoked groups.
For attention the reference streams individual heads using up to 128
queries per tile. The planner also considers all heads, two at a time,
individual heads and 256- or 512-query tiles where they change the work.
The last tile keeps every key. Causal visibility uses the global query
offset. `maxScoreElements` bounds the temporary score array. A candidate
that cannot fit does not enter calibration. Admission checks current
available memory before submitting work. These are explicit storage checks.
The OS may allocate additional buffers. `maxPlacements` limits the number
of routes, including the host reference, to 16 by default for the original
initializer and 32 for the program initializer.

The program initializer can also pack independent projections into one
Core ML convolution at preparation time. Its prepared parameters are part
of the specialization. `Workload.bind` retains the selected implementation
through completion. Existing workloads inherit an adapter that calls
`admit` before dispatch and then delegates to `execute`. Implement
`residentRoutes(for:)` when readiness depends on shape. See the [generation
and cache contract](EDITABLE.md#from-operators-to-an-executable-route).

An importer can also supply `TensorGraph.Variant` for a prebuilt Core AI
implementation, including an isolated region with one input and one output.
A replacement must be contiguous and cannot hide an edge used elsewhere.
The package does not synthesize Core AI assets from arbitrary Swift code.

### Recurrent graphs

A caller can register a family of recurrent graphs via `SequenceWorkload<Input,Value>`. Each `Variant` pairs an artifact and preference with a `SequenceSession.Contract`. The latter identifies the two entries, the maximum number of steps, native state names, recurrent ports and optional immutable prefill outputs. `begin` binds the prompt. `next` sees the completed outputs from the preceding step and returns the next bindings or `nil` for early termination. `finish` consumes the last outputs. The callbacks never need to export an opaque native state. Caller-supplied closures must not share mutable session data.

Use a unique revision for the input adapter, classifier, and stop policy. The identity also covers program bytes, state contracts, entries and devices. Only enroll separately qualified artifacts. The generic recurrent loader blocks a mutable slice update with ANE or system selection before specialization. An optional candidate that fails to load is recorded in `failures`. Losing the reference aborts initialization. See the [non-language recurrence](../Tests/AdaptiveInferenceTests/SequenceTests.swift) and [causal layer](../experiments/Sequence/Inputs.swift).

```swift
let model = try await SequenceWorkload(
    revision: "bindings-v1", baseline: referenceID, variants: implementations
) { input in
    RequestClass("iterative", shape: input.shape, expectedSteps: input.steps)
}
let plan = try await Calibrator.fit(model, sets: sets, power: meter,
                                    excluded: model.failures) { value, reference in
    equivalent(value.value, reference.value)
}
let engine = try Adaptive.load(model: model, goal: .energy, calibration: plan)
let result = try await engine.run(input)
```

All choices are made before the first state write. The session, prefill, sequential waits and output conversion are part of the complete request cost. Per-stage timings are diagnostic. Only explicit portable state with a declared transition contract can cross devices.

### Speech

`Waveform` accepts non-empty finite samples or mono PCM16 WAV at 16 kHz. The current speech importer handles clips up to 30 seconds, with 800-frame encoder windows and immutable, quantized embedding weights. It recognizes the local Qwen3-ASR-1.7B export contract and its exposed decoder widths. Re-exporting the model with a different signature requires updating the importer.

```sh
"$BIN" transcribe "$MODEL" "$WAV" --mode direct --private --report default.json
"$BIN" transcribe "$MODEL" "$WAV" --mode direct --decoder ane
"$BIN" transcribe "$MODEL" "$WAV" --mode fixed --encoder system --decoder ane --prefill padded
"$BIN" transcribe "$MODEL" "$WAV" --mode fixed --encoder system --decoder ane --prefill overlap
"$BIN" transcribe "$MODEL" "$WAV" --goal energy --mode dynamic --plan plan.json --private --report result.json
```

The first command asks for system defaults for both programs. Specializing a large decoder can exhaust memory on a small computer. Use the guarded experiment driver for new assets. The second explicitly pins the decoder preference. Automatic mode compares qualified encoder and decoder preferences and prefill schedules for the same input class. Each utterance allocates fresh state from the function descriptor and keeps its decoder until completion.

Without `--decoder` the verified speech adapter uses the reference decoder plus eligible CPU and GPU alternatives. A non-reference pair with different preferences needs a matched same-preference control with the same prefill schedule and a gain over the reference. The adapter shares encoder programs and admits an additional decoder only with sufficient memory and stable operating conditions. It caches up to one extra preference. A plan with a unanimous metered winner can prepare that alternative when loading. Explicit `LoadOptions.preference` or `--decoder` keeps one decoder preference for the whole plan. With no measurements or samples, automatic speech stays on the reference. See the [package and placement guide](ENCODER-DECODER.md#packaged-speech).

The CLI's `--private` suppresses output data. A receipt still contains timing, machine class, dimensions and route details. For public fixture verification with `transcribe` or `generate` only, `--token-fingerprint` includes a SHA-256 digest of all generated little-endian Int32 token IDs. For speech it additionally reports `sequenceDigest` over the same IDs followed by `stopToken`. Neither fingerprint appears in a default report. The flag cannot be combined with `--private`. Treat a digest as linkable data.

### Pipelining causal producers

`Prefill.schedule` describes a causal prefix as a series of steps. `ready[i]` is the total number of live rows after producer i. Index zero is the prefix already in memory. The last value includes the suffix. `after` counts completed producers, `offset` and `take` refer to live rows, and `width` selects a compiled entry. An executor may submit the next independent producer while it consumes those rows. Always join the producer before reading its destination.

```swift
let steps = try Prefill.overlap.schedule(
    ready: [16, 104, 144], widths: [64, 16, 8], capacity: 256)
```

By default, the planner preserves padded call order. Only allow `canRewrite: true` after verifying that attention is causal, writes at aligned offsets overwrite padding, and no observer can use those slots before replacement. This option can spend existing tail padding earlier or bring forward a smaller entry. It preserves the padded multiset of widths. There is one decoder state per request. A cancelled producer or failed consumer cannot make its partial state available to the next request.

The speech adapter implements these contracts with a single outstanding encoder block, and waits for every decoder entry in order. `overlapMS` measures intersecting host intervals. It cannot establish simultaneous execution on specific hardware. The reported `prefillMS` is the time between the end of feature extraction and the end of prefill less the measured encoder intervals. It includes coordination and exposed prefill work. Keep it separate from `overlapMS` when adding stage times. Direct and explicit fixed calls can exercise a route before calibration. Automatic calls select only among routes qualified for that input class.

### Text

`DenseDecoder` reads supported Hugging Face configurations and Safetensors.
`Qwen2` remains a source-compatible alias. The importer recognizes dense
Qwen2, Qwen3, Llama and Mistral with SiLU gated MLPs, RMSNorm and unscaled
full-width rotary embedding. It checks per-layer attention windows, head
sizes, Q/K normalization, biases, tied embeddings and the complete weight
inventory. For a graph with explicit shared and routed experts, use the
[editable MoE operator](MOE.md). The dense text importer rejects expert
checkpoints, custom code, quantized dense weights, scaled
RoPE and unrecognized configurations. The speech importer
has its own quantized contract.

Use `Prompt([1, 2, 3], maximum: 8)` to supply token IDs. Text entry also
requires compatible tokenizer rules. Supported paths include a subset of
ByteLevel BPE and SentencePiece-style BPE with byte fallback. No external
tokenizer code is executed. Chat templates and prompt formatting belong
to the application. `Generation` includes the token IDs, decoded text,
prefill time, individual decode times and optional residency counters.

The request class contains the original prompt length and maximum decode
steps after the first token. The stopping point can be earlier. The
`cpu/paged` baseline lowers the decoder body into the same streaming IR as
other graphs. `cpu/full` recomputes the prefix. `cpu/fused` and `mps/paged`
combine projections with host attention. Generated `sequence/` routes
can also hold recurrent state on Metal. The embedding and vocabulary head
stay on the host. Enrollment compares per-step logits with the independent
full-prefix implementation and requires token agreement.

Optional exported prefill/decode functions for the original full-attention Qwen2 contract are listed in `programs/index.json` as objects with `name`, `preference` and `digest`. The latter binds the corresponding `programs/NAME/program.json`. Its model identity, prompt length, capacity, precision and asset fingerprint must match. A separately trusted weights pin also requires a trusted index pin. The graph owns its exact prompt class and maximum capacity. Only compatible classes enter comparison. The CLI accepts these pins through `--digest` and `--program-index-digest`. To check a specific exported route, pass its identifier from a qualified plan to `generate --route`. Supply no route to let the scheduler choose.

## Calibration and failure handling

```sh
"$BIN" calibrate "$MODEL" sets.json --save plan.json
"$BIN" plan measurements.json --save imported.json
```

Omit `--save` to install under the current identity. `plan` takes a plain `Calibration` measurement table. The on-disk plan adds a version and content checksum. Explicitly loading a bad or stale plan fails. A damaged automatic entry is treated as a cache miss. `PlanDirectory` defaults to the current process's caches directory under `AdaptiveInference/plans`. For an isolated CLI test set `ADAPTIVE_PLAN_DIRECTORY`. This affects only the plan store. Library users pass a `PlanDirectory` in `LoadOptions`.

The scheduler tests eligible alternatives individually against the matched reference. It compares medians of whole-request cost and paired relative gains, including amortized setup where applicable. Ordinary selection requires a reduction above 3% on both summaries, a majority of wins, and median paired savings greater than the median absolute deviation. If the requested metric improves by less, an alternative may still qualify when it beats the reference on **both** time and measured energy in **every** paired round and the paired product passes the same margin. This second check requires complete per-round power data. Rank qualifying alternatives by the requested objective. A missing power measurement cannot be filled with a latency estimate. The paired test does not predict improvement on another workload. Validate the selected plan on independent inputs.

Automatic `speech-v4` extends qualification to alternative decoder preferences. Pinned `speech-v3` retains the `speech-v2` encoder gate and adds an overlapped prefill candidate. For each input class, compare the effective encoder rows to the system preference, excluding unused padding. Reject non-finite values, mismatched sizes and relative L2 of 0.005 or higher. Require exact agreement on generated token IDs and the stop token. Passing these tests qualifies a candidate on the supplied data. It cannot guarantee the same answer on every unseen utterance. Do not edit the revision on an old plan to migrate it. Repeat qualification with representative examples. `speech-v1` is only used in the experiments that reconstruct the earlier token-only study. `plan` can import a trusted measurement table. It validates consistency and cannot independently certify the provenance or numerical accuracy of external measurements.

The calibration input is a JSON array with one object per request class. Each object supplies disjoint, representative `examples` and `qualification` arrays. Speech takes paths relative to the list file. Graphs take the request objects above. Text takes objects with `tokens` and `maximum`. Keep an additional independent group for final evaluation.

```json
[{"examples":["dev-a.wav","dev-b.wav"],"qualification":["check-c.wav"]}]
```

For energy, supply a live, trusted, timestamped log with `--power-file`. The CLI ignores earlier records, checks ordering and coverage, trims the first 300 and last 100 ms of each window and requires at least ten samples. The included experiment uses `macmon pipe -i 100` under an exclusive host lock. No meter is started by the library. Apps can supply a `Calibrator.Meter` instead. The framework times complete cycles in rotated order, with at least 12 warmups, 450 ms of warming and 2 s per timed window by default. Faster implementations can repeat more full cycles. Power is averaged per window, then multiplied by that window's mean ms. Scores use medians of matched rounds. When the measured reference is feasible, compare each candidate with that reference before minimizing cost. A replacement needs a cost median at least 3% lower (strictly below 97% of the reference), a majority of paired wins and a median paired reduction above both 3% and the median absolute deviation of the reductions. A noisy lowest median cannot hide a consistent alternative. If none pass, retain the reference.

Calibration requires exact speech and generation token sequences. Native speech enrollment also compares the valid encoder embedding vectors with the reference at relative L2 below 0.005. Agreement on a few examples cannot certify a route for every utterance. Use a representative development set and keep an independent evaluation set. Graphs require matching keys, shapes, types and finite values, exact integers and relative L2 below 0.005 on floating outputs. Generated sequence routes must pass the same bound on each prompt and decode row against a full forward call. Numerical mismatches are attached to a request class. Initialization and execution failures can exclude a whole route. A class with no measurements cannot inherit another class's result. The public calibration API runs trusted candidates in-process. Use the isolated qualification tools before registering experimental assets that could terminate the host.

### When to split a graph

The editable tensor importer, the Core AI importer and graph families
provide a `Workload.graphExecutions` table. There is no model-name, route-ID
or sequence-length heuristic. A custom workload opts in with an entry for
each registered route and a `.whole` baseline. An empty table preserves
the general workflow scheduler. Pass the same table to `Scheduler` if
constructing the scheduler directly. No new fields are required in plan files.

| Execution | Meaning | Admission to automatic selection |
| --- | --- | --- |
| `.whole` | One complete function or a visible graph on one compute backend | Use the reference unless a measured alternative passes the ordinary paired comparison. |
| `.staged` | Separate function calls sharing one preference | Beat the feasible reference, the preferred intact route and the cheapest measured intact route. |
| `.mixed` | Compute stages with different backend preferences | Meet the same requirements and beat both the preferred staged path and the cheapest measured single-preference alternative, if available. |

Use the same shape, ordered input sequence and round for each comparison.
Partitioning requires a win in the effective objective itself under the
3% and variability rules above. For example, with hypothetical stable
latencies of 10 ms for the baseline, 8 ms for another intact function and
7.95 ms for a split, the 8 ms intact function wins. No latency or energy
result is inferred for an unmeasured class. A timed graph alternative with
incomplete energy coverage causes the entire comparison to use latency.
The system may execute a Core AI preference on different hardware internally.

Only complete request timings enter this decision, including input binding,
synchronization and returning the output. Do not charge estimated transfers
again. If load costs were supplied, a nonresident route also pays amortized
setup. The generic scheduler assumes one use unless given an estimate.
Already loaded models pay no further setup. A changed feasible set or cold
load triggers a fresh comparison. A rejected admission does not advance
feedback history. If all intact choices are unavailable, measured partitions
remain eligible without an inferred advantage over a missing control.

`receipt.decision.graph` is optional. Its `whole` field identifies the
lowest matched intact cost before the stability check. The `staged` and
`mixed` comparisons report the lowest-cost passing contender of each kind
or the lowest-cost rejected one. A rejected comparison names the first
control that blocked it. A missing comparison means there was
no corresponding contender or reference. `referenceCost` and `candidateCost`
use the effective goal's units. `medianSaving` and `medianAbsoluteDeviation`
are fractions. `accepted` covers every required comparison. A dynamic
decision can retain another qualified placement or start a trial. Read
`decision.route` and `graph.selected` for the actual selection. Screened
partitions cannot return through retention, trial or rollback. An explicit
fixed route bypasses comparison and still goes through admission.

### When a power sample spans many requests

The optional `ChipPowerLog` actor consumes an append-only, trusted JSONL file with UTC or offset-qualified fractional-second ISO 8601 `timestamp` and `chip_power` in watts. The client starts and stops its sampler independently. Existing records and a partial opening record are ignored. The log must stay open in place and the timestamps must increase. A measurement waits 220 ms for flushing, excludes 300 ms at the start and 100 ms at the end, and requires at least 2 seconds, ten observations and no gaps over 550 ms. If coverage is poor, discard the whole observation. Never substitute zero for missing energy.

For ongoing, serialized traffic an application can attach a sensor directly
to the dynamic engine. Keep the stream private to this engine.

```swift
let reader = try ChipPowerLog(logURL)
let options = LoadOptions(sharedPower: { try await reader.measure($0) })
let h = try await Adaptive.load(model: packageURL, goal: .energy, options: options)
// Use h normally, then inspect completed windows
let status = await h.powerFeedback()
print(status.observed, status.uncorroborated, status.missing, status.discarded)
```

With this option the engine uses the supplied power source both for bundled
preparation (unless `calibrationPower` overrides it) and for ongoing
observations of qualified energy choices. Pass `calibrationPower` alone
for setup-only use. The CLI's `--power-file` is for setup. Do not mix
a cumulative meter with `sharedPower`.

A usable window spans at least two seconds on one route and request
class, with at least 97% of its time occupied by model calls. Gaps over
60 ms, overlapping requests, differing routes or power conditions, and
inconsistent clock readings invalidate the corresponding evidence.
If a model reports variable work, the completed count must equal the
calibrated reference count. Mixed-length generations rarely meet that
condition. For those workloads use an attributable cumulative energy
meter or rely on offline evidence. The engine submits at most one chip
reading at a time. It keeps serving requests while the reader catches
up. `powerFeedback()` waits for an outstanding read and never turns a
partial interval into a valid window. A per-request receipt's `energyMJ`
stays empty for these chip readings.

For an application managing its own non-overlapping windows, the same
filter is available directly on a `Scheduler`.

For ordinary calibration, pass `power: { try await reader.measure($0) }` to `Adaptive.calibrate`. To adjust a sequence of recurring, homogeneous batches, use a `Scheduler` and the same reader. Pick one qualified route and hold it through each window. Run complete independent requests, warm outside the window, count completed requests, wait for the last result and capture both the wall and monotonic clocks. This is the feedback step after one valid window.

```swift
let window = try Calibrator.Window(start: start, end: end, ms: elapsedMS, requests: count)
let measured = try? await reader.measure(window)
let update = controller.observeSharedPower(decision, for: request, window: window, power: measured)
```

This submits one observation. For energy decisions using chip-wide readings,
`observeSharedPower` only counts a high-energy window toward a new trial if
the mean duration for the same work also exceeds its calibrated value by
more than 12%. The existing controller requires three consecutive regressions
and a qualified alternative. A reading with only higher energy breaks that
streak and returns `.uncorroborated`. A missing reading returns `.missing`.
During an active trial every valid reading is used for the rollback decision,
including one with faster service. `.observed` means the reading was passed to
the controller. `.ignored` means there was no active matching adaptive energy
decision. The caller retains the original measured values in its log.

This conservative filter can miss real energy regressions without a slowdown.
Use `observe(_:for:ms:mj:valid:work:)` for a reliable per-request meter, or
`LoadOptions.meter` for automatic observations during engine calls. Do not feed
the same work into both paths. Neither method changes a device within a session.

Await the reading before starting another window. Keep observations in submission order and keep power conditions, input mix, shape, state ownership and generation length consistent within a series. A system-wide power log cannot disambiguate concurrent users. A per-request `CumulativeEnergyMeter` is useful when a device supplies a reliable counter at request boundaries. Sparse wattage readings cannot replace such a counter. See `experiments/Sequence/Feedback.swift` for the measured window example and deterministic replay.

## Consecutive requests with different shapes

`Engine` records a placement only after the workload returns successfully.
The placement is the ordered list of stage names and backend preferences.
It holds no input data, model state or device trace. In a phase with multiple
calibrated request classes, the next dynamic decision can reuse the last
placement under the same goal. It still checks the **current** request's
resource and qualification constraints. Only resident choices on that
placement are eligible for this preference. Each choice must be the baseline
or pass the usual paired comparison with it.

When an alternative on the same logical stages would change devices, it must
beat the best such resident choice by more than 3% in every matched round.
Algorithms on a single placement may differ. The rule cannot restore an
excluded candidate, override admission, interrupt a trial or migrate state.
A sustained regression can still prompt a trial. The frozen policy uses the
original independent per-class choices.

Users of the lower-level `Scheduler` can call
`recordCompletion(_:for:)` once per successful execution, in completion
order. Do not call it on a proposed decision, a rejected launch or a delayed
power reading. Omitting it leaves adjacent-placement reuse disabled.
`Decision.switched` compares routes within the same request class and goal.
For adjacent placement changes, compare stage names and backends of
consecutive completed calls. A change of algorithm on the same backend
can count as a same-class switch without a placement change.

## Extending the engine

Implement `Workload` for a typed input and output. Declare an immutable `PlanIdentity` containing the content identity, implementation revision, current hardware profile and actual route definitions. Supply a safe baseline, `resident`, `classify`, `execute` and optionally `available(for:)` and `admit`. Assign each shape, phase and generation length a stable `RequestClass`. Do not include an expected answer in the decision key. The same `Adaptive.load(model:goal:mode:calibration:)` API works with application-defined workloads. `Calibrator.fit` accepts a task-specific equivalence check. The optional `screen` closure may reject a route for a specific request class before timing, for example on an intermediate-tensor error hidden by an unchanged label.

The controller compares the interval of the awaited model call (`executionMS`)
to the corresponding calibration interval. `elapsedMS` retains end-to-end
engine time and `schedulerMS` includes admission. Comparing the whole request
to an execution-only reference can trigger needless switches, especially for
small operations. The controller averages normalized latency in blocks of
`clamp(floor(minimum requests per calibration round / 100), 1, 1024)`.
For a full speech request the block usually consists of one call. Three
successive observation blocks must regress before a trial. Admission failures
are still handled immediately. Power and memory are never inferred from time.

The scheduler prepares resident scores once per plan, and recalculates
nonresident costs with the live reuse estimate. For power supply it checks
IOKit's change token on every admission and refreshes the value at least
once per second of active service. A missing or invalid token forces a live
read. Available memory, pressure, thermal state and low-power mode are
checked on every request.

A model may return `VariableWork` for a completed stage with approximately proportional per-unit time. Native calibration records the reference's mean actual units on examples, separately for each request class. A dynamic latency controller compares `executionMS - stageMS + stageMS * meanUnits / actualUnits` to the matched cost. The decision never depends on future output size. Invalid or missing observations for such a class are skipped. Older plans without this field use raw latency. The original duration remains in the receipt alongside optional `feedbackMS`. Unadjusted hardware energy measurements remain the only feedback for energy or EDP. Supply `LoadOptions.meter` or the generic overload's meter closure only for a trustworthy, cumulative reading in mJ.

Use `Dataflow` for explicit dependencies, `TensorGraph` for editable projections and attention, and `RouteEstimate` for planning split costs. Include setup, transfers and temporary storage. A pure expression can be reused within a request on the same backend. A `CrossAttentionMemory` belongs to one source and set of weights. Replace it when either changes. `MemoryBudget` accounts for the live KV allocations, not the whole process.

## Lifetime and recovery

- `ProgramStore` deduplicates preparation, reports reuse and returns immutable handles. `specialize` requests the system specialization without loading a named function. `prime` resolves functions. Apple controls persistence of this cache. `ArtifactStore` publishes verified builder results separately under a content key. Only application-supplied closures build new artifacts.
- Share a store explicitly to reuse handles across independent loads. A model handle keeps programs alive after LRU eviction. Calls on one program serialize across suspension points. A published asset, loaded function, route plan and mutable state have separate lifetimes.
- An optional `MemoryBudget` can be shared across `LoadOptions.stateBudget`, `SequenceWorkload`, `SequenceSession` and explicit `Program.makeState(for:budget:)` calls. It covers state exposed by descriptors, logical text KV, allocated host pages or full reservations for generated stream slots. A shared `MemoryBudget` can also be passed to `Adaptive.load(model: program, stateBudget:)`. Framework-internal temporaries and the full process footprint are outside the budget. A replacement prefill reserves its state before releasing the previous prompt. Admission can fall back before dispatch. If a race consumes the last space afterwards, execution fails without replay.
- Native states come from `Program.makeState(for:)`. A state object belongs to one program. A [qualified change of preference](STREAMING.md#changing-the-owner-of-a-core-ai-session) creates new state under the destination program and copies compatible arrays between completed steps. A failed submitted call poisons the affected state. Explicit KV can cross a declared compatible boundary. `SequenceSession` enforces prefill, reset and step limits.
- Only a pre-dispatch `AdmissionFailure` can trigger immediate reselection. Explicit routes propagate the failure. A submitted inference is never replayed. A measured regression can trigger a trial after three consistent observations, with a noise margin and rollback. After a switch the controller waits for three consecutive usable observations. Three missing measurements during a trial end it without attributing a speedup. If a previously slow route recovers, it can be tried again after at least six valid observations on the replacement and a new sustained regression. Without live energy readings, energy mode uses the calibrated table and admission feedback.
- Cache repair is opt-in. Only a cached ANE model for which **all** entries fail with the recognized Foundation lookup error is eligible. A description such as `nilError` without the original type is insufficient. The store checks memory pressure before and after acquiring the lock, reopens the entire family, then checks pressure again before attempting an intervention.
- A caller-supplied trusted helper can prime in isolation. Its temporary home also redirects `COREAI_JIT_CACHE_DIR` if configured. A successful helper exit still requires a successful reopen in the caller. Alternatively, an application can request targeted invalidation of an owned artifact. Active references may prevent deletion. Only one final reopen is attempted. The original error and action are retained. External assets, partial failures, resource errors and failed state writes never trigger eviction. No inference is replayed.
