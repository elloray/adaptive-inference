# Stateful inference in Swift

This is a guide to the implementation on the graph partitioning branch.
The new importers, kernels and session paths still need a native build,
numerical qualification and measurements. Earlier speech experiments do
not measure this code.

## Pick an entry point

For ordinary tensor calls, [`model.call(inputs)` and `model.stream()`](API.md#tensor-calls-and-streams)
resolve the public interface. The entries below provide additional control.

| Model | Operation | State owner |
| --- | --- | --- |
| [Editable graph](EDITABLE.md) or supported ONNX file | `call(.sequence(prompt:continuation:))` | One complete request, including every continuation row |
| Same graph with input arriving over time | `session()`, `prefill`, `decode`, `reset` | One actor per stream |
| Native Swift `TensorProgram` | `Adaptive.load(model: program)`, then `engine.session()` or `engine.run(.sequence(...))` | Same compiler and budget as file import |
| Dense language model | `generate(Prompt)` | New decoder state for each prompt |
| [Core ML model with state](#core-ml-models) | `call(.recurrent(prefill:decode:))` or `coreMLSession()` | A separate `MLState` for the full request or interactive stream |
| Core AI asset with native mutable buffers | `stream()` or `nativeSession(startingAt:)`, then named `call` | Per-session native arrays, with independent qualification for a change of owner |
| Core AI asset with [inferred](COREAI-INFERENCE.md) or declared `adaptive.sequence` | `call(.recurrent(prefill:decode:))` or `sequenceSession()` | One program per closed request, or a separately qualified interactive session |
| Core AI functions with an application-supplied feedback ABI | `sequenceSession(contract)` | Application declares the feedback mapping and step limit |

Ordinary `forward` evaluates all supplied rows from an empty history.
It never resumes a previous request. Use a session for incremental inputs.

For [shared and routed experts](MOE.md#execution), the two arms consume an
immutable activation. A phased schedule can confine the Core ML preference to
prefill and use Metal for all experts during decode. The same session owns
all KV buffers throughout both phases.

## A complete example

Save this model as `prefix/adaptive-tensors.json`. It combines causal
self-attention with an independent running sum. The two state slots are
derived from the operations and do not need names in a separate manifest.

```json
{
  "version": 1,
  "inputWidth": 2,
  "output": "result",
  "steps": [
    {"name":"attended","op":"attention","inputs":["input","input","input"],
     "attention":{"heads":1,"kvHeads":1,"width":2},"causal":true,"window":4},
    {"name":"sum","op":"cumulativeSum","inputs":["input"]},
    {"name":"result","op":"add","inputs":["attended","sum"]}
  ],
  "weights": {}
}
```

Inside an async throwing Swift function, use the same model for a closed
request and an interactive stream.

```swift
import AdaptiveInference
import CoreAI
import Foundation

let url = URL(fileURLWithPath: "prefix", isDirectory: true)
let model = try await Adaptive.load(model: url, goal: .performance)
let prompt = try TensorValues(shape: [2, 2], dtype: .float32, values: [1, 0, 0, 1]).materialize()
let next = try TensorValues(shape: [1, 2], dtype: .float32, values: [2, -1]).materialize()

let all = try await model.call(.sequence(prompt: prompt, continuation: next))
print(all.output["result"]!.shape)                 // [3, 2]
print(all.receipt.decision.route)

let session = try model.session()
let first = try await session.prefill(prompt, expectedSteps: 1)
let last = try await session.decode(next)
print(first.shape, last.shape)                     // [2, 2], [1, 2]
if let status = await session.status {
    print(status.position, status.storage, status.reservedBytes)
    print(status.residency.readbackBytes)
}
try await session.reset()
```

The expected first output row is `[2, 0]`. The only visible key at that
position is the first row. The cumulative sum also equals that first row.

The CLI accepts the closed request below in `call.json`.
For a graph with several external inputs, supply every port on each step.
In Swift use dictionaries keyed by the model's input names. In JSON use
`prompt/<name>` and `continuation/<name>`. The input lengths must match
within each group. Omit the entire continuation group for prefill alone.

```json
{
  "entry": "sequence",
  "inputs": {
    "prompt": {"dtype":"float32","shape":[2,2],"values":[1,0,0,1]},
    "continuation": {"dtype":"float32","shape":[1,2],"values":[2,-1]}
  }
}
```

```sh
adaptive-inference inspect prefix
adaptive-inference run prefix call.json --goal performance --report receipt.json
```

## What the compiler can prove

[GraphStateSchema](../Sources/AdaptiveInference/State/GraphStateSchema.swift)
walks the live, ordered graph. Every operation must preserve the causal
prefix. Fixed row counts, a live noncausal attention layer or convolution
that looks ahead disable incremental execution. Purely row-wise graphs
do not need a session. Inspect `model.graphState` or `editable.state`
before requesting one. The schema describes storage without allocating it.

| Operation | Retained data |
| --- | --- |
| Causal MHA, MQA or GQA | Per-layer keys and values at the KV head count. The current row participates exactly once. |
| Sliding attention | A ring per layer. Its visible window includes the current key. Logical positions continue across wraps. |
| Rotary embedding | Absolute position shared by the stream. Rotated keys enter the cache. |
| Causal temporal convolution | The required suffix of the input, bounded by dilation times kernel extent |
| Forward cumulative sum | One accumulator per channel, with inclusive or exclusive output |
| Forward RNN, GRU or LSTM | Hidden vector per layer, plus a separate cell for LSTM |

For one attention layer with KV width `K`, a window of `W` and capacity
`T`, the private Metal storage is `8 × K × min(T, W)` bytes at Float32.
Without a window use `T`. The host rounds the retained rows up to a page
boundary, with at most 16 rows per page. Use
`try schema.bytes(capacity: n, storage: .pagedCPU)` or `.privateMetal` for
a checked estimate across all layers. This accounts for managed mutable
buffers. Model weights, transient activations, the caller's tensors and
driver allocations are separate.

A dynamic ONNX [Attention](https://onnx.ai/onnx/operators/onnx__Attention.html)
may expose all four past/present key and value ports. The importer accepts
the causal six-input form with an omitted mask and three outputs. It checks
single ownership, shape `[1, kvHeads, dynamicTime, headWidth]`, lack of other
readers and agreement with every live state slot. Adaptive takes ownership
of these ports. Only the data tensors remain in the public call. Sessions
begin empty. Importing arbitrary external cache contents and exporting
private history are outside this contract.

A forward ONNX RNN or GRU may expose `initial_h` and `Y_h`. For
[LSTM](https://onnx.ai/onnx/operators/onnx__LSTM.html), both hidden and cell
pairs must be present. Each is Float32 with shape `[1,1,H]` and the declared
hidden size. Inspect `slot.recurrentPorts` for the original names. A new
session starts from zeros. The data result is the sequence output. These
ports cannot be externally seeded, exported, shared or read elsewhere.
A graph that declares feedback must provide pairs for every live writer.
A dynamic graph without explicit feedback can infer all its slots instead.

The ONNX [RotaryEmbedding](https://onnx.ai/onnx/operators/onnx__RotaryEmbedding.html)
adapter supplies a shared `[1,S]` Int64 position input only on a dedicated
edge into the operator. Inspect `editable.managedPositions` for its name.
Positions are always contiguous from zero. The shortest table bounds the
session independently of any sliding window. The interface does not accept
padded, externally offset or reordered positions.

For a graph already in memory, provide distinct `FunctionInput` values
with the same shapes and horizon. Use a digest of the sample sequence
to identify the calibration set.

```swift
let sample = try CalibrationSet(
    examples: [example], qualification: [heldOut], sequenceDigest: digest)
let plan = try await Adaptive.calibrate(model: program, samples: [sample])
let engine = try Adaptive.load(model: program, goal: .performance, calibration: plan)
let result = try await engine.run(request)
```

## Admission, lifetime and qualification

- `session(capacity:)` sets an upper bound. An explicit `expectedSteps`
  reserves exactly prompt length plus that count and caps this request.
  Zero means prefill only. With neither bound, the initial reservation
  allows up to one extra tile, subject to the budget. It must leave
  space for at least one decode. A full stream can grow up to its true
  position limit. Growth normally doubles capacity, falling back to a
  smaller increase under pressure. No previous input is replayed.
- CPU growth preserves existing pages and charges the increase before
  writing the next token. Private Metal buffers use a
  [buffer copy](https://developer.apple.com/documentation/metal/mtlblitcommandencoder/copy(from:sourceoffset:to:destinationoffset:size:))
  for each growing plane. K and V have separate offsets. Wrapped rings
  already span their windows and stay unchanged. Both layouts count
  against the state budget until the copy completes and the new state
  is published. If admission fails, the prefix stays valid. Retry the
  same input after freeing memory. Explicit bounds never grow.
- Inspect `session.status` for current `capacity`, `reservedBytes`,
  `growths` and `stateCopyBytes`. The latter counts logical bytes copied
  on the device while growing state, separate from activation readback.
  `maxSessionRows` and `promptChunkRows` describe the independent position
  and tile limits.
- A closed `sequence` can be longer than a single `forward`. Its
  `maxCollectedRows` covers the whole prompt and every continuation row.
  Combined external inputs and visible outputs are limited to 64 MiB per
  collected request. The session, rotary-table, state and available-memory
  limits also apply. This is a logical I/O limit, not a process memory cap.
- A session prepares the prompt chunk size, any shorter tail and any
  required single-row specialization before the first write. Each call consumes a
  whole prompt or one continuation row. A new prefill replaces the old
  request only after success, so both reservations may briefly coexist.
  Use `reset()` first to release the old request when space is limited.
- Each write completes on one owner. Eligible [editable streams](#adapting-to-an-unknown-horizon)
  and [Core AI sessions](#changing-the-owner-of-a-core-ai-session) can
  transfer ownership between completed writes.
  Interleaving different sessions is supported. Overlapping calls on one
  session fail admission. Invalid inputs are rejected before mutation.
  Failed partial writes require a fresh prefill. The engine cannot replay
  a partially executed request on a different device. Backend execution
  failures temporarily exclude a measured route for later requests of
  that shape. Invalid input and cancellation do not penalize the route.
- Calibration uses [disjoint examples and checks](API.md#calibration-and-failure-handling)
  with the same `sequence` structure as the CLI call. It compares each
  output row with an independent full-prefix evaluation of the same IR.
  The same control checks the deployed baseline, the other routes and
  the final complete cycle of every timing round. Each row must have
  relative L2 error below 0.005. If the untiled CPU reference cannot fit,
  calibration cannot qualify that class. A timed growing-prefix recompute
  candidate is only available for closed requests within `maxRows`.
  Interactive calls never retain inputs to implement replay.
- Ordinary forward, prefill alone, each known continuation length and an
  open stream are distinct request classes. A prefill-only measurement
  cannot qualify decoding. An open stream uses the baseline without
  matching evidence. Selection may change on a new request.
  Interactive latency feedback sums service intervals, excluding the gap
  between calls. It does not infer a continuous power window. The same
  engine discards any partly collected shared-power window interrupted
  by an interactive step.
- Model samples or an installed matching plan can drive automatic selection.
  Local learning from application requests is opt-in. The framework needs
  trusted power observations to optimize energy. Otherwise it reports the
  latency fallback or an unmeasured baseline.

## Forecasting a fresh sequence

These commands load model information without predicting or calibrating.
The Core AI command opens a program and can perform device specialization.
It reads a named `FunctionCall` fixture locally. The text command reads
the visible decoder and skips optional pre-exported variants.

```sh
adaptive-inference estimate prefix --rows 128 --steps 16 --uses 32
adaptive-inference estimate prefix --rows 128 --steps open
adaptive-inference estimate TEXT_DIRECTORY --rows 128 --max 17 --uses 32
adaptive-inference estimate feedback.aimodel --call feedback-call.json
```

```swift
let sessionPlan = try await graph.estimateSequencePlacement(
    promptRows: 128, expectedSteps: 16, expectedUses: 32)
let textPlan = try await decoder.estimateGenerationPlacement(
    promptTokens: 128, maximum: 17, expectedUses: 32)
let closedPlan = try await model.estimatePlacement(for: functionInput)
let selected = sessionPlan.recommendation
print(selected.route, selected.state?.stateBytes as Any, selected.switchCost as Any)
```

Use `ModelHandle` for each model above. During execution, the actual route
is on `receipt.decision` or `session.status?.decision`. Forecasting never
reserves KV, submits inference or changes the engine's history. A manual
forecast ignores timing evidence. Normal dispatch gives installed plans
precedence and honors explicit modes and learning settings.

- **State.** [StreamCosts](../Sources/AdaptiveInference/Scheduling/StreamCosts.swift)
  uses the same workspace and state admission calculation as binding. Every
  request pays for a fresh reservation. Repeated shapes reuse structural
  work only when capacity and workspace still match. Refresh residency on
  every decision. Executable reuse affects only setup.
  `stateBytes` includes padded CPU pages or Metal rings and other state.
  `kvBytes` isolates K and V. With `n` rows and effective window `w` clipped
  to `n`, a layer reads `w × (2n − w + 1) / 2` logical KV rows, including
  the current key. Storage uses KV heads and arithmetic uses query heads.
  These are logical bytes. No physical bandwidth or device share is inferred.
- **Transfers.** Price each prompt tile, tail and continuation schedule.
  Count one host or layout materialization per value and destination view.
  Charge submissions separately from a prior of 65,536 relative units
  per executor transition, including host input and output fences.
  A device view can avoid a copy and still require synchronization.
  Each forecast assumes one owner throughout. The online policy below
  prices an explicit transfer separately. Prompts never share live state.
- **Generation.** The first token uses the last prompt row. The cost includes
  CPU embedding, final normalization, vocabulary projection and up to
  `maximum - 1` single-row calls. Completed lengths can lower the predicted
  work while the original maximum still determines capacity. Single-owner
  service times use a common decode count and exclude routing checks.
  A first-token stop informs length only. Mixed runs cannot supply timings
  for a single owner. Open sessions price only prefill and initial capacity.
  Closed and interactive histories are separate.
- **Promotion.** The [forward safety gates](EDITABLE.md#what-happens-on-a-real-request)
  also apply to known horizons. Two generated sequences use fresh private
  state and compare each row to untiled host execution. Text checks use
  in-range synthetic IDs, recompute full-prefix logits at each position,
  require relative L2 below 0.005 and exact greedy tokens, and continue
  through synthetic stop tokens. This can delay the request triggering a
  check. Comparison budgets cap total rows at 65,536, continuation at 4,096
  steps (128 for text), estimated host work per reference series at 2³²
  units and reference scratch at the smaller of 128 MiB and a third of
  available memory. Oversized or failed checks leave the reference active.
- **Opaque programs.** [ProgramCosts](../Sources/AdaptiveInference/Scheduling/ProgramCosts.swift)
  uses public descriptors. It separates native state, old and new feedback,
  read-only retained outputs, external bindings and visible response retention.
  `boundaryOnly` excludes hidden compute and driver scratch. A first estimate
  leaves dynamic output sizes unknown. Later decisions can include observed
  public extents for the exact input class. A declared composition can expose additional submissions and
  preference changes under `unqualified`. No speculative preferences are
  opened for this calculation. Descriptor equality alone cannot qualify
  an alternate implementation. A family uses its declared reference.
  `nativeSession().stateCost` and `sequenceSession().stateCost` describe
  the current owner. `NativeGraphSession.estimatePlacement(for:)` prices
  a fresh start and `SequenceSession.estimatePlacement(expectedSteps:)`
  prices a complete sequence on the reference program. Replacement needs space
  for both prompts until publication.

The coefficients are uncalibrated. All values are structural estimates.
Use real paired timings and a trusted power source for latency and energy claims.

## Adapting to an unknown horizon

Use `model.session()` without `expectedSteps`, `model.stream()` on an
editable graph or dense `generate` with a token limit. The current policy
applies to dynamic, uncalibrated requests starting on the reference path.
An installed plan, fixed or frozen selection, disabled learning and
application sample collection keep their existing behavior.

- **Learning the tail.** The engine keeps up to 16 completed lengths per
  prompt shape and limit, for up to eight classes. Successful generation,
  reset, successful prompt replacement or reaching the stream limit closes a
  sample. Dropping an open session early supplies no completion. When the
  next row arrives, discard histories that ended at or before this point.
  Require three remaining observations and use their lower quartile, capped
  by the current limit. The engine retains counts and timings only.
- **Checking an alternative.** After three rows, periodically compare the
  median of up to five recent append times with a checked alternative.
  User pauses and shared text output work do not count. A first comparison
  requires at least six predicted remaining steps and 2 ms of predicted
  work. Up to four attempts per engine can run synchronously. Two generated
  prefixes exercise ten steps each. The private CPU session starts with
  room for three decode rows. At that boundary move directly to Metal
  with room through row eight and then back to the CPU through row ten.
  A saturated window can admit a larger logical capacity for the same
  bytes. The live application allocation need not have ten spare rows.
  Check each row against full host
  execution with relative L2 below 0.005. For text, check full-prefix logits
  and require exact greedy IDs. Small budgets, incompatible schemas, failed
  checks and resource pressure can prevent exploration.
- **Moving the state.** Allow 15% headroom on target time and increase
  projected cost as the live prefix grows. Estimated remaining savings
  must exceed 1.5 times the estimated move cost. The latter includes a
  direction-specific measured copy and fence, adjusted for live bytes
  and previous transfers. Charge any excess time for the first resumed step
  over the target's usual step once (`resumeOverheadMS`). Add the outbound
  comparison cost amortized
  over completed requests weighted by the recent fraction reaching this
  decision point. The length window does not cap the reuse count.
  The [FP32 transfer](../Sources/AdaptiveInference/State/KVTransfer.swift)
  covers all live slots in one batch-one stream. Copy occupied K and V
  planes, cumulative sums, RNN/GRU hidden vectors, LSTM hidden and cell
  vectors and the live causal convolution suffix. A chronological suffix
  can require two blits across the ring boundary. Preserve the absolute
  cursor. Reserve both owners and staging together, then publish only after
  the fence. A failed transfer leaves the source usable. Failed writes are
  never replayed. A cursor alone needs no transfer.
- **Growing at a handoff.** At a full boundary reconsider the owner before
  growing locally. Keep at least the existing capacity and admit enough
  space for the priced interval, capped by the session limit. The forecast
  relies on at most one extra prompt tile beyond the current position when
  more space is needed. Copy only occupied rows. Locate V by the destination
  Metal capacity on upload and by the source Metal capacity on download.
  A combined move increments `growths` if capacity increases. The copy
  contributes to `migratedBytes` only. An unaffordable move falls back to
  ordinary growth and can be reconsidered after backoff.
- **Feedback.** A session may move out once and return once. A return or
  two successive outbound runs saving at most 3% after transfer suspend
  further outbound moves for that class. These comparisons use observed
  service time and a projected counterfactual. They do not prove speedup.
  Energy objectives fall back explicitly to latency without trusted power.

`GraphSession.Status` reports the current route, `migrations`,
`migratedBytes` and `migrationMS`. `Generation.transfers` lists completed
moves in order. Each entry gives the target, completed decode steps,
predicted remainder, `logicalBytes` copied, `projectedBytes` used for
the future read estimate, `sourceCapacity` and `targetCapacity`, estimated
cost including `amortizedCheckMS`, estimated savings and actual `movedMS`. The latest
priced proposal is available as `continuation` even if it did not move.
`Generation.routingMS` includes checks and transfers inside the decode loop.
End-to-end latency includes that work.

## Program selection without samples

A dynamic `Adaptive.load(model: url)` with the default bundled learning
policy, no plan and no samples starts on the reference preference. After
three completed reference observations for an exact class, a later call
can pay for specialization and four rotating comparisons on synthetic
inputs. These are local to the model handle. They can delay that call.
Fixed or frozen selection, installed plans, disabled learning and application
sample collection do not take this path.

The [probe](../Sources/AdaptiveInference/Scheduling/ProgramProbe.swift)
uses the actual rank and dimensions of each public input, including a
different shape at each decode step. For dynamic outputs it requires
consistent observed dimensions and scalar types at every public port.
Variable extents for the same key retire the comparison. The normal call
does not retain user tensors for a retry. The combined synthetic inputs
and public outputs are limited to 8,388,608 elements and 32 MiB, with
additional live memory checks. Closed probes allow up to 32 continuation
steps. Larger requests can still use the reference or a qualified plan.

The [search](../Sources/AdaptiveInference/Scheduling/ProgramSearch.swift)
checks available CPU, GPU and ANE preferences plus at most one declared
stateless composition per staged or mixed form. Mutable `slice_update`
programs use the guarded CPU reference and may compare GPU only. A
declared family can compare its reference against up to seven variants,
including a static function for the current shape. A sibling function in
the same specialization can be inspected without another load. Mismatched
shapes do not take one of the seven comparison slots. Oversized menus
compare only intact variants across up to seven asset and preference pairs. An undeclared second asset is never treated as an
equivalent implementation.

Each closed sequence starts with private state. Reject any failed call,
changed output shape or type, non-finite float, relative L2 of 0.005 or
more on any floating output, or unequal integer. Integer comparisons use
the full native width, independently of JSON. Mixed execution must beat
every valid intact and staged control. Require three wins in four rounds
and a median relative gain above both 10% and twice its median absolute
deviation. Observed reuse must cover preparation and comparison time.
Three recent real service times with less than 3% median improvement veto
continued use for closed calls. `decision.programTrial` describes the
synthetic comparison. `decision.route` identifies the actual selection.
A preference leaves physical device assignment to Core AI. Synthetic
timings do not establish an application speedup or measure power.

### Providing safe input domains

Floating probes support Float16, BFloat16 and Float32. An explicit integer
control on a floating port must be exactly representable in that format.
[Integer inference](../Sources/AdaptiveInference/Scheduling/ProgramIntegerInputs.swift)
uses the public model summary and concrete request shapes. It needs no
caller values. With a matching shape, a dynamic public output observed
on the reference can complete the signature.

| Evidence | Automatically generated controls |
| --- | --- |
| All operations treat integers only as data, including the supported comparisons and broadcast arithmetic | Values 0 and 1 |
| A direct `gather_nd` with a public floating table | One nonnegative interval per trailing index coordinate, limited by the matching table dimension and integer dtype |
| `gather_along_axis` with a single constant axis | The common nonnegative interval safe on every possible table axis |
| `reshape` or `broadcast_to` | The verified output shape after checking the element count or broadcast rules |
| `tile` | Positive integral ratios of output dimensions to input dimensions |
| `transpose` or `expand_dims` | The unique permutation or inserted singleton positions when unambiguous |

The structural rules below the first row require a complete, stateless
single-function interface, two public inputs, one floating output of
different shape from the floating input and a single operator. Only the
listed axis constant is permitted. For example, a `[12, 4, 7]` table,
`[5, 2]` indices and `[5, 7]` result give ranges `0...11` and `0...3`.
A summary with a hidden table or additional arithmetic cannot prove those
ranges. A [model-owned vocabulary](COREAI-INFERENCE.md#hidden-embedding-tables)
and a compatible token interface can establish a separate `vocabulary`
range. Output width alone cannot establish one. Adaptive never tries
an out-of-range lookup to discover a boundary.
`decision.programTrial?.inferredIntegerInputs` records the basis and
inclusive safe subset per generated port. These limits apply only to
synthetic inputs. [Editable index ranges](EDITABLE.md#indexed-inputs)
are enforced at the model boundary.

For other roles, provide a data-only `adaptive.probes` JSON string in
the asset's creator metadata, or pass `LoadOptions(programProbes:)` to
replace the metadata. Explicit rules take precedence for the named ports.
Use the actual function and port names on the reference asset. The
example values below apply only to a model with this contract.

```swift
let probes = ProgramProbes(
    inputs: [
        "step": [
            "ids": .range(lower: 0, upper: 255),
            "positions": .coordinate(axis: 1, start: 0)
        ]
    ],
    decode: [
        "step": ["positions": .position(prompt: "ids", axis: 1)]
    ])
let model = try await Adaptive.load(
    model: url, goal: .performance, options: .init(programProbes: probes))
```

```json
{
  "version": 1,
  "inputs": {
    "step": {
      "ids": {"kind": "range", "lower": 0, "upper": 255},
      "positions": {"kind": "coordinate", "axis": 1, "start": 0}
    }
  },
  "decode": {
    "step": {"positions": {"kind": "position", "prompt": "ids", "axis": 1}}
  }
}
```

`decode` overrides selected ports during continuation. Names refer to
public inputs. Axes and decode steps are zero based. Rules create only
comparison data. They never alter application inputs or choose a route.

| `kind` | Fields | Generated value |
| --- | --- | --- |
| `range` | `lower`, `upper` | Integer in the inclusive interval |
| `constant` | `value` | Same integer at every element |
| `coordinate` | `axis`, `start` | Coordinate plus start |
| `extent` | `input`, `axis` | Extent of another input in this call |
| `step` | `start`, `stride` | Start plus stride times the continuation index, zero index at prefill |
| `position` | `prompt`, `axis` | Original prompt extent plus the continuation index |
| `vector` | `values`, `stepAt`, `stride`, optional pair `prompt` and `promptAxis` | At most 64 indices. Advance one element by stride per step and optionally add the original prompt extent to it |
| `oneHot` | `axis`, `prompt`, `promptAxis` | One at the prompt extent plus step, zero elsewhere |
| `prefixMask` | Same as `oneHot` plus `masked`, `appendCurrent` | Zero for old positions and optionally the last column for a separately appended current value, `masked` elsewhere |

A port name cannot establish a hidden vocabulary size, a valid position
or the semantics of a mask. Use domains valid for the model. The generator
checks shapes, references, arithmetic overflow and exact representability
in the bound type, including integer-valued floating masks. Malformed
metadata disables exploration. Unsupported classes use the reference.

### Changing the owner of a Core AI session

Use `model.stream()`, `model.sequenceSession()`, an explicit feedback
contract or `model.nativeSession(startingAt:)`. The engine retains up to
16 completed lengths per prompt shape and contract for eight classes.
Reset, successful replacement, the sequence limit or release of a Core AI
session closes a sample. Counts, times, function identities, shapes and
types are enough to rebuild a synthetic prefix. The history never contains
application tensors or private state contents. The first eight decode
signatures include the actual extents of output-backed state. Generated
runs have to reproduce every stored extent on both preferences.
An incompatible public result, changed rank or unexpected growth stops
further moves.

After three consistent increments, [growth forecasting](../Sources/AdaptiveInference/Scheduling/ProgramGrowth.swift)
can extend a stable or linearly growing slot beyond the sampled steps.
After four comparable decode calls a changing public input dimension may
also follow the exact pre-step or post-step extent of a growing slot.
Rank prefixes and all other dimensions must still match. This comparison
never supplies a mask or position value. If later observations contradict
the projection, keep the current owner. Record the last matching step
to cap future forecasts for that class, without retaining a longer trace.

After three comparable completions with continuation, at most four
[stream comparisons](../Sources/AdaptiveInference/Scheduling/ProgramSessionProbe.swift)
per engine can run before a new prompt. Four paired rounds price full
service and decode separately. A whole-stream candidate must also match
the reference's public and internal tensors in an independent uninterrupted
run. The lower quartile of the recent lengths and observed reuse must
justify the cost before starting a new prompt on that candidate.

### Different owners for the first entry and continuation

For two connected functions of the same verified asset, the first function
may be an encoder or prefill. The name is immaterial. The automatic
interactive policy can nominate one pair from complementary phase times.
It then checks the first owner as an intact fallback, verifies the handoff
and every subsequent output and private state against an uninterrupted
reference, and retimes four full requests in alternating order against
the fastest intact control. The timers include the actual one-time handoff,
the first resumed decode and subsequent calls. Initial phase sums never
qualify a pair.

`programStatus?.decision.programTrial?.phases` describes this separate
comparison. `minimumUses` includes the preparation cost and extra margin
for the slowest observed handoff. The split must pass the usual paired
noise rule and the lower continuation-length estimate must cover the
compared prefix. On the first real decode, recheck the shape, exact
transport, power conditions and reservation headroom. There is no move
if the caller stops after the first entry. The destination stays fixed
for the rest of that stream. Its completed move has `afterSteps == 0`.
Two consecutive losses suspend this split independently of intact routes.
The policy never treats two arbitrary assets as interchangeable or claims
that prefill always corresponds to a separate encoder network.

### Moving an established stream

A change **during** a stream requires additional evidence. When the prefix
includes at least three decode steps, two synthetic sessions each move away from
the reference after the first step and return before the last. Compare
every public output and every visible host-side state array against a
separate uninterrupted control. Use the slower transfer time in each
direction and charge the first resumed decode's excess time separately
from steady steps. A [transfer](../Sources/AdaptiveInference/State/ProgramTransfer.swift)
requires the same verified asset digest, matching state semantics and
bounded, non-interleaved arrays with identical logical shapes and scalar
types. Native mutable buffers always receive separate storage. An explicit
feedback value is an immutable input until a new output replaces it. A
retained encoder result stays immutable throughout decode. Forward these
arrays only when both resolved descriptors agree and the actual strides
match the destination's preferred strides. Copy other values by logical
strides, preserving BFloat16 storage. Sub-byte packed state is unsupported.

A fully compatible group of retained values or dynamic feedback can keep
its reservation in the same session. Charge a partial match conservatively.
Reserve a separate successor before the first resumed dynamic write and
reconcile the grant with the observed padded output. The live transport
must match the qualified set of forwarded ports for that direction.
Scale migration by explicitly copied bytes, preserving the measured fence
and first-step penalty. Use the full logical prefix for future read costs.
Publish the new owner only after its next step completes. A failed copy leaves the old state intact. A failed submitted write is
never replayed. No driver-private cache or Core ML `MLState` is exported.

During decode use the same remaining-length, recent-time, 15% headroom
and 1.5× cost gates as editable streams. There is at most one outbound
move and one return. A return or two successive losses against projected
reference service suspend that candidate. Without power evidence the
decision explicitly falls back to latency. Read `await stream.programStatus`
or `await session.status` for the number of compared steps, transferable
bytes, per-direction timings, most recent proposal and completed moves.
`ContinuationDecision.forwardedBytes` and `copiedBytes` partition the
logical state. `additionalStateBytes` counts new padded reservations before
the successor write. It can differ from either logical byte count.
`stateCost` reports the current owner's reservation, including padding.
A direct `SequenceSession(program:contract:)` stays on its supplied program.

```swift
let stream = try model.stream()
_ = try await stream.prefill(promptInputs)
for input in continuationInputs {
    let output = try await stream.decode(input)
    if let status = await stream.programStatus {
        print(status.decision.route, status.steps, status.decision.reason)
        if let offer = status.continuation {
            print(offer.target, offer.estimatedMoveMS, offer.movedMS as Any)
        }
    }
    print(output.keys)
}
try await stream.reset()
```

The [policy cases](../Tests/AdaptiveInferenceTests/ProgramProbeTests.swift)
cover synthetic controls, integer precision and history isolation. The
[session cases](../Tests/AdaptiveInferenceTests/ProgramRoutingTests.swift)
use the existing `ADAPTIVE_FIXTURES` family and feedback assets. For the
optional native round trip, `ADAPTIVE_GATED_MODEL` points directly to a
small, existing `gated.aimodel` from the sequence experiment, with native
`kv` and public `x`, `slot` and `mask` inputs. This test expects a fixed
prompt and the gated decoder's appended-current convention. These names
belong only to the fixture. The library has no dependency on its authoring
tools.

```sh
python experiments/variants.py build/native-kv 32 gated
ADAPTIVE_GATED_MODEL="$PWD/build/native-kv/gated.aimodel" \
  swift test --filter nativeKVSurvivesBothPreferenceChangesAndRawCalls
```

The test compares each uninterrupted preference with the system reference,
then moves a private session to that preference and back. At least one round
trip must pass. If a preference already disagrees without a transfer, the
test requires its exclusion from the automatic plan. The same per-output
relative L2 threshold of 0.005 applies throughout. On the M4 validation host
the CPU control failed this check and the GPU preference passed.

The optional [growing attention case](../Tests/AdaptiveInferenceTests/GrowingCacheTests.swift)
uses a small asset with two different cache axes. It compares twelve
successive outputs to an independent scalar calculation, exercises a CPU
and system preference round trip, and changes the prompt length. To
prepare only this fixture, use a fresh destination in an experiment
environment with NumPy and Apple's Core AI authoring package.

```sh
python experiments/fixtures.py --growing-cache-only build/growing
ADAPTIVE_GROWING_MODEL="$PWD/build/growing/growing.aimodel" \
  swift test --filter growingAttentionKeepsEveryTokenAcrossTwoPreferenceChanges
```

The growing-cache fixture passed the two preference changes on an Apple M4.
A preference change does not establish physical device placement.

## Calibrating an unknown continuation length

For an editable graph, include at least two `sequence` calibration batches
with the same prompt shape and different **positive** continuation lengths.
Each batch still needs separate timed and qualification inputs. The ordinary
calibration first evaluates each exact length independently. If a candidate
and the host both pass at every length, Adaptive measures a separate
`open-sequence` class for this prompt shape. This optional pass can add
calibration time at model preparation. It never runs inside `decode`.

The pass uses the original examples in order, binds one public continuation
row at a time, and waits for each output without client think time. It
measures complete service time across this mix of requests. The compiler
receives only the prompt shape and uses the same growing state policy as
the open session. Each public row is checked against the untiled reference.
Recomputing from retained application inputs is excluded. To bound object
counts, the optional pass skips mixes exceeding 65,536 continuation input
and output tensor objects. A model with no eligible mix keeps its exact
classes. A prefill-only plan cannot authorize an open decode.

Inspect `session.status?.decision.continuationMix` or
`await stream.graphStatus?.decision.continuationMix` for the participating
lengths and the number of examples in each split. The cost describes this
measured population. It cannot predict the final length of an individual
request. The stored plan contains counts and class identifiers, without
token values. A missing mix or a route that failed a source class cannot
authorize an open-stream choice. A hard capacity that prevents one of
the measured continuations falls back to the host for that session only.
Bounded sessions with `expectedSteps` keep
using their exact class. Core AI sessions have a separate
[preference policy](#changing-the-owner-of-a-core-ai-session).

## Device residence

The CPU route uses Accelerate and paged state. Depending on the operations
and the host, additional routes may combine MPSGraph or generated Core ML
regions with host state or private Metal state. An eligible Metal route
keeps row operators, immutable parameters and all recurrent state on the
GPU side, with bounded command batches. For dense generation, the streaming
routes embed successive prompt tiles on demand and read only the final
hidden row for the vocabulary projection. They do not keep a prompt-length
array of embeddings. Eager comparison routes account separately for the
full activation set and tiled score workspace or fused projection scratch.
The compiler can also keep state on Metal
and run unsupported row operators on the host. A device preference permits
system fallback.

The planner also offers two-phase routes when it can keep state on the
same device. For example, `sequence/prefill-ane+metal` uses eligible
Core ML regions for prefill, then keeps all continuation rows in Metal
operators. `sequence/prefill-gpu+host` can use MPSGraph for the prompt
and Accelerate for the continuation. On both paths, stateful operations
have the same owner in both phases. Only immutable regions change.
A one-row tail of a prompt still uses the prompt schedule. These routes
are omitted for a known zero-step horizon. `Route.stages` describes
prefill and `Route.decodeStages` gives the continuation override, if any.
The scheduler compares the complete request with uniform alternatives.
A candidate is never assembled from the winners of separate phase timings.

When an actual edge connects a generated Core ML block and a compatible
Metal sequence kernel, `+metal-strided` is also considered alongside
`+metal`. The [layout policy](../Sources/AdaptiveInference/State/SequenceLayout.swift)
can consume Q, K and V in different orders and target the order needed by
the next region. Attention reads older rows from private state and current
rows from the supplied views. A separate append writes canonical KV rows
once, after attention. Window wraparound, grouped heads and the absolute
position use the same indexing as the row path. Rotary kernels, causal
convolution, running sums and supported binary operations also accept
strided activations. A row-only reader can veto a change to the writer.

The cost model charges the saved transpose separately from the extra
strided accesses. `stridedKernelBytes` is a structural estimate that counts
repeated logical reads. It cannot predict cache hits or bandwidth. A
`prefill-` route disables those layout overrides during the continuation.
No mutable state buffer is exposed as an external activation.

An activation has a completed producer and lazily materialized views.
[Shared Metal storage](https://developer.apple.com/documentation/metal/mtlstoragemode/shared)
backs MPSGraph in either order and Core ML in channel-major order. The first
device writer packs a host input directly into the requested layout. A later
change uses a Metal transpose unless one dimension is 1. Each view is
reused until its last consumer. A CPU reader materializes a host matrix.
The implementation checks the actual returned allocation when requesting
[Core ML output backings](https://developer.apple.com/documentation/coreml/mlpredictionoptions/outputbackings).
It copies the returned result if the framework chose another allocation.

`Receipt.residency` covers one completed request and
`GraphSession.Status.residency` accumulates through the last completed
step. A missing field means the execution supplied no counters.

| Counter | Meaning |
| --- | --- |
| `uploadedBytes`, `readbackBytes` | Logical activations crossing the host boundary, including host-backed projections and region calls |
| `deviceLayoutBytes` | Output bytes of explicit device transposes |
| `hostLayoutBytes` | Bytes packed or unpacked at a host boundary |
| `sharedHandoffs`, `crossBackendBytes` | Reads of a device result and logical bytes crossing executors, including repeated reads |
| `handoffs.directBytes` | Cross-executor reads using the original shared output buffer |
| `handoffs.copiedBytes`, `handoffs.reorderedBytes` | Edges from a fallback output, or other edges requiring a different view |
| `handoffs.crossings` | Cross-executor reads, regardless of layout |
| `fallbackCopyBytes` | Returned results copied into an Adaptive-managed device view |
| `sequenceSubmissions` | Explicit Metal sequence command buffers committed by Adaptive |

These counters exclude private framework work, weight upload and internal
memory traffic. They cannot establish zero-copy execution, physical bandwidth,
ANE occupancy or the number of kernels dispatched by Apple frameworks.

### GPU and Neural Engine handoffs

For a legal cut Adaptive can generate both a row-major GPU block and a
`-cs` MPSGraph block working directly in `[C,S]`. The latter uses `W @ X`,
reduces and normalizes over channels and scans over sequence positions.
Convolution and grouped attention also preserve the chosen axis order. Its
layout agrees with a dense Core ML `[1,C,1,S]` buffer. The two specializations
have distinct cache and route identities. A matching view can cross in either
direction without a second Adaptive buffer, even for multiple rows.

The structural estimate charges host packing, transpose submissions and
executor changes separately. A common order saves no synchronization.
The [activation store](../Sources/AdaptiveInference/Runtime/TensorResidency.swift)
checks actual buffer identity after the producer completes. It counts
a fallback copy before any subsequent reordering in the edge breakdown.
`deviceLayoutBytes` counts each actual materialization just once. Core ML
allows CPU fallback and both frameworks can use private storage internally.

For packaged Core AI graphs the [pipeline](../Sources/AdaptiveInference/Models/GraphPipeline.swift)
forwards `NDArray` values between calls. This does not expose internal
storage identity. The separate [binding example](../Sources/AdaptiveInference/Runtime/Bindings.swift)
uses [views over shared Metal buffers](https://developer.apple.com/documentation/coreai/ndarray/mutablerawview/init%28metalbuffer%3Abyteoffset%3Ascalartype%3Ashape%3Astrides%3Ainterleavelayout%3A%29)
with exclusive access during inference. Its array interface still stages
data on entry and exit. [Changing a live state owner](../Sources/AdaptiveInference/State/ProgramTransfer.swift)
preserves compatible immutable inputs and copies native state into a private
destination. The source remains available until the new owner succeeds.

## Core ML models

Give `Adaptive.load` a local `.mlmodel` with inline weights, an `.mlpackage`
or an `.mlmodelc` directory. The importer uses
[MLModelAsset](https://developer.apple.com/documentation/coreml/mlmodelasset)
for the default function. At the Adaptive boundary that function is called
`main`. Supply every named input, including optional ones. Inputs and outputs
must be Float16, Float32 or Int32 multi-arrays. Image, dictionary and sequence
features and calls to non-default functions are outside this adapter.

`adaptive-inference inspect MODEL` shows the input shapes and ranges, state
bytes, eligible compute configurations and a digest. A specification uses
its byte digest. Directories use the fingerprint of sorted member paths and
digests, rejecting links. Keep borrowed compiled directories unchanged for
the lifetime of the handle. Only a package needs a temporary compilation
directory owned by Adaptive. A caller-supplied compiled directory is never
removed. The optional byte limit bounds reading a standalone specification.
It cannot bound memory allocated inside the system compiler or driver.

```swift
import AdaptiveInference
import CoreAI
import Foundation

func stream(_ url: URL, prompt: [String: NDArray], row: [String: NDArray]) async throws {
    let model = try await Adaptive.load(model: url, goal: .performance)
    if let ports = model.coreMLInterface, !ports.states.isEmpty {
        // Closed requests are eligible for whole-request qualification.
        let result = try await model.call(.recurrent(prefill: prompt, decode: [row]))
        print(result.receipt.decision.route, result.output.keys)

        // Interactive calls have a separate, pinned owner.
        let session = try model.coreMLSession()
        _ = try await session.prefill(prompt)
        _ = try await session.decode(row)
        try await session.reset()
    } else {
        _ = try await model.call(FunctionInput("main", prompt))
    }
}
```

A `main` call starts fresh. A closed sequence invokes the same function
repeatedly with a private [MLState](https://developer.apple.com/documentation/coreml/mlstate).
The response keeps each step distinct under `prefill/` and `decode/i/`.
The CLI and calibration readers accept the same `adaptive.sequence/N`
transport as a declared Core AI sequence. Public sequence inputs are explicit.
The importer cannot infer the meaning of arbitrary masks or position tensors
inside an opaque model. It also cannot infer the number of tokens consumed
per call. `session.calls` counts successful predictions since prefill.

The system state stays with one model instance. There is no host readback of
its KV history. Public tensors are copied at the boundary, including strided
outputs. A replacement prefill reserves an independent state before retiring
the previous one. A failed prediction after decode starts invalidates that
session. Invalid bindings are rejected before the state update. Await reset
to return the state budget immediately.

The masks `system`, `cpu`, `gpu` and `ane` allow all units, CPU alone, CPU
with GPU and CPU with Neural Engine, respectively. A mutable program with an
uninspectable structure or a visible `slice_update` excludes both ANE-capable
masks as a precaution. An unavailable explicit choice fails. The default
baseline is `system` when allowed and `cpu` otherwise. A closed request can
select a qualified mask. An open session uses the baseline or a forced mask
for its lifetime. Core ML controls legal internal partitions.

Inspection walks the public
[model structure](https://developer.apple.com/documentation/coreml/mlmodelstructure-swift.enum)
including nested blocks and pipeline members. Counts can span functions
and conditional branches. The optional
[compute plan weights](https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n/estimatedcost(of:))
are relative estimates with partial coverage. Adaptive reports those separately
from measured latency, energy and qualification. They cannot establish actual
placement, traffic or speedups.

## Opaque Core AI assets

```swift
let model = try await Adaptive.load(model: assetURL, goal: .performance)
let stream = try model.nativeSession(startingAt: "prefill")
let first = try await stream.call(FunctionInput("prefill", promptInputs))
let next = try await stream.call(FunctionInput("decode", tokenInputs))
try await stream.reset()
```

Use the actual entry and input names from the asset. The first entry may be
omitted for one mutable function or an unambiguous resolved native start.
Within a program, all functions in a session must expose identical resolved
state descriptors. For multiple native entries without a resolved sequence, `stream()`
can resolve a unique match by input names, shape, dtype and state interface.
If several entries match, specify them with `nativeSession`. The scheduler
learns the continuation entry from completed calls.
Public state descriptors do not reveal internal operator placements,
masking rules or valid token positions.

When there is exactly one mutable function with a public result, Adaptive
can repeat it with native state. Each call supplies every non-state input.
No tensor is reinterpreted as a feedback edge. In this case `stream()`,
`sequenceSession()` and closed `.recurrent` calls all work without creator
metadata. The default 65,536 continuation ceiling bounds the transport.
It cannot establish a model's valid token positions. A model-provided
declaration takes precedence, and malformed declarations fail import.

For other interfaces, [automatic feedback inference](COREAI-INFERENCE.md#feedback)
can connect uniquely identifiable prefill and decode ports. It also covers
a single stateless entry with a directional prior/update state pair. Inspect
`model.programInference` for the source and any unresolved evidence.

### Declared explicit feedback

An asset author can embed a JSON string under `adaptive.sequence` in creator
metadata. The following example declares a maximum of 16 continuation calls.
These are model-defined interface names.

```json
{
  "version": 1,
  "prefill": "begin",
  "decode": "advance",
  "limit": 16,
  "links": {"prior": "next"},
  "retained": {"history": "prefix"},
  "zeroed": ["prior"]
}
```

```swift
let session = try model.sequenceSession()
let initial = try await session.prefill(promptInputs)
let following = try await session.decode(tokenInputs)
try await session.reset()
```

- A link maps a decode input to its updated output. By default the first
  function uses the same output name. Add `"promptLinks":{"prior":"seed"}`
  if its output is named `seed` instead of `next`. A retained input comes
  only from the first output and stays unchanged.
- Omit `zeroed` if the first function produces its own initial cache or if
  the caller supplies the initial binding. Named zero inputs require a
  compatible descriptor with a resolved shape on the first function. The caller cannot
  override a managed binding.
- Native state names come from the public descriptors. They have to match
  across both entries. Adaptive validates the declared names at import and
  checks shapes and scalar types before running a session.
- Use `model.sequenceContract` or `inspect --unit cpu` to see the resolved
  mapping. Supply `SequenceSession.Contract` to disambiguate unresolved
  edges or choose different semantics for a particular session.

An ordinary stateless calibration cannot qualify a native sequence. See the
[independent interactive checks](#changing-the-owner-of-a-core-ai-session)
for compatible programs and the limits on a change of owner.

### Bounded dynamic state

Public input and output lengths can change from step to step. Native
mutable buffers require one shape throughout a session. Adaptive intersects
the fixed axes on the producer and consumer descriptors before allocating
these buffers. For example, `[1, -1, 64]` and `[1, 128, -1]` resolve to
`[1, 128, 64]`. The [native binder](COREAI-INFERENCE.md#native-initial-shapes)
can also use compatible sibling functions and model-owned shape evidence.
Provide a missing native shape in `adaptive.sequence.stateShapes`,
`SequenceSession.Contract` or `nativeSession(startingAt:stateShapes:)`.

For explicit `links`, omit `stateShapes` to let the first returned tensor
bind unresolved dimensions. Each slot can keep its shape or grow on one
axis. The first increase fixes that axis. Later growth on any other axis,
shrinking, a changed rank or a changed scalar type fails the call.
`retained` tensors bind once per prompt. A zero seed needs a resolvable
input descriptor before the first call. Its size may differ from the
output-backed cache. Replacing a prompt resolves the slots independently.

```swift
let stream = try model.stream()
let result = try await stream.prefill(promptInputs)
print(stream.dynamicStateShapes)
let next = try await stream.decode(tokenInputs)
print(stream.dynamicStateShapes, await stream.stateCost as Any)
```

Before prefill, state costs include only fixed storage. A positive
`stateCost.unresolvedSlots` counts outstanding output-backed bindings.
Treat the state and peak estimates for a fresh sequence as lower bounds
while any slot is unresolved. The count drops to zero after binding and
returns to its initial value on reset. An explicit shape such as the
following pins the named feedback slot for the entire session.

```json
{
  "version": 1,
  "prefill": "begin",
  "decode": "advance",
  "limit": 16,
  "links": {"prior": "updated"},
  "stateShapes": {"prior": [1, 128, 64]}
}
```

Keys name native buffers or decode inputs from `links` and `retained`.
Each value supplies the **full shape**, with positive dimensions and
matching static axes. A bound describes a particular model contract.
Never infer capacity from an arbitrary input length. The SDK resolves
supported non-interleaved dynamic descriptors, with at most 64 axes and
a signed 32-bit byte limit per dynamically resolved tensor. Padded
reservations count against the session budget. Dynamic storage includes
the larger of the two resolved descriptors and the returned view's addressed
span. Old and next feedback coexist. A denial before submission leaves
the previous step usable. A failed replacement leaves the old prompt
intact. A failure after a submitted decode, including unexpectedly large
growth, invalidates the session. Reset and prefill again. The framework
cannot resize an opaque native mutable buffer in place or migrate hidden
runtime allocations.

### Scheduled whole requests on declared assets

For an asset with a resolved contract, supply a closed sequence to qualify
and schedule the complete request, including prefill and each decode.

```swift
let result = try await model.call(.recurrent(
    prefill: promptInputs, decode: [firstTokenInputs, secondTokenInputs]))
print(result.receipt.decision.route)
print(result.output.keys.sorted())
```

The Swift call, CLI and model samples use the same representation. In JSON
use `"entry":"adaptive.sequence/2"`, with the actual continuation count.
Binding keys are `prefill/<input>`, `decode/0/<input>`, `decode/1/<input>`
and so on. The count is explicit because a step driven by feedback can
have no external inputs. Public output names use the same prefixes.
Hidden state never enters the response.

The execution validates all steps before starting. It admits a single
program for the entire request, reserves state against the model's shared
budget, and compares each public tensor independently during qualification.
Fixed response descriptors contribute to the admission estimate. A dynamic
output can require additional space. The model's declared limit applies,
with at most 65,536 continuation calls in one collected response. A closed
request must expose an output at each decode or, for zero steps, at prefill.
The engine uses a separate request class per input shape sequence and step
count. Without qualifying evidence it selects the safe baseline.

The `feedback.aimodel` fixture uses a running sum. After generating fresh
fixtures as described in the README, the CPU call below returns `6`, `14`
and `24` in each channel at prefill and the two successive decode steps.

```sh
adaptive-inference inspect "$FIXTURES/feedback.aimodel"
adaptive-inference run "$FIXTURES/feedback.aimodel" "$FIXTURES/feedback-call.json" --unit cpu
adaptive-inference calibrate "$FIXTURES/feedback.aimodel" "$FIXTURES/feedback-samples.json" --save "$PLAN"
adaptive-inference run "$FIXTURES/feedback.aimodel" "$FIXTURES/feedback-call.json" --plan "$PLAN"
```
