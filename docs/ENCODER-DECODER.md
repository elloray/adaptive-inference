# Encoder and decoder placement

A model can declare how two [editable programs](EDITABLE.md) connect.
Adaptive chooses the encoder, decoder prefill and continuation implementations
together. The application supplies the model and a goal. Each stream has one
decoder state owner. A different request can choose a different owner.

The prefix and cross-attention examples below were checked through the
release CLI on an Apple M4. The optional generated pair test exercises
both complete requests and streaming. It makes no performance claim.

## Small package

Put these three files under one model directory. This example doubles the
second channel, then accumulates rows in order. It needs no external weights,
tokenizer, speech adapter or device hints.

**`adaptive-encoder-decoder.json`**

```json
{"version":1,"encoder":"e","decoder":"d","connection":"prefix"}
```

**`e/adaptive-tensors.json`**

```json
{"version":1,"inputWidth":2,"output":"projected",
 "steps":[{"name":"projected","op":"projection","inputs":["input"],"weight":"w"}],
 "weights":{"w":{"rows":2,"columns":2,"values":[1,0,0,2]}}}
```

**`d/adaptive-tensors.json`**

```json
{"version":1,"inputWidth":2,"output":"sum","weights":{},
 "steps":[{"name":"sum","op":"cumulativeSum","inputs":["input"]}]}
```

Both relative paths can also refer to supported ONNX files or graph-bearing
Safetensors. The loader checks paths, shares the weight budget across the
two programs and binds the plan to both model identities and the connection
manifest. Device capabilities, route set and revision also enter plan matching.
The decoder must have one floating-point input with a dynamic row count and
a supported incremental state. A shape match alone cannot establish what an
encoder output represents.

```swift
import AdaptiveInference
import CoreAI
import Foundation

func infer(_ url: URL) async throws {
    let model = try await Adaptive.load(model: url, goal: .performance)
    let source = try NDArray([Float(1), 2, 3, 4], [2, 2])
    let row = try NDArray([Float(1), 2], [1, 2])
    let call = FunctionInput.encoderDecoder(source: source, continuation: row)
    let result = try await model.call(call)
    print(result.receipt.decision.route, result.receipt.decision.reason)
    print(result.receipt.residency?.encoderDecoder as Any)

    let stream = try model.stream()
    let prefix = try await stream.prefill(["source": source])
    let next = try await stream.decode(["continuation": row])
    print(prefix["sum"] as Any, next["sum"] as Any)
    try await stream.reset()
}
```

The expected rows are `[1,4]`, `[4,12]` and `[5,14]`. The closed request
collects all three. The stream returns two at prefill and one at decode.
For a hard limit use `let stream = try model.encoderDecoderSession()`,
`try await stream.prefill(.encoderDecoder(source: source), expectedSteps: 1)`
and `try await stream.decode(row)`. A second decode then fails. Applications
with Swift graphs can construct `EncoderDecoder(encoder:decoder:connection:)`
directly and use `try Adaptive.load(model: pair, goal: .performance)`.

For the CLI put this request in `call.json` outside the model directory.

```json
{"entry":"encoder-decoder","inputs":{
  "source":{"dtype":"float32","shape":[2,2],"values":[1,2,3,4]},
  "continuation":{"dtype":"float32","shape":[1,2],"values":[1,2]}}}
```

```sh
adaptive-inference inspect "$MODEL"
adaptive-inference estimate "$MODEL" --call call.json --uses 20
adaptive-inference run "$MODEL" call.json --goal performance
```

The estimate prices the declared shape without running either program.
`--uses` is a what-if parameter. It does not enroll or force a route.
For measured plans use `calibrate MODEL SETS.json --save PLAN.json` with
[disjoint examples and qualification calls](API.md) and pass `--plan PLAN.json`
to `run`. Include the explicit entry on every calibration call.

## Connection semantics

Let S denote encoder rows, T external prompt rows and G continuation rows.
These are logical row counts. Honor each program's public layout at the API.
Use `source/<port>` for synchronized encoder inputs or pass the corresponding
dictionary to `.encoderDecoder(source:prompt:continuation:)`. Integer encoder
ports retain the importer's type and index checks.

| Connection | Encoder output | Prompt | Prefill cursor | Retained across steps |
| --- | --- | --- | --- | --- |
| `prefix` | S rows of decoder input width | Optional T embedded rows | S + T | Decoder state only |
| `crossAttention` | S packed rows of keys followed by values | Required T projected queries | T | Read-only encoder bank plus decoder state |

For cross-attention, an example manifest with two query heads sharing one
key/value head is shown below.

```json
{"version":1,"encoder":"e","decoder":"d","connection":"crossAttention",
 "attention":{"heads":2,"kvHeads":1,"width":1},"residual":true}
```

Each query sees every source row. The bridge computes scaled dot-product
attention with softmax over source rows, then optionally adds the query.
The resulting context enters the decoder. This covers one declared bridge
before the causal stack. Arbitrary per-layer cross-attention, masked source
padding, token sampling and generation of future query embeddings require a
model contract that supplies those semantics. No stage is inferred from a
file name, an architecture label or a hardware generation.

Both modes feed one continuation row per step. The output uses the decoder
output name and contains the prefill rows followed by G updates. Closed
plans use `[S, prefill cursor]` and G. Without a declared limit a session
has its own request class.

- For an interactive measured plan provide at least two different positive
  continuation lengths for the same S and prefill cursor. At least two routes
  including the reference must pass the closed checks for every length.
  Calibration times this mix separately with one row per call, including
  growth and output publication. The open plan reserves one initial decode
  row. An isolated closed measurement cannot qualify an open stream.
- Without a plan, dynamic mode with checks enabled starts at one step.
  After three matching sessions it uses the lower quartile of up to 16
  completed lengths. Reset or successful replacement closes a session.
  Only lengths enter the forecast.

The storage may grow within the decoder's limit. The encoder
does not run again on a normal decode. A replacement must fit alongside the
old state until successful. Mutable KV and encoder features remain private
to the request.

## Placement and evidence

1. Filter implementations by the graph, device availability and memory.
   Candidates include CPU, Metal, MPSGraph, and supported Core ML regions
   with a Neural Engine preference. Decoder projections can have separate
   prefill and continuation placements. The state lives on CPU or Metal.
   The cross-attention bridge follows that owner. Metal requires head width
   at most 256. Candidate enumeration is bounded.
2. Price encoding once, the connection, decoder prefill and repeated updates.
   Include preparation, synchronization, layout conversion, working sets,
   KV reads and writes and the cost of reading retained encoder memory.
   A single-tile prefix without an extra prompt can carry a device view
   straight to its first readers. A larger or concatenated prefix uses a
   host view. The Metal attention kernel reads either supported packed order.
3. At cold start keep the host reference. In dynamic mode with checks
   enabled, repeated use, adequate headroom and sufficient projected savings
   can justify a bounded local comparison. It uses generated features.
   Two preliminary inputs check intermediate and final rows against full CPU
   recomputation. Six timed rounds rotate order and include input binding,
   synchronization, state updates and output publication. Relative L2 must
   stay below 0.005 on each checked row. Comparisons use at most five routes.
4. A mixed candidate needs a stable gain over the reference and the selected
   single-device control when present. The local timing gate requires wins in
   at least 75% of rounds and a median paired gain above both 10% and twice
   its median absolute deviation. The framework checks repayment of the
   full study against CPU and the additional split work against the fastest
   control. It can retain the cheaper single-device choice or withdraw a
   regressing choice on later requests.
5. A qualified measured plan uses the existing paired [scheduler](API.md#when-to-split-a-graph)
   and the requested objective. Without trustworthy energy coverage the
   decision explicitly falls back to latency. Neither structural estimates
   nor synthetic timings supply an energy measurement. When a single shape
   has the same metered winner and strongest intact control across all classes,
   the dynamic package loader may prepare these two routes without running
   inputs. Dispatch checks actual residency. Warm measurements do not
   establish the energy cost of loading a cold specialization.

Look at `estimate.encoderDecoderCandidates` for relative costs,
`decision.encoderDecoderTrial` for local comparison evidence, and
`receipt.residency?.encoderDecoder` or `await stream.graphStatus` for the
actual invocation. Stage timings cover framework-visible work. Reported
bytes describe logical payload and reuse. Shared buffers establish aliasing
at a framework boundary. The system can still copy internally or fall back
from a preferred compute unit.

## Packaged speech

The [speech adapter](API.md#speech) has its own verified Core AI program
boundaries. It compares eligible encoder preferences, decoder preferences
and prefill schedules with complete utterances. No editable manifest is
required for that format. It keeps the reference decoder and can cache one
additional decoder preference. Every utterance receives fresh state.
`decision.stageControls` contains the required same-preference comparison
and reference comparison for measured split candidates.
Automatic `speech-v4` plans and explicitly pinned `speech-v3` plans have
different candidate sets. See [migration](MIGRATION.md#requalify-once).

The [package and session cases](../Tests/AdaptiveInferenceTests/EncoderDecoderTests.swift)
and [placement cases](../Tests/AdaptiveInferenceTests/StagePlacementTests.swift)
cover the intended contracts. The generated pair integration case additionally
requires `ADAPTIVE_PAIR_DEVICES=1` on a supported host.
