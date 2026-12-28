# Shared and routed experts

The [expert tests](../Tests/AdaptiveInferenceTests/MixtureTests.swift) cover
routing, shared inputs and synchronization on eligible hosts. They check
results and visible transfers. Physical overlap, latency and energy savings
require separate measurements.

An editable graph can include any number of `.mixture` steps alongside
attention, normalization, residuals or other supported operators. The model
specifies the mathematical roles. Adaptive chooses a placement. Applications
do not supply a list of expert devices.

## Model and call

The following example declares three routed experts with different
implementations, a shared gated MLP and a scalar gate on its result.
Every matrix name refers to an entry in the model's weight dictionary.

```swift
import AdaptiveInference
import CoreAI

func makeEngine(_ weights: [String: Matrix]) throws -> Engine<EditableModel> {
    let experts = MixtureOfExperts(
        router: "router", topK: 2,
        routed: [
            .init(up: "u0", gate: "g0", down: "d0"),
            .init(up: "u1", down: "d1", activation: .geluTanh),
            .init(linear: "w2")
        ],
        shared: [.init(up: "sharedUp", gate: "sharedGate", down: "sharedDown")],
        sharedGate: "outputGate")
    let program = try TensorProgram(
        input: "x", inputWidth: 256,
        steps: [.init("y", .mixture(experts), inputs: ["x"])],
        weights: weights, output: "y")
    return try Adaptive.load(model: program, goal: .performance)
}
```

For a self-contained example, place this complete manifest in
`tiny-moe/adaptive-tensors.json`. The graph reuses `w` for several roles.
With `[3,1]` the first expert wins. With `[1,4]` the second wins.
The shared branch always adds the original row.

```json
{
  "version": 1, "inputWidth": 2, "output": "mix",
  "steps": [{
    "name": "mix", "op": "moe", "inputs": ["input"],
    "mixture": {
      "router": "w", "topK": 1,
      "routed": [{"up":"w"}, {"up":"two"}],
      "shared": [{"up":"w"}]
    }
  }],
  "weights": {
    "w":   {"rows":2,"columns":2,"values":[1,0,0,1]},
    "two": {"rows":2,"columns":2,"values":[2,0,0,2]}
  }
}
```

```swift
import AdaptiveInference
import CoreAI
import Foundation

let model = try await Adaptive.load(
    model: URL(fileURLWithPath: "tiny-moe"), goal: .energy)
let x = try NDArray([Float(3), 1, 1, 4], [2, 2])
let result = try await model.call(FunctionInput("forward", ["input": x]))
print(result.receipt.decision.route, result.receipt.decision.reason)
print(result.receipt.residency?.experts as Any)
// Expected rows of "mix" are [6, 2] and [3, 12].
```

The same declaration can use [named Safetensors fields](EDITABLE.md#external-and-embedded-weights).
An exporter must supply the expert roles, routing semantics and graph edges.
The dense text importer still accepts dense checkpoints only. A raw checkpoint,
a private compiled graph or an unrelated ONNX operator is insufficient to
infer these semantics.

## Tensor contract

All weights use `[out,in]` order. All experts see the same input width and
produce the same output width. The output width may differ from the input.
Each expert may have its own hidden width. The graph checks even unreachable
declarations before pruning. The program identity covers the role of each
weight, expert order, activation, top-k and parameter contents.

| Declaration | Computation per input row x |
| --- | --- |
| `router` with shape `[E,C]` | E logits in declared order. Select the largest `topK` in `1...E` with smaller index winning ties. Normalize over those logits only using stable softmax. |
| `up` only | Linear transformation `U x`. Swift uses `.init(linear:)`. |
| `up` and `down` | `D activation(U x)`. An omitted activation defaults to SiLU. ReLU and tanh-approximate GELU are also available. |
| `up`, `gate` and `down` | `D (activation(G x) * U x)` with elementwise multiplication. |
| `routed` | Weighted sum of selected expert outputs. No capacity dropping or batch-dependent reassignment. |
| `shared` | Sum of all always-on experts. An empty array keeps sparse execution only. |
| Optional `sharedGate` | Multiply the whole shared sum by `sigmoid(W x)` for a `[1,C]` matrix W. This requires a nonempty shared bank. |

The result is the sum of routed and shared outputs. Bias terms, group-limited
routing, alternative scoring functions and custom expert code are outside this
contract. A model using those semantics needs a different lowering. The
existing `ExpertLayer` remains available for explicitly placed, lazily loaded
linear weights.

## Execution

| Forward route | Shared branch | Routed branch and join |
| --- | --- | --- |
| `host` | Swift and Accelerate | Ordered router, grouped active rows, Accelerate projections and host scatter |
| `moe/metal` | MPSGraph | Metal routing and sparse projections. Join in the same Metal command as the routed computation. |
| `moe/ane+metal` | Core ML with `.cpuAndNeuralEngine` | Submit Metal first, invoke Core ML before waiting on Metal, fence both, then issue one in-place Metal join. |

The GPU and parallel controls use the same eligible GPU operators around
each MoE step. A dedicated producer can write the channel-major input
directly. A competing row-only reader keeps its row view and the planner
charges any conversion. Other unsupported operations retain their host implementation.
A route name describes expert placement. Inspect the complete stage list for
the rest of the model. `Route.Stage.parallelBackend` identifies the second
consumer of a single IR node.

For causal programs the corresponding sequence choices use
`sequence/moe/metal`, `sequence/moe/ane+metal` or
`sequence/prefill-moe/ane+metal`. The last choice runs the parallel branch
only during prefill. The cursor distinguishes a one-row prompt tail from
a decode row. KV and other state stay with the original Metal owner.
A session never passes its mutable buffers into a shared expert model.
An unknown generation horizon remains subject to the existing conservative
[open-session policy](STREAMING.md). No speculative expert comparison
runs on a live session's tokens.

### Shared memory and ownership

* Both arms read the same immutable `.storageModeShared` allocation. The
  parallel route uses channel-major `[1,C,1,S]` for Core ML and strided Metal
  reads. The GPU control uses row-major data. Already-resident inputs can
  be reused. Packing or reordering is charged once per required view.
* Independent result allocations have one writer each. Metal reads the
  channel-major Core ML result directly when the requested output backing
  is honored. A different backing or noncanonical strides trigger a counted
  copy. Core ML may use CPU fallback and internal staging. These public
  boundaries cannot prove physical ANE execution, zero copies or overlap.
* The router and index selection stay on Metal on both device routes.
  The only dense router temporary is `[S,E]`. Slots hold `[S,k]` IDs and
  masses plus up to `[S,k,Hmax]` hidden values. Inactive experts have no
  projection dispatch. The immutable routed bank is packed once per model
  and Metal device, with tied matrices stored once per layer. Shared regions
  are specialized by layer, lowering and row count.
* Cancellation and branch failure drain submitted work before releasing
  buffers. There is no replay of a partially submitted application call.
  A failed stateful append invalidates that session.

## Policy and evidence

`estimatePlacement` returns relative work estimates. Its `expertCandidates`
show routing and shared work, overlap with a bandwidth contention allowance,
join work, handoffs, setup, scratch and the surrounding graph. Split candidates
need a visible neural engine and unified memory. Memory limits, thermal state,
power changes and pressure can preclude exploration. Oversized banks or
unsupported specializations keep the CPU path available within its own
admission budget.

With no measured plan, dynamic mode starts at the host. A reuse and cost
screen can nominate a GPU control and at most one parallel implementation.
The comparison generates rows within the declared domains. It never keeps
or replays application data. Two qualification inputs exercise router IDs,
individual expert-layer results and complete host-reference outputs. Six
rotated rounds then compare complete forward graphs or closed sequences,
including state creation, visible layout changes, fences and output
materialization. Each returned row must have relative L2 error below 0.005.
TensorGraph timing excludes file loading, external array conversion and
application-side tokenization.

A candidate must win at least three quarters of the paired rounds, with
median savings above both 10% and twice the median absolute deviation.
The parallel implementation must beat both controls and recover its extra
setup and comparison cost. Repeated live regressions can veto it. Without
trusted energy evidence, the decision explicitly falls back to latency.
A measured calibration uses the existing matched latency, energy or
balanced objective and requires a passing corresponding GPU control even
when the surrounding graph contains CPU work. Explicitly pinned routes
remain useful for diagnostics and can fail admission.

| Receipt field | Meaning |
| --- | --- |
| `decision.coldStart?.expertCandidates` | Structural estimates for feasible implementations |
| `decision.expertTrial` | Generated samples, control names, rejected candidates and minimum reuse counts |
| `decision.graph?.parallelControls` | Matched comparisons with the reference and the same-context GPU control |
| `residency?.experts` | Logical input fan-out, direct or copied join bytes, selected slot counts and wall intervals. Intervals can overlap. No expert IDs or token values are recorded. |

These choices are per model, hardware profile, request shape and horizon.
Measurements on one Mac do not establish which path will win on a phone.
