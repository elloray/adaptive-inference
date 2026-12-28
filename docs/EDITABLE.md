# A small editable tensor model

This draft describes a Swift importer and tests that have **not yet been built or run**.
The format is intended for teaching and small graphs where the scheduler can see
every operation. For existing Core AI assets, use the separate `.aimodel` importer.

## Import a model

An ONNX file and an editable JSON directory both enter through
`Adaptive.load(model:goal:)`. They share the same [tensor IR](../Sources/AdaptiveInference/Graph/TensorProgram.swift),
CPU interpreter and candidate generator. The Swift package uses only system
frameworks. No model-specific converter, Python environment or hand-authored
partition plan is needed for the supported operators.

```sh
adaptive-inference inspect example.onnx
adaptive-inference run example.onnx call.json --goal performance --report receipt.json
```

Use the external name in `editable.input` and the shape described by
`editable.batched`, `editable.rows` and `editable.inputWidth`. For example, a
single-batch, two-channel model named `example.onnx` with input `X` could take
the following `call.json` for three positions.

```json
{"entry":"forward","inputs":{"X":{"dtype":"float32","shape":[1,3,2],"values":[1,2,-1,0,2,3]}}}
```

### Supported ONNX contract

The native decoder reads the [ONNX wire format](https://github.com/onnx/onnx/blob/v1.19.1/onnx/onnx.proto3).
It accepts standard-domain IR versions 7–12 and opsets 13–24 with one
Float32 input and one output. Ranks are `[S,C]` or `[1,S,C]`. A unit batch
dimension is restored on output. Channels must be static. All operations
preserve the same sequence length, which can be fixed or dynamic. The
request class uses the internal `[S,C]`. The model fingerprint distinguishes
the two external interfaces.

| Operator | Contract |
| --- | --- |
| MatMul | Constant rank-two right operand. Transposed once into output-major storage. |
| Gemm | Rank two, unit alpha and beta, no left transpose. Supports transposed right weights and optional channel bias. |
| Add, Mul | Equal shapes. Add also accepts a constant channel vector or a single-row bias. |
| Relu, Sigmoid, Identity, Softmax | Softmax uses the final dimension. A single-use `Sigmoid(x) * x` becomes SiLU. |
| [Attention](https://onnx.ai/onnx/operators/onnx__Attention.html) | Opset 23 or 24, exactly Q, K, V in rank three, one result, explicit `q_num_heads` and `kv_num_heads`, equal head width, default scale and optional `is_causal`. No extra mask or KV state. |

The file must be at most 128 MiB with at most 64 MiB of inline dense Float32
weights, subject to the caller's smaller budget. There are at most 128 nodes
and 128 lowered steps, 256 initializers, 2,048 positions and 64 MiB of logical
activations. External weights, sparse tensors, custom operations, control flow,
unrecognized semantic fields and arbitrary broadcasting fail import. No
untrusted executable code is loaded. Treat the model itself as a trusted asset.

## JSON model and request

Create a directory named `tiny`. Save this as `tiny/adaptive-tensors.json`.
The residual depends on a projection listed later. The importer resolves edges by
name, validates the DAG and retains the operations required for `out`.

```json
{
  "version": 1,
  "inputWidth": 2,
  "output": "out",
  "steps": [
    {"name": "out", "op": "add", "inputs": ["p", "input"]},
    {"name": "p", "op": "projection", "inputs": ["input"], "weight": "w"}
  ],
  "weights": {"w": {"rows": 2, "columns": 2, "values": [1, 0, 0, 1]}}
}
```

Save this separate request as `call.json`. The identity projection plus the
residual gives the expected output `out` with shape `[1, 2]` and values `[2, -4]`.

```json
{"entry":"forward","inputs":{"input":{"dtype":"float32","shape":[1,2],"values":[1,-2]}}}
```

With the CLI on your path, inspect the candidate routes and run a request.
The first command reports the model digest, supported dimensions, operation
counts, weight bytes and host-specific candidates. The `editable.values` list
gives dependency order, reader counts and zero-based last-use indices. An
output stays live through the end of the list. Multiply `peakLiveBytesPerRow`
and each `boundaryBytesPerRow` by the request row count to obtain logical
bytes. These exclude workspaces, host return bindings and physical driver
traffic. A candidate still needs qualification before automatic selection.

```sh
adaptive-inference inspect tiny
adaptive-inference run tiny call.json --goal performance --report receipt.json
adaptive-inference run tiny call.json --route host --private
```

The same entry point works in Swift inside an async throwing function.

```swift
import AdaptiveInference
import Foundation

let model = try await Adaptive.load(model: URL(fileURLWithPath: "tiny"), goal: .energy)
let input = try TensorValues(shape: [1, 2], dtype: .float32, values: [1, -2])
let request = try FunctionCall(entry: "forward", inputs: ["input": input]).materialize()
let result = try await model.call(request)
let output = try result.output.mapValues { try TensorValues($0) }
print(output, result.receipt.decision)
```

## JSON operators and limits

Every tensor has shape `[rows, channels]` with finite Float32 elements. All
steps preserve the row count. The only external input is `input`, the entry is
`forward`, and `output` names a single step. Each step has a unique name.

| Operator | Inputs in order | Fields and semantics |
| --- | --- | --- |
| `projection` | `x` | `weight` names a row-major matrix W of shape [output channels, input channels]. Computes x × Wᵀ. |
| `bias` | `x` | Add a named one-row channel `weight`. |
| `silu`, `sigmoid`, `relu`, `identity` | `x` | Elementwise transform. |
| `softmax` | `x` | Stable softmax across channels in each row. |
| `multiply` | `x`, `y` | Elementwise product of identical shapes. |
| `add` | `x`, `y` | Elementwise sum with identical shapes. |
| `attention` | `q`, `k`, `v` | Requires `attention` with positive integer `heads`, `kvHeads`, `width` and a separate Boolean `causal`. Query heads must be a multiple of KV heads. Rows represent one sequence. |

Use an empty `weights` object when no parameters are used. All weights must
be referenced. Version 1 accepts up to 128 steps and names of 1–128 UTF-8 bytes.
Input and matrix dimensions are limited to 65,536 channels. The manifest must
be a regular file of at most 8 MiB. Inline weights occupy at most 4 MiB of
Float32 storage and obey a smaller application weight budget. Each request is
limited to 2,048 rows and 64 MiB of summed logical tensors, including the input.
Check `editable.maxRows` in the inspection output. Attention also has a
4,194,304-element score workspace limit. These limits do not bound total
process memory or wall time.

## From operators to an executable route

1. `TensorProgram` validates every declared branch and parameter before pruning
   unused operations. It records exact operations and immutable weights.
   `Dataflow` computes shape, lifetime, fan-out and dependency information.
2. [Region search](../Sources/AdaptiveInference/Graph/TensorRegion.swift)
   considers contiguous intervals with one incoming value and one result.
   A fork can stay inside the interval if its intermediate values have no
   later external readers. The search considers intact graphs, host
   remainders and two-device pipelines. It prioritizes narrow boundaries
   under a limit of 12 generated paths within 32 placements. This is a
   bounded search and can miss the fastest legal cut.
3. CPU operations use Swift and Accelerate. Metal devices can run
   [MPSGraph](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraph)
   regions, including residuals and causal attention. A region has a single
   feed and fetch. Cross-device edges currently materialize a Float32 matrix
   in host memory. Packing, synchronization and readback are timed.
4. On hosts exposing a Neural Engine, the [Core ML generator](../Sources/AdaptiveInference/Runtime/ANEGraph.swift)
   writes an in-memory [model specification](https://github.com/apple/coremltools/tree/a207b1a3452eafe02f2d870f486287834af2c82d/mlmodel/format)
   for [MLModelAsset](https://developer.apple.com/documentation/coreml/mlmodelasset).
   It uses `[1,C,1,S]`, 1×1 projections, optional shared-input projection
   fusion with unequal widths, and per-head noncausal attention. Key-axis
   softmax sees `[1,key,1,query]`. For more than 256 queries the planner
   can also split queries into tiles of 256 with all K/V rows visible.
   Causal attention stays on a supported CPU or GPU path.
   [CPU and Neural Engine](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine)
   is a preference with CPU fallback. It gives no per-operation attribution.
5. The graph owns a bounded, single-flight cache of immutable executables
   keyed by interval, target, rewrite and row count. The cache holds up to
   16 entries, reduced for large weights to allow up to 192 MiB of logical
   parameter copies. Active calls keep strong references through completion.
   This bound excludes driver memory and evicted entries still in use.
   Generated executables are process-local. Only calibrated plans persist.

The generated route identifiers shown by `inspect` use zero-based inclusive
step indices after ordering, excluding the input. They describe possibilities,
not successful compilation. The host can pin one with `--route` for diagnosis.
Core AI unit overrides are rejected for these packages. Opaque `.aimodel`
assets continue to use their existing Core AI path.

## Calibration and trust

The SHA-256 digest covers the exact ONNX or JSON bytes, including weights, steps,
and output. Use `--digest` or `LoadOptions(digest:)` with a trusted value.
The plan key also includes the implementation revision, route set and host
profile. Formatting changes invalidate the digest. Request shapes are matched
separately inside a plan.

Save the following as `sets.json`. Timed examples and numerical qualification
inputs must be disjoint after conversion to the runtime dtype.

```json
[{
  "examples": [{"entry":"forward","inputs":{"input":{"dtype":"float32","shape":[1,2],"values":[1,2]}}}],
  "qualification": [{"entry":"forward","inputs":{"input":{"dtype":"float32","shape":[1,2],"values":[3,4]}}}]
}]
```

```sh
adaptive-inference calibrate tiny sets.json --save plan.json
adaptive-inference run tiny call.json --goal energy --plan plan.json
```

For automatic enrollment, a model publisher may include `example.onnx.samples.json` or `tiny/adaptive-samples.json`
containing `{"version":1,"model":"<model SHA-256>","batches":[...]}` where
`batches` holds the array from `sets.json`. This optional sidecar identifies its
target model. Authenticate the sidecar separately if its source is untrusted.
`--learning disabled` skips automatic enrollment and still permits matching
cached plans. Without samples or a matching plan, ordinary requests stay on the
baseline. Local learning from application inputs requires explicit opt-in via
the Swift API. The CLI never collects requests for training.

Each generated route must agree with the host on both development and
qualification examples for its shape. Failure to prepare a specialization
excludes that shape from the comparison. The reference stays available.
Steady-state timing excludes compilation. The cost model charges measured
preparation time to cold candidates, using consecutive completed calls of
the same shape as a bounded reuse estimate in dynamic mode. A cold candidate
with unknown setup energy cannot win a measured energy comparison. With
complete steady-state energy observations, two or more eligible warm
alternatives can still be compared. Without reliable power data, an energy
request can use measured latency.
The receipt distinguishes the requested objective, the measured objective
and an unmeasured baseline. No performance or energy result is claimed here.
