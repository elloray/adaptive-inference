# A small editable tensor model

This draft describes a Swift importer and tests that have **not yet been built or run**.
The format is intended for teaching and small graphs where the scheduler can see
every operation. For existing Core AI assets, use the separate `.aimodel` importer.

## Model and request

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

## Operators and limits

Every tensor has shape `[rows, channels]` with finite Float32 elements. All
steps preserve the row count. The only external input is `input`, the entry is
`forward`, and `output` names a single step. Each step has a unique name.

| Operator | Inputs in order | Fields and semantics |
| --- | --- | --- |
| `projection` | `x` | `weight` names a row-major matrix W of shape [output channels, input channels]. Computes x × Wᵀ. |
| `silu` | `x` | Elementwise SiLU. |
| `add` | `x`, `y` | Elementwise sum with identical shapes. |
| `attention` | `q`, `k`, `v` | Requires `attention` with positive integer `heads`, `kvHeads`, `width` and a separate Boolean `causal`. Query heads must be a multiple of KV heads. Rows represent one sequence. |

Use an empty `weights` object when there are no projections. All weights must
be referenced. Version 1 accepts up to 128 steps and names of 1–128 UTF-8 bytes.
Input and matrix dimensions are limited to 65,536 channels. The manifest must
be a regular file of at most 8 MiB. Inline weights occupy at most 4 MiB of
Float32 storage and obey a smaller application weight budget. Each request is
limited to 2,048 rows and 64 MiB of summed logical tensors, including the input.
Check `editable.maxRows` in the inspection output. Attention also has a
4,194,304-element score workspace limit. These limits do not bound total
process memory or wall time.

The package supplies data only. It cannot register code, choose a device,
or load external programs. The host can offer Metal projection candidates
when a Metal executor is available. The host baseline remains available
without Metal. This importer does not support state, custom operations,
arbitrary model conversion or direct ANE execution. Use `--route` for an
explicit placement. Core AI unit overrides are rejected.

## Calibration and trust

The SHA-256 digest covers the exact manifest bytes, including weights, steps,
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

For automatic enrollment, a model publisher may include `tiny/adaptive-samples.json`
containing `{"version":1,"model":"<manifest SHA-256>","batches":[...]}` where
`batches` holds the array from `sets.json`. This optional sidecar identifies its
target model. Authenticate the sidecar separately if its source is untrusted.
`--learning disabled` skips automatic enrollment and still permits matching
cached plans. Without samples or a matching plan, ordinary requests stay on the
baseline. Local learning from application inputs requires explicit opt-in via
the Swift API. The CLI never collects requests for training.

Without reliable power data, an energy request can use measured latency.
The receipt distinguishes the requested objective, the measured objective
and an unmeasured baseline. No performance or energy result is claimed here.
