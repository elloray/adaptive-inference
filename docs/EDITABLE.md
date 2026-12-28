# Importing visible tensor graphs

This draft describes a Swift importer and tests that have **not yet been built or run**.
The format is intended for teaching and small graphs where the scheduler can see
every operation. For existing Core AI assets, use the separate `.aimodel` importer.

## Import a model

ONNX, editable JSON and graph-bearing Safetensors enter through
`Adaptive.load(model:goal:)`. They share the same [tensor IR](../Sources/AdaptiveInference/Graph/TensorProgram.swift),
CPU interpreter and candidate generator. The Swift package uses only system
frameworks. No model-specific converter, Python environment or hand-authored
partition plan is needed for the supported operators.

```sh
adaptive-inference inspect example.onnx
adaptive-inference run example.onnx call.json --goal performance --report receipt.json
```

Use the names and widths in `editable.inputs` and the shape described by
`editable.batched`, `editable.channelsFirst` and `editable.rows`. The output
order is recorded separately in `editable.outputChannelsFirst`. For example, a
single-batch, two-channel model named `example.onnx` with input `X` could take
the following `call.json` for three positions.

```json
{"entry":"forward","inputs":{"X":{"dtype":"float32","shape":[1,3,2],"values":[1,2,-1,0,2,3]}}}
```

### Supported ONNX contract

The Swift decoder reads the [ONNX wire format](https://github.com/onnx/onnx/blob/v1.20.0/onnx/onnx.proto3).
It accepts standard-domain IR versions 7–13, opsets 13–25, up to 32 synchronized
Float32 feature or integer index inputs and one Float32 data output. Feature layouts are `[S,C]`,
`[1,S,C]` and `[1,C,S]` with static channels and a fixed or dynamic sequence
length. Axis order is constrained by operators, explicit transposes and
symbolic time dimensions. Ambiguous pointwise graphs default to channels
last. Inputs share the same order and length. Every lowered step preserves
the row count. The internal request shape is `[S,sum(input widths)]`.
There is also a separate [fixed image contract](#fixed-size-images).

| Operator | Supported semantics |
| --- | --- |
| [Gather](https://onnx.ai/onnx/operators/onnx__Gather.html) | Rank-two Float32 table, axis 0 or −2, with Int32 or Int64 indices of shape `[S]` or `[1,S]`. Input bounds follow the [index path](#indexed-inputs). Supports the CPU and resident Metal lookup. |
| Constant, MatMul, Gemm | Dense Float32, bounded integer shape/axis constants, matrix on the right. Rank-two [Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html) supports finite alpha/beta, optional right transpose and scalar or channel bias. |
| [Cast](https://onnx.ai/onnx/operators/onnx__Cast.html) | Constant Float16, BFloat16 or Float32 to Float32. Signed index paths also accept Int32 and Int64 casts on the subset where they preserve the exact value. |
| [DequantizeLinear](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) | Constant Int8 or UInt8 to Float32 with positive Float32 scalar or per-axis scales. The optional zero point must have the source dtype and the scale shape. |
| [Einsum](https://onnx.ai/onnx/operators/onnx__Einsum.html) | Explicit channel projection against one constant matrix, e.g. `bsi,oi->bso` or `...i,io->...o`. No contraction or permutation of the leading axes. |
| Sum, Mean, [PRelu](https://onnx.ai/onnx/operators/onnx__PRelu.html) | Variadic addition or mean of synchronized runtime operands with channel broadcasting. PRelu takes a constant scalar or channel slope. |
| Softplus, Softsign, [Mish](https://onnx.ai/onnx/operators/onnx__Mish.html), Sin, Cos, Floor, Ceil, Round, Sign | Host elementwise operators. Mish requires opset 18+. |
| [ReduceSum](https://onnx.ai/onnx/operators/onnx__ReduceSum.html), ReduceMin, ReduceMax, ReduceProd, ReduceSumSquare, ReduceL1, ReduceL2, ReduceLogSumExp | One explicit channel axis with `keepdims=1`. Supply a constant Int64 axes input from opset 13 for Sum and 18 for the others. Earlier schemas use the axes attribute. |
| Add, Sub, Mul, Div, Pow, Min, Max | Two operands with aligned rows and equal or singleton channels. Constants may be scalars or broadcast only over the declared channel axis. Operand order is preserved. |
| [BatchNormalization](https://onnx.ai/onnx/operators/onnx__BatchNormalization.html) | Inference only, one output, constant per-channel statistics and scale/bias. Channel axis 1. |
| Clip, HardSigmoid, [HardSwish](https://onnx.ai/onnx/operators/onnx__HardSwish.html) | Scalar Clip bounds, fixed HardSigmoid coefficients and HardSwish from opset 14 |
| Relu, LeakyRelu, Sigmoid, Swish, Tanh, Gelu, Erf, Identity | Swish from opset 24 with unit scale. Gelu from 20 with exact or tanh approximation. A private `Sigmoid(x) * x` becomes SiLU. |
| Neg, Abs, Exp, Log, Sqrt, Reciprocal, Softmax, LogSoftmax | Finite outputs, softmax over channels |
| [LayerNormalization](https://onnx.ai/onnx/operators/onnx__LayerNormalization.html), [RMSNormalization](https://onnx.ai/onnx/operators/onnx__RMSNormalization.html), ReduceMean | Final-axis norm from opset 17 or 23 respectively, constant gain and optional layer bias. Channel mean retains the reduced dimension. |
| Concat, Split, Slice, Transpose | Concatenate or split channels, contiguous channel slices and rank-three time/channel swap. Unequal packed Q/K/V widths are allowed. |
| Conv | Unit-stride 1D convolution in NCS order, length-preserving padding, groups, dilation and optional bias. A dense one-tap filter lowers to a projection. |
| CumSum | Forward over time, inclusive or exclusive |
| [RNN](https://onnx.ai/onnx/operators/onnx__RNN.html), [GRU](https://onnx.ai/onnx/operators/onnx__GRU.html), [LSTM](https://onnx.ai/onnx/operators/onnx__LSTM.html) | One forward direction, batch one, zero initial state, default activations, constant weights, optional bias and both GRU reset modes. Sequence output Y, with optional [session-managed feedback pairs](STREAMING.md#what-the-compiler-can-prove). Singleton direction and time-major adapters must be private and provable. |
| [RotaryEmbedding](https://onnx.ai/onnx/operators/onnx__RotaryEmbedding.html) | Opset 23+, rank-three data, explicit heads, full or partial rotations, split or interleaved pairs. Constant rank-two tables with a single dedicated Int64 position input, or fixed rank-three tables without position IDs. |
| [Attention](https://onnx.ai/onnx/operators/onnx__Attention.html) | Opset 23–25, rank-three Q/K/V, explicit query and KV head counts, equal head widths, default scale and optional causal visibility. Opset 25 can bound the left window. Supported [past/present ports](STREAMING.md#what-the-compiler-can-prove) become managed state. |

The importer also recognizes a closed set of attention views around a
rank-four Attention operator, or a decomposition into
[Reshape](https://onnx.ai/onnx/operators/onnx__Reshape.html), explicit
head transposes, scaled Q × Kᵀ, key-axis Softmax and multiplication by V.
The latter requires equal head counts or one broadcast KV head. It accepts
a causal mask only when the graph adds a [Trilu](https://onnx.ai/onnx/operators/onnx__Trilu.html)
upper triangle of negative infinity starting one diagonal above the main
diagonal, with the shape derived from these scores. The matcher checks
the scaling constant, projection widths, sequence constraints and absence
of escaping views. An unmasked decomposition stays bidirectional. Arbitrary
masks, hidden extra consumers and incompatible views fail import.

Compact initializers require an explicit conversion in the model. The importer
applies it once in the original axis order before transposing projection
weights or flattening filters. It reads little-endian `raw_data` or bounded
`int32_data` (up to 1,048,576 compact values per tensor). Runtime activations
and expanded parameters use Float32. Blocked quantization and dynamic
quantization graphs are unsupported.

The file must be at most 128 MiB. The input inventory, converted tensors
and retained parameters each have a 64 MiB limit measured as expanded
Float32 values, subject to the caller's smaller budget. There are at most 128 nodes
and 128 lowered steps before input packing, 256 initializers, 2,048 positions
per `forward` call and 64 MiB of logical activations. Longer causal
sequences use bounded chunks. Sparse tensors, custom operations,
control flow, arbitrary masks and unsupported
broadcasting fail import. No model-supplied executable code is loaded.
Treat the model itself as a trusted asset.

### Separate ONNX data files

The file importer supports [external tensor data](https://onnx.ai/onnx/repo-docs/ExternalData.html)
for initializers and tensor-valued `Constant` nodes. Keep referenced members
beneath the model directory. Use ordinary relative paths, optional decimal
byte offsets and lengths, and the optional ONNX file checksum. Omitting
length consumes the remainder of the file. The byte span must exactly
match the stored dtype and element count. A shared file is read once per
import. The 128 MiB aggregate file limit includes any padding. The separate
64 MiB limits still apply to expanded weights. Byte-only decoding has no
file access.

The importer rejects mixed inline and external payloads, duplicate fields,
unknown keys, absolute or hidden path components, parent traversal, symbolic
links and files with multiple hard links. Publish the model in a directory
containing only its trusted assets. The ONNX checksum is a compatibility
check. Pin the SHA-256 identity from `inspect` to authenticate the complete
model. It covers the graph bytes plus the sorted relative names and full
digests of every referenced file. Replacing a weight invalidates the plan
without changing an already loaded instance. An entirely inline model
retains its original byte digest.

### Indexed inputs

An application can supply IDs directly when the graph declares a lookup.
For a batched port called `ids` this is a complete input, provided that
its tables have at least three rows.

```json
{"entry":"forward","inputs":{"ids":{"dtype":"int64","shape":[1,3],"values":[0,2,1]}}}
```

Read `editable.indexRanges` in `inspect` or `program.indexRanges` in Swift
for the **inclusive** bounds on each caller input. `indexBounds` still gives
the smallest packed table size. For an N-row table the packed interval is
`[-N,N)`. Negative indices count from the end of each table.

The importer follows each [Gather](https://onnx.ai/onnx/operators/onnx__Gather.html)
index through Identity, signed [Cast](https://onnx.ai/onnx/operators/onnx__Cast.html),
addition, [subtraction](https://onnx.ai/onnx/operators/onnx__Sub.html)
and [multiplication](https://onnx.ai/onnx/operators/onnx__Mul.html)
by a same-type scalar constant. Each step must preserve the exact integer
value in its result type. For example, an Int64 ID cast to Int32 has to fit
Int32 even when later arithmetic would cancel the high bits. Every lookup
also constrains the original value.

| Expression | Table rows | Accepted external ID |
| --- | ---: | --- |
| `code - 5` | 3 | `2...7` |
| `code - 5` | 3 and 2 | `3...6` |
| `2 * code + 1` | 3 | `-2...0` |
| `1 - 2 * code` | 3 | `0...2` |

The adapter checks the original integer before conversion to Float32.
It computes the bounds with signed integer ceiling and floor division.
Generated comparisons include both endpoints. The graph identity includes
the constraints and the transforms.

Readers may use different shifts. For example, looking up `code - 2` and
`code` in a three-row table accepts `-1...2`. The public input remains one
integer per row. The row IR packs a separate column for each distinct
scale and offset and shares columns for identical expressions. Input slices
feeding a lookup stay out of ANE regions that could round an ID. Zero scales,
coefficients outside Int64, escaping aliases and empty intersections fail
import. Inputs that would wrap or truncate are rejected before execution.
Tables are limited to 2²⁴ rows and the model's parameter budget. A separate position input for rotary embedding
belongs to the session. Index ports cannot be used as float features.
No tokenizer or vocabulary declaration is needed.

## Fixed-size images

All public ports must be Float32 `[1,C,H,W]` with fixed H and W shared
by every input and the single output. The importer keeps `editable.image`
and the tensor ABI in NCHW order. Internally a row is one pixel. A
`[1,C,2,3]` port rejects `[1,C,3,2]` despite the identical row count.
This path has no sequence state. The same geometry is available through
`TensorProgram(image:inputs:steps:weights:output:)` in Swift.

- [Conv](https://onnx.ai/onnx/operators/onnx__Conv.html) accepts constant
  OIHW filters with optional channel bias, groups and dilation. A dense
  1×1 convolution maps directly to projection. For larger dense kernels
  the CPU gathers patches before the projection. Grouped and depthwise
  operators read neighborhoods directly on the CPU.
- [MaxPool](https://onnx.ai/onnx/operators/onnx__MaxPool.html) returns
  only values. [AveragePool](https://onnx.ai/onnx/operators/onnx__AveragePool.html)
  supports both `count_include_pad` modes and dilation from opset 19.
  Pooling and convolution require unit stride, fixed output extent,
  explicit or SAME padding, and no ceil rounding. A max or exclusive
  average window must contain a real pixel.
- Inference BatchNormalization, elementwise functions, channel reductions,
  Softmax, Split, Slice and Concat keep the pixel grid. Operations outside
  the accelerator subset stay on the host. Downsampling, dynamic images,
  NHWC, global pooling and classification heads changing rank are excluded.

The image path limits input area to 65,536 pixels, window area to 1,024
taps, peak logical activations to 64 MiB and aggregate activations to
512 MiB. Patch tensors count against these limits. Driver allocations
remain device-specific. A 3×3 convolution can therefore exceed the limit
at resolutions where a 1×1 model still fits.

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
and each `boundaryBytesPerRow` by the applicable row count to obtain logical
bytes. On a two-phase route, use `decodeBoundaryBytesPerRow` for each
continuation row and the default cost for the prompt. These exclude workspaces, host return bindings and physical driver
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

Feature inputs have shape `[rows, channels]` with finite Float32 elements. All
steps preserve the row count. The default input is `input`. For several
ports declare, for example, `"inputs":[{"name":"x","width":2},{"name":"y","width":1}]`
with `"inputWidth":3` and use the external names in the steps. Each step
has a unique name. `output` names one step. The ordinary entry is `forward`.
[Streamable graphs](STREAMING.md) also accept `sequence`.

| Operator | Semantics and fields |
| --- | --- |
| `gather` | One input declared with `{"name":"ids","width":1,"indexType":"int32"}` or `int64`. Pass `[rows]` indices. `weight` names a `[vocabulary,channels]` table. |
| [`moe`](MOE.md) | One input and a `mixture` object with `router`, `topK`, `routed`, `shared` and optional `sharedGate`. The graph owns all parameters. |
| `projection`, `bias` | One input. `weight` names a matrix with shape `[output,input]` or a one-row bias. A projection computes x × Wᵀ. |
| `silu`, `sigmoid`, `relu`, `leakyRelu`, `identity`, `tanh`, `gelu`, `geluTanh`, `erf` | One input. Optional `slope` for `leakyRelu` defaults to 0.01. |
| `negate`, `absolute`, `exp`, `log`, `sqrt`, `reciprocal` | One elementwise input |
| `softmax`, `logSoftmax`, `mean` | Normalize across channels. Mean reduces to one channel. |
| `add`, `subtract`, `multiply`, `divide`, `power`, `minimum`, `maximum` | Two inputs or one input with a scalar or channel `weight`. `left:true` puts the constant first. |
| `concatenate`, `slice` | Join aligned inputs on channels or take `count` channels starting at zero-based `start`. |
| `layerNorm`, `rmsNorm`, `headRMSNorm` | Gain `weight`, optional `epsilon` and optional LayerNorm `offset`. Head RMSNorm repeats a gain vector per head. |
| `rotary` | Even head `width` and positive `theta`. Half-split pairs use the absolute position. |
| `rotaryTable` | Per-head `width`, `cosine` and `sine` matrices shaped `[positions,rotatedWidth/2]`, optional even `rotatedWidth` and optional Boolean `interleaved`. |
| `attention` | Inputs Q, K, V. Requires `attention` with positive `heads`, `kvHeads` and `width`, plus Boolean `causal`. Query heads must be a multiple of KV heads. A causal `window` includes the current key. |
| `cumulativeSum` | Running sum over time, optionally `exclusive:true` |
| `conv1d` | `weight` with flattened `[out,in/groups,taps]`, required `taps`, optional `dilation`, `groups` and `paddingLeft`. Padding defaults to all on the left. |
| `rnn`, `gru`, `lstm` | `hiddenSize` H, `weight` of shape `[G×H,C]`, `recurrentWeight` of shape `[G×H,H]` and optional one-row `bias` containing both halves. G is 1, 3 or 4 respectively. Gate orders are z/r/h and i/o/f/c. GRU also accepts `linearBeforeReset`. |

For version 1 use an empty `weights` object when no parameters are used. All weights must
be referenced. Version 1 accepts up to 128 steps and names of 1–128 UTF-8 bytes.
Input and matrix dimensions are limited to 65,536 channels. The manifest must
be a regular file of at most 8 MiB. Inline weights occupy at most 4 MiB of
Float32 storage and obey a smaller application weight budget. Each `forward` call is
limited to 2,048 rows and 64 MiB of summed logical tensors, including the input.
Inspect `editable.maxRows` for `forward` and [`maxCollectedRows` and
`maxSessionRows`](STREAMING.md#admission-lifetime-and-qualification) for
stateful requests. Attention also has a
4,194,304-element score workspace limit. These limits do not bound total
process memory or wall time.

## External and embedded weights

Version 2 omits `weights` and resolves each named parameter against an
adjacent `weights.safetensors`. Alternatively put the same JSON manifest
as a string in `__metadata__["adaptive.graph"]` in a single
[Safetensors](https://github.com/huggingface/safetensors#format) file.
The importer requires an exact tensor inventory, converts F32, F16 and BF16
to Float32 and checks the expanded bytes against the weight budget.
The default budget is the smaller of 256 MiB and half the available memory.
The file alone cannot supply operator semantics without the embedded graph.
Dense language model directories have their own [configuration importer](API.md#text).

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
   feed and fetch. Adjacent device regions use [shared activation
   views](STREAMING.md#device-residence) when supported. A host consumer
   triggers a readback. Layout changes and synchronization stay inside
   the measured execution.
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

## Placement without a timing plan

Use the structural forecast before collecting measurements. The command
reads the graph and current hardware and does not compile a device graph,
run inference, read a sample file or save a timing plan.

```sh
adaptive-inference estimate example.onnx --rows 128 --uses 1
adaptive-inference estimate example.onnx --rows 128 --uses 32 --save estimate.json
adaptive-inference estimate image.onnx --uses 16
```

```swift
let estimate = try await handle.estimatePlacement(rows: 128, expectedUses: 32)
print(estimate.recommendation.route, estimate.reason)
if let split = estimate.split {
    print(split.boundaryBytes, split.layoutBytes, split.packedWeightBytes)
    print(estimate.splitControl.route, estimate.splitMargin as Any)
}
```

For static images, Swift takes the pixel count and the CLI infers it. The
normal `call` path gets the shape directly from the user tensors. A forecast
never certifies a route. An existing timing plan takes precedence even when
it has no row for the requested shape.

### Interpreting a score

The [cost model](../Sources/AdaptiveInference/Scheduling/ColdCosts.swift)
counts logical work in relative units. These priors have not been fitted to
device timings. They are intentionally visible and may be wrong.

| Component | Current rule |
| --- | --- |
| Arithmetic | Use the larger of logical element traffic and estimated work divided by parallelism. Scale the host dense term by twice the CPU core count, clamped to 4–32. Price standalone GPU and generated GPU products at 4× that parallelism, ANE-preferred products at 5×. The serial filters and row transforms have separate rules. |
| Boundaries | Track host, row and channel copies per value. Charge each materialization once. Standalone MPS products pack weights each time, submit and wait separately, even for adjacent GPU stages. Generated regions charge their public boundaries. |
| Specialization | Each cold GPU or ANE-preferred region adds a fixed prior plus parameter bytes. Divide by estimated uses. For a partially resident path, charge only missing blocks. Each shape has distinct residency. |
| Admission | Check activation and attention scratch, loaded weights, staging buffers, MPS row alignment, memory pressure, device availability and power conditions. The peak is a logical estimate, excluding private driver overhead. |
| Uncertainty | Increase the device term by 35%, or 65% with ANE preference, transfer and submission costs by 50% and setup by 100%. A split must still save more than 10% over the cheapest nominal intact route. Otherwise prefer the host or an intact route clearing the same host margin. |

`reference` is the CPU control. `whole` is the conservative intact choice.
`splitControl` is the cheapest nominal single-backend route including the host
and, for sequences, any staged implementation using one backend.
`splitMargin` is one minus the conservative split score divided by the
nominal intact control score. `minimumUsesForCheck` counts repetitions
needed to cover two comparisons plus cold setup against the host at the
current residency. It is not a forecast of future demand. Supplied opaque
functions, other attention strategies and host fusion rewrites require a
measured plan. For incremental calls, dense text and opaque assets see
[sequence forecasting](STREAMING.md#forecasting-a-fresh-sequence).

### What happens on a real request

Graphs containing [shared and routed experts](MOE.md#policy-and-evidence)
have an additional paired comparison. Each candidate runs the same
surrounding graph. The generated inputs and per-row checks are independent
of application data. The ordinary two-pass policy below applies to the
other structural candidates.

For a dynamic, plan-free editable graph the first call uses the host. A bounded
in-memory history counts completed calls per shape. It stores no user
tensors. At least three host timings and enough estimated reuse to amortize
the checks are required. No route changes while another check is pending.
The chosen candidate runs on two deterministic generated matrices, including
in-range indices. Each result must agree with the host at relative L2
below 0.005 **on every row**. A check can add compilation and four model
executions to one admission. Only one candidate is checked at a time,
at most eight checks per engine. Generated data cannot establish correctness
on every possible input. The actual user request executes once.

After acceptance, compare the checked route with the host. A loss of
residency or unsafe resources keeps the reference available. The median of
the latest three candidate service times must improve on the median of up
to five prior host times by more than 3%. Otherwise return to the host for
that class. This veto uses unpaired production times, so it cannot establish
a benchmark result. An error after submission propagates without replay.

`receipt.decision.coldStart` carries the forecast. `coldStatus` and `route`
show what happened. `calibrated` remains false. `graph`, `estimatedMS`,
`estimatedMJ` and `measuredGoal` stay nil. An energy or balanced request
reports the latency fallback. The advisor does not infer watts. Fixed or
frozen mode, `learning: .disabled`, an active local collector, a preparation
failure or an installed plan bypass this automatic path. The estimate
command remains available independently.

## Calibration and trust

The SHA-256 identity covers the ONNX or JSON bytes and the external weight
file when present. A standalone Safetensors identity covers the whole file. Use `--digest` or `LoadOptions(digest:)` with a trusted value.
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

For automatic enrollment, a model publisher may include `example.onnx.samples.json`, `example.safetensors.samples.json` or `tiny/adaptive-samples.json`
containing `{"version":1,"model":"<model SHA-256>","batches":[...]}` where
`batches` holds the array from `sets.json`. This optional sidecar identifies its
target model. Authenticate the sidecar separately if its source is untrusted.
`--learning disabled` skips automatic enrollment and still permits matching
cached plans. Without a plan the reference runs first. Eligible forward
calls in dynamic mode may subsequently use the analytical route described
above. Local learning from application inputs requires explicit opt-in via
the Swift API. The CLI never collects requests for training.

For measured enrollment, each generated route must agree with the host
on both development and qualification examples for its shape. Failure to prepare a specialization
excludes that shape from the comparison. The reference stays available.
Steady-state timing excludes compilation. The cost model charges measured
preparation time to cold candidates, using consecutive completed calls of
the same shape as a bounded reuse estimate in dynamic mode. A cold candidate
with unknown setup energy cannot win a measured energy comparison. With
complete steady-state energy observations, two or more eligible warm
alternatives can still be compared. Without reliable power data, an energy
request can use measured latency.
The receipt distinguishes the requested objective, the measured objective
and any unmeasured placement. No performance or energy result is claimed here.
