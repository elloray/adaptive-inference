import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import Synchronization

/// One concrete input shape, one feed and one fetch. Intermediate tensors,
/// including both arms of a residual, stay inside a single MPSGraph invocation.
actor GPURegion {
    nonisolated let order: ResidentTensor.Order
    nonisolated let halfPrecision: Bool
    nonisolated let rows: Int
    private let metal: MetalExecutor
    private let executable: MPSGraphExecutable
    private let inputWidth, outputWidth: Int

    nonisolated static func supports(_ step: TensorProgram.Step) -> Bool {
        switch step.kernel {
        case .projection, .convolution, .bias, .silu, .relu, .sigmoid, .softmax, .identity, .normalize,
            .leakyRelu, .mean, .channel, .unary, .slice, .cumulativeSum:
            return step.inputs.count == 1
        case .add, .multiply, .binary:
            return step.inputs.count == 2
        case .concatenate: return step.inputs.count >= 2
        case .mixture, .spatial, .reduce, .function, .gather, .rotary, .rotaryTable, .recurrent: return false
        case .attention:
            return step.inputs.count == 3
        }
    }

    init(
        _ region: TensorRegion, rows: Int, metal: MetalExecutor, order: ResidentTensor.Order = .rows,
        halfPrecision: Bool = false
    ) throws {
        self.order = order
        self.halfPrecision = halfPrecision
        self.metal = metal
        self.rows = rows
        inputWidth = region.inputWidth
        outputWidth = region.outputWidth
        executable = try autoreleasepool {
            try Self.compile(region, rows: rows, metal: metal, order: order, halfPrecision: halfPrecision)
        }
    }

    // Framework callbacks can arrive on a different thread. No graph objects
    // or input data cross this boundary.
    private final class Failure: Sendable {
        let message = Mutex<String?>(nil)

        func check() throws {
            if let text = message.withLock({ $0 }) { throw AdaptiveError(text) }
        }
    }

    private static func shape(_ dimensions: Int...) -> [NSNumber] {
        dimensions.map { NSNumber(value: $0) }
    }

    private static func dimensions(_ order: ResidentTensor.Order, _ rows: Int, _ channels: Int) -> [NSNumber] {
        order == .channels ? shape(channels, rows) : shape(rows, channels)
    }

    private static func compile(
        _ region: TensorRegion, rows: Int, metal: MetalExecutor, order: ResidentTensor.Order,
        halfPrecision: Bool
    ) throws -> MPSGraphExecutable {
        let mpsType: MPSDataType = halfPrecision ? .float16 : .float32
        let elemStride = halfPrecision ? MemoryLayout<Float16>.stride : MemoryLayout<Float>.stride
        let limit = min(Int(Int32.max), metal.device.maxBufferLength / elemStride)
        func checkSize(_ height: Int, _ width: Int) throws {
            guard try product([height, width]) <= limit else { throw AdmissionFailure.insufficientMemory }
        }
        try require(
            region.steps.last?.name == region.output && region.input != region.output
                && region.widths[region.input] == region.inputWidth
                && region.widths[region.output] == region.outputWidth,
            "invalid GPU graph boundary")
        try checkSize(rows, region.inputWidth)
        try checkSize(rows, region.outputWidth)
        let graph = MPSGraph()
        let channelMajor = order == .channels
        let channelAxis = channelMajor ? 0 : 1
        let dimensions = Self.dimensions(order, rows, region.inputWidth)
        let feed = graph.placeholder(shape: dimensions, dataType: .float32, name: nil)
        let computeFeed = halfPrecision ? graph.cast(feed, to: .float16, name: nil) : feed
        var tensors = [region.input: computeFeed]
        let widths = region.widths
        var constants = [String: MPSGraphTensor]()
        func constant(_ key: String, _ height: Int, _ width: Int) throws -> MPSGraphTensor {
            guard let matrix = region.weights[key], matrix.rows == height, matrix.columns == width else {
                throw AdaptiveError("GPU weight shape mismatch")
            }
            if let value = constants[key] { return value }
            try checkSize(height, width)
            let value: MPSGraphTensor
            if halfPrecision {
                let halves = matrix.elements.map(Float16.init)
                let bytes = halves.withUnsafeBytes { Data($0) }
                value = graph.constant(bytes, shape: shape(height, width), dataType: .float16)
            } else {
                let bytes = matrix.elements.withUnsafeBytes { Data($0) }
                value = graph.constant(bytes, shape: shape(height, width), dataType: .float32)
            }
            constants[key] = value
            return value
        }

        func vector(_ key: String, _ width: Int) throws -> MPSGraphTensor {
            let value = try constant(key, 1, width)
            return channelMajor ? graph.reshape(value, shape: shape(width, 1), name: nil) : value
        }

        for step in region.steps {
            try Task.checkCancellation()
            guard supports(step), tensors[step.name] == nil, let width = widths[step.name],
                let source = step.inputs.first, let channels = widths[source]
            else { throw AdaptiveError("invalid GPU graph step") }
            try checkSize(rows, width)
            let args = try step.inputs.map { name -> MPSGraphTensor in
                guard let value = tensors[name] else { throw AdaptiveError("missing GPU graph input") }
                return value
            }
            let x = args[0]
            switch step.kernel {
            case .projection, .convolution, .attention: break
            case .binary:
                let dims = step.inputs.compactMap { widths[$0] }
                try require(
                    dims.count == 2 && dims.max() == width && dims.allSatisfy { $0 == width || $0 == 1 },
                    "invalid GPU broadcast")
            case .slice(let start, let count):
                try require(
                    width == count && start >= 0 && start < channels && width <= channels - start,
                    "invalid GPU channel slice")
            case .mean: try require(width == 1, "invalid GPU mean shape")
            case .concatenate:
                var available = width
                for input in step.inputs {
                    guard let d = widths[input], d <= available else { throw AdaptiveError("invalid GPU concatenation") }
                    available -= d
                }
                try require(available == 0, "invalid GPU concatenation")
            default:
                try require(
                    step.inputs.allSatisfy { widths[$0] == width }, "unexpected GPU graph broadcast")
            }
            try step.kernel.validate(width: channels, weights: region.weights)
            let result: MPSGraphTensor
            switch step.kernel {
            case .projection(let key):
                let weight = try constant(key, width, channels)
                if channelMajor {
                    result = graph.matrixMultiplication(primary: weight, secondary: x, name: nil)
                } else {
                    result = graph.matrixMultiplication(
                        primary: x, secondary: graph.transpose(weight, permutation: [1, 0], name: nil), name: nil)
                }
            case .convolution(let conv, let key):
                let group = channels / conv.groups
                let weights = try constant(key, width, group * conv.taps)
                let filter = graph.reshape(weights, shape: shape(width, group, 1, conv.taps), name: nil)
                guard let descriptor = MPSGraphConvolution2DOpDescriptor(
                    strideInX: 1, strideInY: 1, dilationRateInX: conv.dilation, dilationRateInY: 1,
                    groups: conv.groups, paddingLeft: conv.left, paddingRight: conv.right,
                    paddingTop: 0, paddingBottom: 0, paddingStyle: .explicit,
                    dataLayout: .NCHW, weightsLayout: .OIHW)
                else { throw AdmissionFailure.unavailable }
                let transposed = channelMajor ? x : graph.transpose(x, permutation: [1, 0], name: nil)
                let input = graph.reshape(transposed, shape: shape(1, channels, 1, rows), name: nil)
                let y = graph.convolution2D(input, weights: filter, descriptor: descriptor, name: nil)
                let flattened = graph.reshape(y, shape: shape(width, rows), name: nil)
                result = channelMajor ? flattened : graph.transpose(flattened, permutation: [1, 0], name: nil)
            case .attention(let layout, let causal, let window):
                try require(
                    channels == layout.queryWidth && width == channels
                        && widths[step.inputs[1]] == layout.kvWidth && widths[step.inputs[2]] == layout.kvWidth,
                    "GPU attention shape mismatch")
                // Bound the dense fallback even if an optimized SDPA kernel
                // can stream these scores. The caller also checks its budget.
                guard try product([layout.heads, rows, rows]) <= min(limit, 1 << 26) else {
                    throw AdmissionFailure.insufficientMemory
                }
                result = attention(
                    graph, args, layout, rows: rows, causal: causal, window: window, channelMajor: channelMajor)
            case .bias(let key): result = graph.addition(x, try vector(key, width), name: nil)
            case .add: result = graph.addition(x, args[1], name: nil)
            case .multiply: result = graph.multiplication(x, args[1], name: nil)
            case .relu: result = graph.reLU(with: x, name: nil)
            case .sigmoid: result = graph.sigmoid(with: x, name: nil)
            case .silu: result = graph.multiplication(x, graph.sigmoid(with: x, name: nil), name: nil)
            case .softmax: result = graph.softMax(with: x, axis: channelAxis, name: nil)
            case .identity: result = graph.identity(with: x, name: nil)
            case .unary(let op): result = unary(graph, x, op, axis: channelAxis, dataType: mpsType)
            case .leakyRelu(let alpha): result = graph.leakyReLU(with: x, alpha: Double(alpha), name: nil)
            case .binary(let op): result = binary(graph, x, args[1], op)
            case .channel(let op, let name, let left):
                guard let m = region.weights[name] else { throw AdaptiveError("missing GPU constant") }
                let y = try vector(name, m.columns)
                result = binary(graph, left ? y : x, left ? x : y, op)
            case .slice(let start, let count):
                result = graph.sliceTensor(x, dimension: channelAxis, start: start, length: count, name: nil)
            case .mean: result = graph.mean(of: x, axes: [NSNumber(value: channelAxis)], name: nil)
            case .concatenate:
                result = args.dropFirst().reduce(x) { graph.concatTensor($0, with: $1, dimension: channelAxis, name: nil) }
            case .normalize(let kind, let gain, let bias, let epsilon):
                guard let size = region.weights[gain]?.columns else { throw AdaptiveError("missing GPU gain") }
                // Keep one channel group on axis 1 in both layouts.
                // [G,D,S] × [D,1] or [S*G,D] × [1,D].
                let g = try vector(gain, size)
                let offset = try bias.map { try vector($0, size) }
                let groups = channels / size
                let grouped = graph.reshape(
                    x, shape: channelMajor ? shape(groups, size, rows) : shape(rows * groups, size), name: nil)
                let centered = kind == .layerNorm
                    ? graph.subtraction(grouped, graph.mean(of: grouped, axes: [1], name: nil), name: nil)
                    : grouped
                let squared = graph.multiplication(centered, centered, name: nil)
                let variance = graph.mean(of: squared, axes: [1], name: nil)
                let eps = graph.constant(Double(epsilon), dataType: mpsType)
                let scale = graph.reciprocalSquareRoot(graph.addition(variance, eps, name: nil), name: nil)
                let scaled = graph.multiplication(graph.multiplication(centered, scale, name: nil), g, name: nil)
                let y = offset.map { graph.addition(scaled, $0, name: nil) } ?? scaled
                result = graph.reshape(y, shape: Self.dimensions(order, rows, channels), name: nil)
            case .cumulativeSum(let exclusive):
                result = graph.cumulativeSum(x, axis: 1 - channelAxis, exclusive: exclusive, reverse: false, name: nil)
            case .mixture, .spatial, .reduce, .function, .gather, .rotary, .rotaryTable, .recurrent: throw AdmissionFailure.unavailable
            }
            tensors[step.name] = result
        }
        guard let rawTarget = tensors[region.output] else { throw AdaptiveError("invalid GPU graph output") }
        let target = halfPrecision ? graph.cast(rawTarget, to: .float32, name: nil) : rawTarget

        let descriptor = MPSGraphCompilationDescriptor()
        descriptor.waitForCompilationCompletion = true
        // Keep level0 so MPSGraph executes purely on Metal GPU (avoiding implicit
        // ANE lowering on FP32 feed/fetch boundaries) while enabling FP16 fast math.
        descriptor.optimizationLevel = .level0
        descriptor.reducedPrecisionFastMath = halfPrecision ? .allowFP16Intermediates : []
        let failure = Failure()
        descriptor.compilationCompletionHandler = { _, error in
            if let error { failure.message.withLock { $0 = error.localizedDescription } }
        }
        let executable = graph.compile(
            with: MPSGraphDevice(mtlDevice: metal.device),
            feeds: [feed: MPSGraphShapedType(shape: dimensions, dataType: .float32)],
            targetTensors: [target], targetOperations: nil, compilationDescriptor: descriptor)
        try failure.check()
        return executable
    }

    private static func binary(
        _ g: MPSGraph, _ x: MPSGraphTensor, _ y: MPSGraphTensor, _ op: TensorProgram.Binary
    ) -> MPSGraphTensor {
        switch op {
        case .add: g.addition(x, y, name: nil)
        case .subtract: g.subtraction(x, y, name: nil)
        case .multiply: g.multiplication(x, y, name: nil)
        case .divide: g.division(x, y, name: nil)
        case .power: g.power(x, y, name: nil)
        case .minimum: g.minimum(x, y, name: nil)
        case .maximum: g.maximum(x, y, name: nil)
        }
    }

    private static func unary(
        _ g: MPSGraph, _ x: MPSGraphTensor, _ op: TensorProgram.Unary, axis: Int,
        dataType: MPSDataType = .float32
    ) -> MPSGraphTensor {
        func scalar(_ value: Double) -> MPSGraphTensor { g.constant(value, dataType: dataType) }
        switch op {
        case .tanh: return g.tanh(with: x, name: nil)
        case .erf: return g.erf(with: x, name: nil)
        case .negate: return g.negative(with: x, name: nil)
        case .absolute: return g.absolute(with: x, name: nil)
        case .exp: return g.exponent(with: x, name: nil)
        case .log: return g.logarithm(with: x, name: nil)
        case .sqrt: return g.squareRoot(with: x, name: nil)
        case .reciprocal: return g.reciprocal(with: x, name: nil)
        case .logSoftmax:
            let maxValue = g.reductionMaximum(with: x, axis: axis, name: nil)
            let centered = g.subtraction(x, maxValue, name: nil)
            let sum = g.reductionSum(with: g.exponent(with: centered, name: nil), axis: axis, name: nil)
            return g.subtraction(centered, g.logarithm(with: sum, name: nil), name: nil)
        case .gelu, .geluTanh:
            let gate: MPSGraphTensor
            if op == .gelu {
                gate = g.erf(with: g.multiplication(x, scalar(1 / sqrt(2.0)), name: nil), name: nil)
            } else {
                let xx = g.multiplication(x, x, name: nil)
                let cubic = g.multiplication(g.multiplication(xx, x, name: nil), scalar(0.044715), name: nil)
                let v = g.multiplication(g.addition(x, cubic, name: nil), scalar(sqrt(2 / Double.pi)), name: nil)
                gate = g.tanh(with: v, name: nil)
            }
            let half = g.multiplication(x, scalar(0.5), name: nil)
            return g.multiplication(half, g.addition(gate, scalar(1), name: nil), name: nil)
        }
    }

    private static func attention(
        _ graph: MPSGraph, _ args: [MPSGraphTensor], _ layout: Attention, rows: Int, causal: Bool,
        window: Int?, channelMajor: Bool
    ) -> MPSGraphTensor {
        let heads = layout.heads, kv = layout.kvHeads, width = layout.width
        func split(_ tensor: MPSGraphTensor, grouped: Bool) -> MPSGraphTensor {
            var x = tensor
            if channelMajor {
                if grouped && kv != heads {
                    x = graph.reshape(x, shape: shape(kv, 1, width, rows), name: nil)
                    x = graph.broadcast(x, shape: shape(kv, heads / kv, width, rows), name: nil)
                }
                x = graph.reshape(x, shape: shape(1, heads, width, rows), name: nil)
                return graph.transpose(x, permutation: [0, 1, 3, 2], name: nil)
            }
            if grouped && kv != heads {
                // Query head h uses KV head h / (heads / kv), not h % kv.
                x = graph.reshape(x, shape: shape(rows, kv, 1, width), name: nil)
                x = graph.broadcast(x, shape: shape(rows, kv, heads / kv, width), name: nil)
            }
            x = graph.reshape(x, shape: shape(1, rows, heads, width), name: nil)
            return graph.transpose(x, permutation: [0, 2, 1, 3], name: nil)
        }
        let descriptor = MPSGraphSDPADescriptor(scale: 1 / sqrtf(Float(width)))
        if let window, window < rows {
            // SDPA allows either a causal flag or an additive mask. Combine
            // both bounds in one broadcast mask, shared by all query heads.
            var mask = [Float](repeating: -.infinity, count: rows * rows)
            for i in 0..<rows {
                for j in max(0, i + 1 - window)...i { mask[i * rows + j] = 0 }
            }
            descriptor.maskTensor = graph.constant(
                mask.withUnsafeBytes { Data($0) }, shape: shape(1, 1, rows, rows), dataType: .float32)
        } else {
            descriptor.isCausal = causal
        }
        let context = graph.scaledDotProductAttention(
            query: split(args[0], grouped: false), key: split(args[1], grouped: true),
            value: split(args[2], grouped: true), descriptor: descriptor, name: nil)
        if channelMajor {
            let merged = graph.transpose(context, permutation: [0, 1, 3, 2], name: nil)
            return graph.reshape(merged, shape: shape(layout.queryWidth, rows), name: nil)
        }
        let merged = graph.transpose(context, permutation: [0, 2, 1, 3], name: nil)
        return graph.reshape(merged, shape: shape(rows, layout.queryWidth), name: nil)
    }

    func run(_ input: Matrix) throws -> Matrix {
        try run(ResidentTensor(input, order: order, metal: metal)).value.host()
    }

    func run(_ input: ResidentTensor) throws -> ResidentResult {
        try Task.checkCancellation()
        try ExecutionLifecycle.shared.beginGPUWork()
        defer { ExecutionLifecycle.shared.endGPUWork() }
        try require(
            input.order == order && input.rows == rows && input.columns == inputWidth
                && input.buffer.device === metal.device, "wrong GPU specialization or device")
        return try autoreleasepool {
            let feed = MPSGraphTensorData(input.buffer, shape: Self.dimensions(order, rows, inputWidth), dataType: .float32)
            let result = try ResidentTensor(rows: rows, columns: outputWidth, order: order, metal: metal)
            let target = MPSGraphTensorData(result.buffer, shape: Self.dimensions(order, rows, outputWidth), dataType: .float32)
            let failure = Failure()
            let descriptor = MPSGraphExecutableExecutionDescriptor()
            descriptor.waitUntilCompleted = true
            descriptor.completionHandler = { _, error in
                if let error { failure.message.withLock { $0 = error.localizedDescription } }
            }
            let outputs = executable.run(
                with: metal.queue, inputs: [feed], results: [target], executionDescriptor: descriptor)
            try failure.check()
            guard outputs.count == 1, let value = outputs.first, value.dataType == .float32,
                value.shape == Self.dimensions(order, rows, outputWidth)
            else { throw AdaptiveError("unexpected GPU result") }
            // A framework may return a different wrapper. Never read unfilled
            // storage, and do not write into a potentially aliased source.
            if value !== target {
                let actual = try ResidentTensor(rows: rows, columns: outputWidth, order: order, metal: metal)
                value.mpsndarray().readBytes(actual.buffer.contents(), strideBytes: nil)
                return ResidentResult(value: actual, copied: true)
            }
            return ResidentResult(value: result, copied: false)
        }
    }

    /// Non-blocking MPSGraph execution bridged cleanly into Swift concurrency.
    func runAsync(_ input: ResidentTensor) async throws -> ResidentResult {
        try Task.checkCancellation()
        try require(
            input.order == order && input.rows == rows && input.columns == inputWidth
                && input.buffer.device === metal.device, "wrong GPU specialization or device")
        // Allocate output storage BEFORE acquiring the in-flight GPU lease so an
        // allocation failure cannot leak `ExecutionLifecycle.inFlightGPUCount`.
        let feed = MPSGraphTensorData(input.buffer, shape: Self.dimensions(order, rows, inputWidth), dataType: .float32)
        let result = try ResidentTensor(rows: rows, columns: outputWidth, order: order, metal: metal)
        let target = MPSGraphTensorData(result.buffer, shape: Self.dimensions(order, rows, outputWidth), dataType: .float32)
        let expectedShape = Self.dimensions(order, rows, outputWidth)
        let queue = metal.queue
        let exec = executable
        let m = metal
        let r = rows, w = outputWidth, o = order
        try ExecutionLifecycle.shared.beginGPUWork()
        return try await withCheckedThrowingContinuation { continuation in
            let descriptor = MPSGraphExecutableExecutionDescriptor()
            descriptor.waitUntilCompleted = false
            descriptor.completionHandler = { results, error in
                ExecutionLifecycle.shared.endGPUWork()
                if let error {
                    continuation.resume(throwing: AdaptiveError(error.localizedDescription))
                    return
                }
                guard results.count == 1, let value = results.first, value.dataType == .float32,
                    value.shape == expectedShape
                else {
                    continuation.resume(throwing: AdaptiveError("unexpected GPU result"))
                    return
                }
                if value !== target {
                    do {
                        let actual = try ResidentTensor(rows: r, columns: w, order: o, metal: m)
                        value.mpsndarray().readBytes(actual.buffer.contents(), strideBytes: nil)
                        continuation.resume(returning: ResidentResult(value: actual, copied: true))
                    } catch {
                        continuation.resume(throwing: error)
                    }
                } else {
                    continuation.resume(returning: ResidentResult(value: result, copied: false))
                }
            }
            _ = exec.run(with: queue, inputs: [feed], results: [target], executionDescriptor: descriptor)
        }
    }
}
