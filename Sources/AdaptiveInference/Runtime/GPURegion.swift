import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import Synchronization

/// One concrete input shape, one feed and one fetch. Intermediate tensors,
/// including both arms of a residual, stay inside a single MPSGraph invocation.
actor GPURegion {
    private let metal: MetalExecutor
    private let executable: MPSGraphExecutable
    private let rows, inputWidth, outputWidth: Int

    nonisolated static func supports(_ step: TensorProgram.Step) -> Bool {
        switch step.kernel {
        case .projection, .bias, .silu, .relu, .sigmoid, .softmax, .identity:
            return step.inputs.count == 1
        case .add, .multiply:
            return step.inputs.count == 2
        case .attention:
            return step.inputs.count == 3
        }
    }

    init(_ region: TensorRegion, rows: Int, metal: MetalExecutor) throws {
        self.metal = metal
        self.rows = rows
        inputWidth = region.inputWidth
        outputWidth = region.outputWidth
        executable = try autoreleasepool {
            try Self.compile(region, rows: rows, metal: metal)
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

    private static func compile(
        _ region: TensorRegion, rows: Int, metal: MetalExecutor
    ) throws -> MPSGraphExecutable {
        let limit = min(Int(Int32.max), metal.device.maxBufferLength / MemoryLayout<Float>.stride)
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
        let dimensions = shape(rows, region.inputWidth)
        let feed = graph.placeholder(shape: dimensions, dataType: .float32, name: nil)
        var tensors = [region.input: feed]
        let widths = region.widths
        var constants = [String: MPSGraphTensor]()
        func constant(_ key: String, _ height: Int, _ width: Int) throws -> MPSGraphTensor {
            guard let matrix = region.weights[key], matrix.rows == height, matrix.columns == width else {
                throw AdaptiveError("GPU weight shape mismatch")
            }
            if let value = constants[key] { return value }
            try checkSize(height, width)
            let bytes = matrix.elements.withUnsafeBytes { Data($0) }
            let value = graph.constant(bytes, shape: shape(height, width), dataType: .float32)
            constants[key] = value
            return value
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
            case .projection, .attention: break
            default:
                try require(
                    step.inputs.allSatisfy { widths[$0] == width }, "unexpected GPU graph broadcast")
            }
            let result: MPSGraphTensor
            switch step.kernel {
            case .projection(let key):
                let weight = try constant(key, width, channels)
                result = graph.matrixMultiplication(
                    primary: x, secondary: graph.transpose(weight, permutation: [1, 0], name: nil), name: nil)
            case .attention(let layout, let causal):
                try require(
                    channels == layout.queryWidth && width == channels
                        && widths[step.inputs[1]] == layout.kvWidth && widths[step.inputs[2]] == layout.kvWidth,
                    "GPU attention shape mismatch")
                // Bound the dense fallback even if an optimized SDPA kernel
                // can stream these scores. The caller also checks its budget.
                guard try product([layout.heads, rows, rows]) <= min(limit, 1 << 26) else {
                    throw AdmissionFailure.insufficientMemory
                }
                result = attention(graph, args, layout, rows: rows, causal: causal)
            case .bias(let key): result = graph.addition(x, try constant(key, 1, width), name: nil)
            case .add: result = graph.addition(x, args[1], name: nil)
            case .multiply: result = graph.multiplication(x, args[1], name: nil)
            case .relu: result = graph.reLU(with: x, name: nil)
            case .sigmoid: result = graph.sigmoid(with: x, name: nil)
            case .silu: result = graph.multiplication(x, graph.sigmoid(with: x, name: nil), name: nil)
            case .softmax: result = graph.softMax(with: x, axis: 1, name: nil)
            case .identity: result = graph.identity(with: x, name: nil)
            }
            tensors[step.name] = result
        }
        guard let target = tensors[region.output] else { throw AdaptiveError("invalid GPU graph output") }

        let descriptor = MPSGraphCompilationDescriptor()
        descriptor.waitForCompilationCompletion = true
        // Level 1 enables an additional heterogeneous placement pass. This
        // candidate is specifically a Metal graph with full-precision math.
        descriptor.optimizationLevel = .level0
        descriptor.reducedPrecisionFastMath = []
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

    private static func attention(
        _ graph: MPSGraph, _ args: [MPSGraphTensor], _ layout: Attention, rows: Int, causal: Bool
    ) -> MPSGraphTensor {
        let heads = layout.heads, kv = layout.kvHeads, width = layout.width
        func split(_ tensor: MPSGraphTensor, grouped: Bool) -> MPSGraphTensor {
            var x = tensor
            if grouped && kv != heads {
                // Query head h uses KV head h / (heads / kv), not h % kv.
                x = graph.reshape(x, shape: shape(rows, kv, 1, width), name: nil)
                x = graph.broadcast(x, shape: shape(rows, kv, heads / kv, width), name: nil)
            }
            x = graph.reshape(x, shape: shape(1, rows, heads, width), name: nil)
            return graph.transpose(x, permutation: [0, 2, 1, 3], name: nil)
        }
        let descriptor = MPSGraphSDPADescriptor(scale: 1 / sqrtf(Float(width)))
        descriptor.isCausal = causal
        let context = graph.scaledDotProductAttention(
            query: split(args[0], grouped: false), key: split(args[1], grouped: true),
            value: split(args[2], grouped: true), descriptor: descriptor, name: nil)
        let merged = graph.transpose(context, permutation: [0, 2, 1, 3], name: nil)
        return graph.reshape(merged, shape: shape(rows, layout.queryWidth), name: nil)
    }

    func run(_ input: Matrix) throws -> Matrix {
        try Task.checkCancellation()
        try require(input.rows == rows && input.columns == inputWidth, "wrong GPU specialization")
        return try autoreleasepool {
            let buffer = try metal.copy(input.elements)
            let feed = MPSGraphTensorData(buffer, shape: Self.shape(rows, inputWidth), dataType: .float32)
            let failure = Failure()
            let descriptor = MPSGraphExecutableExecutionDescriptor()
            descriptor.waitUntilCompleted = true
            descriptor.completionHandler = { _, error in
                if let error { failure.message.withLock { $0 = error.localizedDescription } }
            }
            // Synchronous run, with the executable's default CPU synchronization.
            let outputs = executable.run(
                with: metal.queue, inputs: [feed], results: nil, executionDescriptor: descriptor)
            try failure.check()
            guard outputs.count == 1, let value = outputs.first, value.dataType == .float32,
                value.shape == Self.shape(rows, outputWidth)
            else { throw AdaptiveError("unexpected GPU result") }
            var result = [Float](repeating: 0, count: rows * outputWidth)
            result.withUnsafeMutableBytes { raw in
                value.mpsndarray().readBytes(raw.baseAddress!, strideBytes: nil)
            }
            return try Matrix(rows: rows, columns: outputWidth, result)
        }
    }
}
