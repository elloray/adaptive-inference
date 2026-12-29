import CoreAI
import CoreML
import Foundation
import Metal

/// Canonical ANE sequence-length bucketing. Prevents compiling a brand-new
/// ANE/Core ML specialization (and duplicating model weights) for every
/// arbitrary `prompt % chunk` tail shape on iPhone 18 Pro+ and iPad.
public struct ShapeBucket: Equatable, Hashable, Codable, Sendable {
    public static let canonical = ShapeBucket(buckets: [1, 32, 64, 128, 256, 512, 1024])
    public let buckets: [Int]

    public init(buckets: [Int]) {
        self.buckets = Array(Set(buckets.filter { $0 > 0 })).sorted()
    }

    /// Selects the smallest bucket `>= rows` (capped at `maxRows`).
    public func select(for rows: Int, maxRows: Int = Int.max) throws -> Int {
        try require(rows > 0 && maxRows >= rows, "invalid row count for shape bucket")
        if let hit = buckets.first(where: { $0 >= rows && $0 <= maxRows }) {
            return hit
        }
        return min(rows, maxRows)
    }

    /// Returns deduplicated specialization shapes for a prompt + decode stream,
    /// collapsing arbitrary tails onto canonical buckets.
    public func streamSpecializations(prompt: Int, chunkRows: Int, decoding: Bool) throws -> [Int] {
        try require(prompt > 0 && chunkRows > 0, "invalid stream bucket parameters")
        let full = try select(for: min(prompt, chunkRows), maxRows: chunkRows)
        let tail = prompt % full
        var shapes = [full]
        if tail > 0 {
            let tailBucket = try select(for: tail, maxRows: full)
            if !shapes.contains(tailBucket) { shapes.append(tailBucket) }
        }
        if decoding && !shapes.contains(1) { shapes.append(1) }
        return shapes
    }

    /// Zero-pads rows up to `bucketRows` so static ANE functions execute without recompilation.
    public static func pad(_ input: Matrix, to bucketRows: Int) throws -> (padded: Matrix, validRows: Int) {
        try require(bucketRows >= input.rows, "bucket smaller than input rows")
        if bucketRows == input.rows { return (input, input.rows) }
        var values = input.elements
        values.append(contentsOf: repeatElement(Float(0), count: (bucketRows - input.rows) * input.columns))
        return (try Matrix(rows: bucketRows, columns: input.columns, values), input.rows)
    }

    public static func unpad(_ output: Matrix, validRows: Int) throws -> Matrix {
        if validRows == output.rows { return output }
        return try output.taking(0..<validRows)
    }

    /// Additive attention mask (`0` for valid causal positions, `-1e4` for padded slots).
    public static func causalPaddingMask(validRows: Int, bucketRows: Int) throws -> [Float] {
        try require(validRows > 0 && validRows <= bucketRows, "invalid causal mask bounds")
        var mask = [Float](repeating: -1e4, count: bucketRows * bucketRows)
        for q in 0..<validRows {
            for k in 0...q {
                mask[q * bucketRows + k] = 0
            }
        }
        return mask
    }
}

/// Modern Core ML configuration helper for multi-function MIL `.mlpackage` / `.mlmodelc`
/// assets (sharing one weight blob across `prefill` and `decode` functions on Dual ANE).
public enum ModernCoreMLConfig {
    public static func make(
        preference: Preference,
        functionName: String? = nil,
        allowLowPrecisionGPU: Bool = true,
        infrequentReshape: Bool = true
    ) -> MLModelConfiguration {
        let config = preference.coreMLConfiguration
        config.allowLowPrecisionAccumulationOnGPU = allowLowPrecisionGPU
        if let functionName { config.functionName = functionName }
        var hints = MLOptimizationHints()
        hints.reshapeFrequency = infrequentReshape ? .infrequent : .frequent
        config.optimizationHints = hints
        return config
    }
}

/// Zero-copy bridge between Metal unified-memory buffers (`MTLBuffer`) and Core AI
/// `InferenceFunction` inputs/outputs in native FP16 or FP32 without host `[Float]` staging.
public enum CoreAIZeroCopyBridge {
    /// Executes a stateless 1-input/1-output Core AI function binding the caller's
    /// `MTLBuffer` directly via `NDArray.RawView(metalBuffer:)` and `MutableRawView(metalBuffer:)`.
    public static func runMetal(
        function fn: InferenceFunction,
        inputName: String,
        outputName: String,
        inputBuffer: sending any MTLBuffer,
        outputBuffer: sending any MTLBuffer,
        inputDescriptor: NDArrayDescriptor,
        outputDescriptor: NDArrayDescriptor
    ) async throws {
        try require(
            !inputDescriptor.hasDynamicShape && !outputDescriptor.hasDynamicShape
                && inputDescriptor.interleaveLayout == nil && outputDescriptor.interleaveLayout == nil,
            "zero-copy Metal binding requires static dense descriptors")
        try require(
            inputBuffer.length >= inputDescriptor.minimumByteCount
                && outputBuffer.length >= outputDescriptor.minimumByteCount,
            "MTLBuffer smaller than Core AI descriptor minimumByteCount")

        var inputs = InferenceFunction.Inputs()
        var outputs = InferenceFunction.MutableViews()
        inputs.insert(
            NDArray.RawView(
                metalBuffer: inputBuffer,
                scalarType: inputDescriptor.scalarType,
                shape: inputDescriptor.shape,
                strides: inputDescriptor.preferredStrides),
            for: inputName)
        outputs.insert(
            NDArray.MutableRawView(
                metalBuffer: outputBuffer,
                scalarType: outputDescriptor.scalarType,
                shape: outputDescriptor.shape,
                strides: outputDescriptor.preferredStrides),
            for: outputName)
        _ = try await fn.run(inputs: inputs, outputViews: outputs)
    }
}
