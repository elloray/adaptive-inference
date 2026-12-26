import Accelerate
import Foundation

/// A checked row-major tensor. Rows are independent tokens or feature vectors.
public struct Matrix: Sendable, Equatable {
    public let rows: Int
    public let columns: Int
    public let elements: [Float]

    public init(rows: Int, columns: Int, _ values: [Float]) throws {
        let count = try product([rows, columns])
        try require(count == values.count && values.allSatisfy(\.isFinite), "invalid or non-finite matrix")
        self.rows = rows
        self.columns = columns
        elements = values
    }

    public func taking(_ subset: Range<Int>) throws -> Matrix {
        try require(!subset.isEmpty && subset.lowerBound >= 0 && subset.upperBound <= rows, "invalid row range")
        return try Matrix(
            rows: subset.count, columns: columns,
            Array(elements[subset.lowerBound * columns..<subset.upperBound * columns]))
    }

    public func transpose() throws -> Matrix {
        var result = [Float](repeating: 0, count: elements.count)
        vDSP_mtrans(elements, 1, &result, 1, vDSP_Length(columns), vDSP_Length(rows))
        return try Matrix(rows: columns, columns: rows, result)
    }

    public func relativeError(to reference: Matrix) throws -> Double {
        try require(rows == reference.rows && columns == reference.columns, "inconsistent reference shape")
        var square = 0.0, norm = 0.0
        for (x, y) in zip(elements, reference.elements) {
            let d = Double(x) - Double(y)
            square += d * d
            norm += Double(y) * Double(y)
        }
        return sqrt(square) / max(sqrt(norm), 1e-12)
    }

    func map(_ f: (Float) -> Float) throws -> Matrix {
        try Matrix(rows: rows, columns: columns, elements.map(f))
    }

    func combine(_ other: Matrix, _ f: (Float, Float) -> Float) throws -> Matrix {
        try require(rows == other.rows && columns == other.columns, "unexpected broadcast")
        return try Matrix(rows: rows, columns: columns, zip(elements, other.elements).map(f))
    }

    func adding(_ bias: [Float]) throws -> Matrix {
        try require(bias.count == columns, "invalid projection bias")
        var values = elements
        for i in values.indices { values[i] += bias[i % columns] }
        return try Matrix(rows: rows, columns: columns, values)
    }

    /// Normalize after scaling the whole vector and epsilon by matching factors.
    /// Accumulation uses Float even when activations are stored as half.
    public func rmsNorm(gain: [Float], epsilon: Float) throws -> Matrix {
        try require(gain.count == columns && epsilon.isFinite && epsilon > 0, "invalid normalization")
        var y = elements
        for row in 0..<rows {
            let range = row * columns..<(row + 1) * columns
            let scale = max(y[range].reduce(Float(0)) { max($0, abs($1)) }, sqrtf(epsilon))
            var sum: Float = 0
            for i in range { y[i] /= scale; sum += y[i] * y[i] }
            let factor = 1 / sqrtf(sum / Float(columns) + epsilon / scale / scale)
            for i in range { y[i] *= factor * gain[i - range.lowerBound] }
        }
        return try Matrix(rows: rows, columns: columns, y)
    }

    public func silu() throws -> Matrix {
        try map { x in
            if x >= 0 { return x / (1 + expf(-x)) }
            let e = expf(x)
            return x * e / (1 + e)
        }
    }

    /// Scale both operands into the representable range before the half residual addition.
    public func addingHalfResidual(_ residual: Matrix, scale: Float) throws -> Matrix {
        try require(scale.isFinite && scale > 0, "invalid residual scale")
        return try combine(residual) { Float(Float16($0 / scale) + Float16($1 / scale)) * scale }
    }
}

public enum ProjectionDevice: Sendable {
    case cpu
    case gpu(MetalExecutor)

    /// Weights use [out, in]. Device completion precedes return.
    public func project(_ x: Matrix, weights: Matrix, bias: [Float]? = nil) throws -> Matrix {
        try require(weights.columns == x.columns, "projection dimension mismatch")
        _ = try product([x.rows, weights.rows, 4])
        let result: Matrix
        switch self {
        case .cpu:
            result = try Matrix(
                rows: x.rows, columns: weights.rows,
                multiply(
                    x.elements, weights.elements, rows: x.rows,
                    inner: x.columns, columns: weights.rows, transposeB: true))
        case .gpu(let executor):
            result = try executor.project(x, weights: weights)
        }
        if let bias { return try result.adding(bias) }
        return result
    }

    /// Stack independent projections on the channel axis, then split the result per token.
    public func fused(_ x: Matrix, weights: [Matrix]) throws -> [Matrix] {
        try require(
            !weights.isEmpty && weights.allSatisfy { $0.columns == x.columns }, "invalid projection group")
        let all = weights.flatMap(\.elements)
        let stacked = try Matrix(rows: all.count / x.columns, columns: x.columns, all)
        let y = try project(x, weights: stacked)
        var start = 0
        return try weights.map { weight in
            var values = [Float]()
            for token in 0..<x.rows {
                let offset = token * y.columns + start
                values.append(contentsOf: y.elements[offset..<(offset + weight.rows)])
            }
            start += weight.rows
            return try Matrix(rows: x.rows, columns: weight.rows, values)
        }
    }

    /// BC1S pointwise convolution uses [out, in] weights and [channels, sequence] data.
    public func pointwise(_ channels: Matrix, weights: Matrix) throws -> Matrix {
        try require(channels.rows == weights.columns, "pointwise input channels")
        return try project(weights, weights: channels.transpose())
    }
}

public struct SplitProjection: Sendable {
    public let output: Matrix
    public let elapsedMS, cpuMS, gpuMS, mergeMS: Double
    public let submittedBytes: Int

    /// Split on a legal independent axis. Each worker returns an owned dense slice.
    public static func run(_ x: Matrix, weights: Matrix, cpuRows: Int, gpu: MetalExecutor) async throws -> Self
    {
        try require(cpuRows > 0 && cpuRows < x.rows, "empty projection shard")
        let start = ContinuousClock.now
        @Sendable func run(_ slice: Range<Int>, on device: ProjectionDevice) throws -> (Matrix, Double) {
            let step = ContinuousClock.now
            let result = try device.project(x.taking(slice), weights: weights)
            return (result, milliseconds(.now - step))
        }
        async let left = run(0..<cpuRows, on: .cpu)
        async let right = run(cpuRows..<x.rows, on: .gpu(gpu))
        let (cpu, gpu) = try await (left, right)
        let merge = ContinuousClock.now
        let result = try Matrix(rows: x.rows, columns: weights.rows, cpu.0.elements + gpu.0.elements)
        let end = ContinuousClock.now
        return Self(
            output: result, elapsedMS: milliseconds(end - start), cpuMS: cpu.1, gpuMS: gpu.1,
            mergeMS: milliseconds(end - merge),
            submittedBytes: (weights.elements.count + (x.rows - cpuRows) * (x.columns + weights.rows)) * 4)
    }
}
