import Foundation
import CoreAI

/// An optional transport for small graph requests and calibration fixtures.
/// Applications that already have NDArrays can call FunctionInput directly.
public struct TensorValues: Codable, Sendable {
    public enum DType: String, Sendable, Codable { case float32, float16, int32, int64, uint16 }
    public let shape: [Int]
    public let dtype: DType
    public let values: [Double]

    public init(shape: [Int], dtype: DType, values: [Double]) throws {
        self.shape = shape
        self.dtype = dtype
        self.values = values
        try validate()
    }

    private func validate() throws {
        let n = try product(shape)
        try require(n == values.count && values.allSatisfy(\.isFinite), "invalid tensor data")
        // JSON transport represents numbers as Double. Never silently round
        // Int64 tensor values outside the consecutive safe-integer interval.
        if dtype == .int64 {
            try require(
                values.allSatisfy { abs($0) < 9_007_199_254_740_992 && Int64(exactly: $0) != nil },
                "int64 tensor outside the exact JSON range")
        }
    }

    public init(_ tensor: NDArray) throws {
        switch tensor.scalarType {
        case .float32:
            try self.init(
                shape: tensor.shape, dtype: .float32, values: tensor.values(Float.self).map(Double.init))
        case .float16:
            try self.init(
                shape: tensor.shape, dtype: .float16, values: tensor.values(Float16.self).map(Double.init))
        case .int32:
            try self.init(
                shape: tensor.shape, dtype: .int32, values: tensor.values(Int32.self).map(Double.init))
        case .int64:
            try self.init(
                shape: tensor.shape, dtype: .int64, values: tensor.values(Int64.self).map(Double.init))
        case .uint16:
            try self.init(
                shape: tensor.shape, dtype: .uint16, values: tensor.values(UInt16.self).map(Double.init))
        default: throw AdaptiveError("unsupported transport data type")
        }
    }

    public func materialize() throws -> NDArray {
        try validate()
        switch dtype {
        case .float32:
            let x = values.map(Float.init)
            try require(x.allSatisfy(\.isFinite), "float32 input overflow")
            return try NDArray(x, shape)
        case .float16:
            let x = values.map(Float16.init)
            try require(x.allSatisfy(\.isFinite), "float16 input overflow")
            return try NDArray(x, shape)
        case .int32:
            return try NDArray(
                values.map { v -> Int32 in
                    guard let i = Int32(exactly: v) else { throw AdaptiveError("invalid int32") }
                    return i
                }, shape)
        case .int64:
            return try NDArray(values.map { Int64($0) }, shape)
        case .uint16:
            return try NDArray(
                values.map { v -> UInt16 in
                    guard let i = UInt16(exactly: v) else { throw AdaptiveError("invalid uint16") }
                    return i
                }, shape)
        }
    }

    public static func equivalent(
        _ output: [String: NDArray], _ reference: [String: NDArray],
        tolerance: Double = 0.005
    ) throws -> Bool {
        guard output.keys == reference.keys, tolerance > 0, tolerance.isFinite else { return false }
        for (key, tensor) in output {
            let a = try Self(tensor), b = try Self(reference.tensor(key))
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            if a.dtype == .int32 || a.dtype == .int64 || a.dtype == .uint16 {
                if a.values != b.values { return false }
                continue
            }
            var sum = 0.0, residual = 0.0
            for (x, y) in zip(a.values, b.values) {
                sum += y * y
                residual += (x - y) * (x - y)
            }
            if !(sqrt(residual) / max(sqrt(sum), 1e-12) < tolerance) { return false }
        }
        return true
    }
}

public struct FunctionCall: Codable, Sendable {
    public let entry: String
    public let inputs: [String: TensorValues]

    public init(entry: String, inputs: [String: TensorValues]) {
        self.entry = entry
        self.inputs = inputs
    }

    public func materialize() throws -> FunctionInput {
        try FunctionInput(entry, inputs.mapValues { try $0.materialize() })
    }
}
