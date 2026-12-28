import Foundation
import CoreAI

/// An optional transport for small graph requests and calibration fixtures.
/// Applications that already have NDArrays can call FunctionInput directly.
public struct TensorValues: Codable, Sendable {
    public enum DType: String, Sendable, Codable {
        case float32, float16, int8, int16, int32, int64, uint8, uint16, uint32, uint64
    }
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
        // large integers outside the consecutive safe-integer interval.
        if dtype == .int64 || dtype == .uint64 {
            try require(
                values.allSatisfy {
                    abs($0) < 9_007_199_254_740_992 && Int64(exactly: $0) != nil
                        && (dtype != .uint64 || $0 >= 0)
                }, "64-bit integer outside the exact JSON range")
        }
    }

    public init(_ tensor: NDArray) throws {
        let shape = tensor.shape
        switch tensor.scalarType {
        case .float32:
            try self.init(shape: shape, dtype: .float32, values: tensor.values(Float.self).map(Double.init))
        case .float16:
            try self.init(shape: shape, dtype: .float16, values: tensor.values(Float16.self).map(Double.init))
        case .int8:
            try self.init(shape: shape, dtype: .int8, values: tensor.values(Int8.self).map(Double.init))
        case .int16:
            try self.init(shape: shape, dtype: .int16, values: tensor.values(Int16.self).map(Double.init))
        case .int32:
            try self.init(shape: shape, dtype: .int32, values: tensor.values(Int32.self).map(Double.init))
        case .int64:
            try self.init(shape: shape, dtype: .int64, values: tensor.values(Int64.self).map(Double.init))
        case .uint8:
            try self.init(shape: shape, dtype: .uint8, values: tensor.values(UInt8.self).map(Double.init))
        case .uint16:
            try self.init(shape: shape, dtype: .uint16, values: tensor.values(UInt16.self).map(Double.init))
        case .uint32:
            try self.init(shape: shape, dtype: .uint32, values: tensor.values(UInt32.self).map(Double.init))
        case .uint64:
            // The initializer reference Double.init can resolve to init(bitPattern:) for UInt64.
            try self.init(shape: shape, dtype: .uint64, values: tensor.values(UInt64.self).map { Double($0) })
        default: throw AdaptiveError("unsupported transport data type")
        }
    }

    public func materialize() throws -> NDArray {
        try validate()
        func integers<T: FixedWidthInteger & Scalar>(_ type: T.Type) throws -> NDArray {
            let exact = try values.map { v -> T in
                guard let i = T(exactly: v) else { throw AdaptiveError("invalid \(dtype.rawValue)") }
                return i
            }
            return try NDArray(exact, shape)
        }
        switch dtype {
        case .float32:
            let x = values.map(Float.init)
            try require(x.allSatisfy(\.isFinite), "float32 input overflow")
            return try NDArray(x, shape)
        case .float16:
            let x = values.map(Float16.init)
            try require(x.allSatisfy(\.isFinite), "float16 input overflow")
            return try NDArray(x, shape)
        case .int8: return try integers(Int8.self)
        case .int16: return try integers(Int16.self)
        case .int32: return try integers(Int32.self)
        case .int64: return try integers(Int64.self)
        case .uint8: return try integers(UInt8.self)
        case .uint16: return try integers(UInt16.self)
        case .uint32: return try integers(UInt32.self)
        case .uint64: return try integers(UInt64.self)
        }
    }

    public static func equivalent(
        _ output: [String: NDArray], _ reference: [String: NDArray],
        tolerance: Double = 0.005
    ) throws -> Bool {
        try ProgramResponse.matches(output, reference, tolerance: tolerance)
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
