import CoreAI
import Foundation

extension Int8: Scalar { static let kind = NDArray.ScalarType.int8 }
extension UInt8: Scalar { static let kind = NDArray.ScalarType.uint8 }
extension Int16: Scalar { static let kind = NDArray.ScalarType.int16 }
extension UInt32: Scalar { static let kind = NDArray.ScalarType.uint32 }
extension UInt64: Scalar { static let kind = NDArray.ScalarType.uint64 }

/// Only synthetic inputs are constructed from Float. Live bfloat16
/// arrays are copied as bytes and widened only for numerical comparison.
struct ProgramBFloat16: Scalar, Sendable {
    static let kind = NDArray.ScalarType.bfloat16
    static let zero = Self(bits: 0)
    let bits: UInt16

    init(bits: UInt16) { self.bits = bits }
    init(probe: Float) { bits = UInt16(truncatingIfNeeded: probe.bitPattern >> 16) }
    var value: Float { Float(bitPattern: UInt32(bits) << 16) }
}

extension NDArray.ScalarType {
    var isProbeFloat: Bool { self == .float16 || self == .float32 || self == .bfloat16 }

    var probeWidth: Int? {
        switch self {
        case .int8, .uint8: 1
        case .float16, .bfloat16, .int16, .uint16: 2
        case .float32, .int32, .uint32: 4
        case .int64, .uint64: 8
        default: nil
        }
    }
}

/// Shape and scalar type are the only output information kept after a call.
/// No NDArray, raw bytes, per-input values or application-derived hashes.
struct ProgramTensor: Hashable, Sendable {
    let shape: [Int]
    let type: NDArray.ScalarType

    func matches(_ descriptor: NDArrayDescriptor) -> Bool {
        type == descriptor.scalarType && shape.count == descriptor.shape.count
            && zip(descriptor.shape, shape).allSatisfy { $1 > 0 && ($0 < 0 || $0 == $1) }
    }

    var bytes: Int {
        get throws {
            guard let width = type.probeWidth else { throw AdmissionFailure.unavailable }
            return try product(shape + [width])
        }
    }
}

struct ProgramResponse: Hashable, Sendable {
    // Bound metadata collection and synthetic work separately from
    // real inference. Long multi-channel prompts can fit in a few MiB.
    static let maximumElements = 8 << 20
    static let maximumBytes = 32 << 20
    let ports: [String: ProgramTensor]

    init(ports: [String: ProgramTensor]) { self.ports = ports }

    init?(_ output: [String: NDArray]) {
        guard output.count <= 512 else { return nil }
        var entries = [String: ProgramTensor]()
        var remaining = Self.maximumElements
        for (name, tensor) in output {
            guard name.utf8.count <= 1024, tensor.shape.count <= 64,
                tensor.scalarType.probeWidth != nil,
                let count = try? product(tensor.shape), count <= remaining else { return nil }
            entries[name] = ProgramTensor(shape: tensor.shape, type: tensor.scalarType)
            remaining -= count
        }
        ports = entries
    }

    static func describe(_ output: any Sendable) -> Self? {
        guard let values = output as? [String: NDArray] else { return nil }
        return Self(values)
    }

    /// Integer equality is independent of the JSON transport precision.
    /// The floating-point gate is per port, never pooled over a sequence.
    static func matches(
        _ output: [String: NDArray], _ truth: [String: NDArray], tolerance: Double = 0.005
    ) throws -> Bool {
        guard output.keys == truth.keys, tolerance > 0, tolerance.isFinite else { return false }
        for (name, value) in output {
            let other = try truth.tensor(name)
            guard value.scalarType == other.scalarType, value.shape == other.shape else { return false }
            let valid = try ProgramBlocks.agree(value, other, tolerance: tolerance)
            if !valid { return false }
        }
        return true
    }
}

/// Pair contiguous suffixes without materializing either tensor as a
/// host array. The same offset calculation covers checks and state moves.
struct ProgramBlocks {
    private let a, b: DenseLayout
    private let width: Int

    private init(_ first: NDArray, _ second: NDArray) throws {
        guard first.shape == second.shape, first.scalarType == second.scalarType,
            first.interleaveLayout == nil, second.interleaveLayout == nil,
            let width = first.scalarType.probeWidth else { throw AdmissionFailure.unavailable }
        a = try DenseLayout(shape: first.shape, strides: first.strides)
        b = try DenseLayout(shape: second.shape, strides: second.strides)
        self.width = width
    }

    private func offset(_ layout: DenseLayout, _ index: Int) throws -> Int {
        var row = index / layout.block
        var physical = index % layout.block
        for axis in (0..<layout.rank).reversed() {
            physical += (row % layout.shape[axis]) * layout.strides[axis]
            row /= layout.shape[axis]
        }
        let result = physical.multipliedReportingOverflow(by: width)
        guard !result.overflow else { throw AdmissionFailure.unavailable }
        return result.partialValue
    }

    private func visit(_ body: (Int, Int, Int) -> Bool) throws -> Bool {
        let block = min(a.block, b.block)
        let size = try product([block, width])
        for index in stride(from: 0, to: a.count, by: block) {
            if index.isMultiple(of: 4096) { try Task.checkCancellation() }
            let src = try offset(a, index), dst = try offset(b, index)
            // Bound cancellation lag even when the entire KV is one block.
            for start in stride(from: 0, to: size, by: 1 << 20) {
                if start > 0 { try Task.checkCancellation() }
                guard body(src + start, dst + start, min(1 << 20, size - start)) else { return false }
            }
        }
        return true
    }

    static func copy(_ source: NDArray, into destination: inout NDArray) throws {
        let blocks = try Self(source, destination)
        _ = try source.rawView().withUnsafeBytes { input, _, _ in
            try destination.mutableRawView().withUnsafeMutableBytes { output, _, _ in
                try blocks.visit { src, dst, size in
                    (output + dst).copyMemory(from: input + src, byteCount: size)
                    return true
                }
            }
        }
    }

    static func agree(_ value: NDArray, _ truth: NDArray, tolerance: Double) throws -> Bool {
        let blocks = try Self(value, truth)
        let type = value.scalarType
        var square = 0.0, residual = 0.0
        let valid = try value.rawView().withUnsafeBytes { lhs, _, _ in
            try truth.rawView().withUnsafeBytes { rhs, _, _ in
                try blocks.visit { src, dst, size in
                    if !type.isProbeFloat {
                        return memcmp(lhs + src, rhs + dst, size) == 0
                    }
                    for i in stride(from: 0, to: size, by: blocks.width) {
                        let x: Double, y: Double
                        if type == .float32 {
                            x = Double(lhs.loadUnaligned(fromByteOffset: src + i, as: Float.self))
                            y = Double(rhs.loadUnaligned(fromByteOffset: dst + i, as: Float.self))
                        } else if type == .bfloat16 {
                            let a = lhs.loadUnaligned(fromByteOffset: src + i, as: UInt16.self)
                            let b = rhs.loadUnaligned(fromByteOffset: dst + i, as: UInt16.self)
                            x = Double(ProgramBFloat16(bits: a).value)
                            y = Double(ProgramBFloat16(bits: b).value)
                        } else {
                            x = Double(lhs.loadUnaligned(fromByteOffset: src + i, as: Float16.self))
                            y = Double(rhs.loadUnaligned(fromByteOffset: dst + i, as: Float16.self))
                        }
                        guard x.isFinite, y.isFinite else { return false }
                        square += y * y
                        residual += (x - y) * (x - y)
                    }
                    return true
                }
            }
        }
        return valid && sqrt(residual) / max(sqrt(square), 1e-12) < tolerance
    }
}
