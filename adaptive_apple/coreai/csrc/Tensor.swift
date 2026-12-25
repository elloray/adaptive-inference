import CoreAI
import Foundation
import Synchronization

private let scalars = Dictionary(uniqueKeysWithValues:
    NDArray.ScalarType.allCases.map { (String(describing: $0), $0) })

private func width(_ type: NDArray.ScalarType) throws -> Int {
    switch type {
    case .bool, .int8, .uint8: return 1
    case .float16, .bfloat16, .int16, .uint16: return 2
    case .float32, .int32, .uint32: return 4
    case .float64, .int64, .uint64: return 8
    default: throw Failure.invalid("unsupported Core AI scalar \(type)")
    }
}

private func byteCount(_ shape: [Int], _ type: NDArray.ScalarType) throws -> Int {
    var count = try width(type)
    for dimension in shape {
        let (size, overflow) = count.multipliedReportingOverflow(by: dimension)
        guard dimension > 0, !overflow else { throw Failure.invalid("invalid tensor size") }
        count = size
    }
    return count
}

final class Tensor: Sendable {
    let shape: [Int]
    let type: NDArray.ScalarType
    let size: Int
    // State is taken out for the duration of a call. No lock spans an await.
    let storage: Mutex<NDArray?>

    init(_ array: consuming NDArray) throws {
        shape = array.shape
        type = array.scalarType
        size = try byteCount(shape, type)
        storage = Mutex(array)
    }

    func read() throws -> NDArray {
        try storage.withLock {
            guard let array = $0 else { throw Failure.invalid("state is in use") }
            return array
        }
    }

    func check(_ name: String, _ descriptor: InferenceValue.Descriptor?) throws {
        guard case .ndArray(let d) = descriptor, type == d.scalarType,
              d.shape.count == shape.count,
              zip(d.shape, shape).allSatisfy({ $0 < 0 || $0 == $1 }) else {
            throw Failure.invalid("incompatible \(name) tensor: \(type) \(shape)")
        }
    }

    func copy(to dst: UnsafeMutableRawPointer, count: Int) throws {
        guard count == size else { throw Failure.invalid("incorrect tensor destination size") }
        let array = try read()
        guard array.interleaveLayout == nil else {
            throw Failure.invalid("cannot export an interleaved tensor")
        }
        // Strides are in scalars. Copy contiguous inner blocks, including
        // padded rows and transposes, without exposing borrowed Swift memory.
        let strides = array.strides
        let scalar = try width(type)
        var rank = shape.count
        var block = scalar
        while rank > 0 && (shape[rank - 1] == 1 || strides[rank - 1] == block / scalar) {
            rank -= 1
            block *= shape[rank]
        }
        array.rawView().withUnsafeBytes { src, _, _ in
            for i in 0..<(size / block) {
                var index = i
                var offset = 0
                for d in (0..<rank).reversed() {
                    offset += (index % shape[d]) * strides[d]
                    index /= shape[d]
                }
                (dst + i * block).copyMemory(from: src + offset * scalar, byteCount: block)
            }
        }
    }
}

@c(adaptive_coreai_tensor)
public func makeTensor(_ dtype: UnsafePointer<CChar>, _ dims: UnsafePointer<Int>?, _ rank: Int,
                       _ data: UnsafeRawPointer, _ count: Int,
                       _ result: UnsafeMutablePointer<UnsafeMutableRawPointer?>,
                       _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32 {
    checked(error) {
        let name = String(cString: dtype)
        guard let type = scalars[name],
              rank >= 0, rank == 0 || dims != nil else {
            throw Failure.invalid("invalid tensor type or rank: \(name), \(rank)")
        }
        let shape = Array(UnsafeBufferPointer(start: dims, count: rank))
        guard try byteCount(shape, type) == count else { throw Failure.invalid("incorrect tensor input size") }
        var array = NDArray(shape: shape, scalarType: type)
        array.mutableRawView().withUnsafeMutableBytes { dst, _, _ in
            dst.copyMemory(from: data, byteCount: count)
        }
        result.pointee = try retain(Tensor(array))
    }
}

@c(adaptive_coreai_rank)
public func tensorRank(_ handle: UnsafeMutableRawPointer) -> Int {
    (borrow(handle) as Tensor).shape.count
}

@c(adaptive_coreai_info)
public func tensorInfo(_ handle: UnsafeMutableRawPointer, _ dims: UnsafeMutablePointer<Int>?,
                       _ bytes: UnsafeMutablePointer<Int>) -> UnsafeMutablePointer<CChar>? {
    let value: Tensor = borrow(handle)
    for (i, n) in value.shape.enumerated() { dims?[i] = n }
    bytes.pointee = value.size
    return strdup(String(describing: value.type))
}

@c(adaptive_coreai_copy)
public func copyTensor(_ handle: UnsafeMutableRawPointer, _ dst: UnsafeMutableRawPointer,
                       _ count: Int, _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32 {
    checked(error) { try (borrow(handle) as Tensor).copy(to: dst, count: count) }
}
