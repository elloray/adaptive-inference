import Foundation

/// Wire types used by the supported subset of ONNX. Each message is a bounded
/// slice of its parent. The caller follows a fixed schema, never an arbitrary
/// depth of nested messages. Unexpected and duplicate scalar fields fail closed.
struct ONNXProto {
    private let data: Data
    private var offset: Int
    private var seen = Set<Int>()
    private var count = 0
    private var wire = 0

    init(_ data: Data) {
        self.data = data
        offset = data.startIndex
    }

    private mutating func varint() throws -> UInt64 {
        var value: UInt64 = 0
        for shift in stride(from: 0, through: 63, by: 7) {
            guard offset < data.endIndex else { throw AdaptiveError("truncated ONNX integer") }
            let byte = data[offset]
            offset += 1
            guard shift < 63 || byte <= 1 else { throw AdaptiveError("ONNX integer overflow") }
            value |= UInt64(byte & 127) << shift
            if byte < 128 { return value }
        }
        throw AdaptiveError("invalid ONNX integer")
    }

    mutating func next(repeated: [Int] = []) throws -> Int? {
        guard offset < data.endIndex else { return nil }
        count += 1
        let tag = try varint()
        let number = Int(tag >> 3)
        guard count <= 65536, (1...0x1fff_ffff).contains(number) else {
            throw AdaptiveError("invalid or excessive ONNX fields")
        }
        wire = Int(tag & 7)
        try require(seen.insert(number).inserted || repeated.contains(number), "duplicate ONNX field")
        return number
    }

    mutating func integer() throws -> Int {
        try require(wire == 0, "expected ONNX integer")
        return Int(truncatingIfNeeded: try varint())
    }

    private mutating func take(_ size: UInt64) throws -> Data {
        guard size <= UInt64(data.endIndex - offset) else { throw AdaptiveError("truncated ONNX field") }
        let start = offset
        offset += Int(size)
        return data[start..<offset]
    }

    mutating func bytes() throws -> Data {
        try require(wire == 2, "expected length-delimited ONNX field")
        let size = try varint()
        return try take(size)
    }

    mutating func string(maxBytes: Int = 128) throws -> String {
        let raw = try bytes()
        // Avoid aliasing byte-distinct ONNX identifiers through Swift's
        // canonical Unicode equivalence.
        guard raw.count <= maxBytes, let name = String(data: raw, encoding: .utf8),
            !name.utf8.contains(0), name.precomposedStringWithCanonicalMapping.utf8.elementsEqual(raw)
        else { throw AdaptiveError("invalid ONNX identifier") }
        return name
    }

    /// Small structural constants and explicitly bounded TensorProto int32_data.
    mutating func integers(into output: inout [Int], maximum: Int = 64) throws {
        if wire == 0 {
            try require(output.count < maximum, "excessive ONNX integer data")
            output.append(try integer())
        } else {
            var packed = try ONNXProto(bytes())
            while packed.offset < packed.data.endIndex {
                try require(output.count < maximum, "excessive ONNX integer data")
                output.append(Int(truncatingIfNeeded: try packed.varint()))
            }
        }
    }

    mutating func dimensions(into shape: inout [Int]) throws {
        if wire == 0 {
            shape.append(try integer())
        } else {
            var packed = try ONNXProto(bytes())
            while packed.offset < packed.data.endIndex {
                try require(shape.count < 4, "unsupported ONNX tensor rank")
                shape.append(Int(truncatingIfNeeded: try packed.varint()))
            }
        }
        try require(shape.count <= 4 && shape.allSatisfy { (1...65536).contains($0) }, "invalid ONNX weight shape")
    }

    mutating func floats(into values: inout [Float], limit: Int, raw: Bool = false) throws {
        // float_data permits both unpacked fixed32 and packed sequences.
        // raw_data always uses little-endian contiguous bytes.
        let block: Data
        if wire == 5 && !raw { block = try take(4) }
        else { block = try bytes() }
        try require(
            !block.isEmpty && block.count.isMultiple(of: 4) && block.count / 4 <= limit - values.count,
            "invalid ONNX float data or exceeded budget")
        if values.isEmpty { values.reserveCapacity(block.count / 4) }
        block.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            for position in stride(from: 0, to: bytes.count, by: 4) {
                let bits = bytes.loadUnaligned(fromByteOffset: position, as: UInt32.self)
                values.append(Float(bitPattern: UInt32(littleEndian: bits)))
            }
        }
    }

    mutating func scalar() throws -> Float {
        try require(wire == 5, "expected ONNX float attribute")
        var values = [Float]()
        try floats(into: &values, limit: 1)
        try require(values[0].isFinite, "non-finite ONNX scalar attribute")
        return values[0]
    }
}
