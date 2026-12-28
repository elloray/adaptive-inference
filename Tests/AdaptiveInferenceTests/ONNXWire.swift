import Foundation

// Small, self-contained protobuf fixtures. No generated models or exporters.
enum ONNXWire {
    static func varint(_ n: Int) -> Data {
        var value = UInt64(bitPattern: Int64(n)), result = Data()
        while value >= 128 {
            result.append(UInt8(value & 127) | 128)
            value >>= 7
        }
        result.append(UInt8(value))
        return result
    }

    static func int(_ field: Int, _ n: Int) -> Data { varint(field << 3) + varint(n) }
    static func bytes(_ field: Int, _ raw: Data) -> Data {
        varint((field << 3) | 2) + varint(raw.count) + raw
    }
    static func text(_ field: Int, _ name: String) -> Data { bytes(field, Data(name.utf8)) }
    static func floats(_ values: [Float]) -> Data {
        var data = Data()
        for value in values {
            withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) }
        }
        return data
    }

    static func weight(
        _ name: String, _ dims: [Int], _ values: [Float], raw: Bool = true, extra: Data = Data()
    ) -> Data {
        let packed = dims.reduce(into: Data()) { $0.append(varint($1)) }
        var tensor = bytes(1, packed) + int(2, 1) + text(8, name)
        tensor.append(bytes(raw ? 9 : 4, floats(values)))
        return bytes(5, tensor + extra)
    }

    static func port(
        _ name: String, _ rows: Int?, _ width: Int, dtype: Int = 1, batch: Int? = nil
    ) -> Data {
        let sequence = rows.map { int(1, $0) } ?? text(2, "rows")
        var shape = batch.map { bytes(1, int(1, $0)) } ?? Data()
        shape.append(bytes(1, sequence))
        shape.append(bytes(1, int(1, width)))
        let type = bytes(1, int(1, dtype) + bytes(2, shape))
        return text(1, name) + bytes(2, type)
    }

    static func attr(_ name: String, _ value: Int) -> Data {
        bytes(5, text(1, name) + int(20, 2) + int(3, value))
    }
    static func scale(_ name: String, _ value: Float) -> Data {
        let payload = Data([0x15]) + floats([value])
        return bytes(5, text(1, name) + int(20, 1) + payload)
    }
    static func node(_ op: String, _ args: [String], _ y: String, _ extra: Data = Data()) -> Data {
        var node = text(4, op) + text(2, y)
        for arg in args { node.append(text(1, arg)) }
        return bytes(1, node + extra)
    }

    static func model(
        _ body: [Data], rows: Int? = nil, width: Int = 2, dtype: Int = 1, opset: Int = 17, batch: Int? = nil
    ) -> Data {
        var graph = text(2, "fixture")
        for part in body { graph.append(part) }
        graph.append(bytes(11, port("X", rows, 2, dtype: dtype, batch: batch)))
        graph.append(bytes(12, port("Y", rows, width, batch: batch)))
        let ir = opset >= 24 ? 12 : (opset >= 23 ? 11 : 8)
        return int(1, ir) + bytes(7, graph) + bytes(8, int(2, opset))
    }
}

extension ONNXWire {
    static func integers(_ name: String, _ values: [Int]) -> Data {
        let vector = values.reduce(into: Data()) { $0.append(varint($1)) }
        return bytes(5, text(1, name) + int(20, 7) + bytes(8, vector))
    }

    static func index(_ name: String, _ values: [Int]) -> Data {
        let vector = values.reduce(into: Data()) { $0.append(varint($1)) }
        return bytes(5, text(8, name) + int(1, values.count) + int(2, 7) + bytes(7, vector))
    }
}
