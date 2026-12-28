import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private extension ONNXWire {
    static func compact(_ name: String, _ dims: [Int], _ dtype: Int, _ data: Data, field: Int = 9) -> Data {
        let shape = dims.reduce(into: Data()) { $0.append(varint($1)) }
        let tensor = bytes(1, shape) + int(2, dtype) + text(8, name) + bytes(field, data)
        return bytes(5, tensor)
    }
}

@Test func compactWeightsRequireExplicitFloat32Conversion() async throws {
    let source = try Matrix(rows: 2, columns: 2, [1, 0, 0, 1])
    let cast = ONNXWire.node("Cast", ["packed"], "W", ONNXWire.attr("to", 1))
    let dot = ONNXWire.node("MatMul", ["X", "W"], "Y")
    let expected = try Matrix(rows: 2, columns: 2, [1, -2, 0.5, 0])
    let half = ONNXWire.compact("packed", [2, 2], 10, Data([0, 60, 0, 192, 0, 56, 0, 0]))
    let bf = ONNXWire.compact("packed", [2, 2], 16, Data([128, 63, 0, 192, 0, 63, 0, 0]))
    let bits = [0x3c00, 0xc000, 0x3800, 0].reduce(into: Data()) { $0.append(ONNXWire.varint($1)) }
    let typed = ONNXWire.compact("packed", [2, 2], 10, bits, field: 5)
    for tensor in [half, bf, typed] {
        let file = ONNXWire.model([dot, tensor, cast])
        let p = try ONNX.decode(file, budget: 16)
        let result = try await TensorGraph(program: p).execute(source, route: "host").tensor
        #expect(result == expected)
        #expect(p.weights.count == 1)
        #expect(throws: AdaptiveError.self) { try ONNX.decode(file, budget: 15) }
        let direct = ONNXWire.model([ONNXWire.node("MatMul", ["X", "packed"], "Y"), tensor])
        #expect(throws: AdaptiveError.self) { try ONNX.decode(direct, budget: 16) }
    }
}

@Test func perAxisWeightsAreDequantizedBeforeProjectionTranspose() async throws {
    let x = try Matrix(rows: 2, columns: 2, [1, 0, 0, 1])
    let weight = ONNXWire.compact("q", [2, 3], 3, Data([254, 0, 2, 4, 6, 8]))
    let scale = ONNXWire.weight("s", [3], [0.5, 2, 3])
    let zero = ONNXWire.compact("z", [3], 3, Data([255, 0, 1]))
    let op = ONNXWire.node("DequantizeLinear", ["q", "s", "z"], "W", ONNXWire.attr("axis", -1))
    let linear = ONNXWire.node("MatMul", ["X", "W"], "Y")
    let p = try ONNX.decode(ONNXWire.model([linear, op, scale, zero, weight], width: 3), budget: 48)
    let y = try await TensorGraph(program: p).execute(x, route: "host").tensor
    #expect(y.elements == [-0.5, 0, 3, 2.5, 12, 21])
    let scalar = ONNXWire.weight("s", [], [0.25])
    let q = ONNXWire.compact("q", [2, 3], 2, Data([0, 4, 8, 12, 16, 252]))
    let perTensor = ONNXWire.node("DequantizeLinear", ["q", "s"], "W")
    let u = try ONNX.decode(ONNXWire.model([q, perTensor, scalar, linear], width: 3), budget: 28)
    let z = try await TensorGraph(program: u).execute(x, route: "host").tensor
    #expect(z.elements == [0, 1, 2, 3, 4, 63])
    for body in [
        [weight, zero, ONNXWire.weight("s", [3], [0, 2, 3]), op],
        [weight, zero, scalar, op], [q, zero, scale, op],
        [weight, zero, scale, ONNXWire.node("DequantizeLinear", ["q", "s", "z"], "W", ONNXWire.attr("axis", 0))],
        [weight, zero, scale, ONNXWire.node("DequantizeLinear", ["q", "s", "z"], "W", ONNXWire.attr("block_size", 2))],
        [q, ONNXWire.node("Cast", ["q"], "W", ONNXWire.attr("to", 1))],
    ] {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(ONNXWire.model(body + [linear], width: 3), budget: 64) }
    }
}
