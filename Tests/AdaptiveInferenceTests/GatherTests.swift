import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private extension ONNXWire {
    static func embedding(
        type: Int = 7, axis: Int = 0, batched: Bool = true, extra: Data = Data()
    ) -> Data {
        func input(_ name: String, kind: Int) -> Data {
            var dims = batched ? bytes(1, int(1, 1)) : Data()
            dims.append(bytes(1, text(2, "S")))
            let spec = bytes(1, int(1, kind) + bytes(2, dims))
            return bytes(11, text(1, name) + bytes(2, spec))
        }
        var graph = text(2, "indices")
        graph.append(input("ids", kind: type))
        graph.append(weight("table", [3, 2], [1, 2, 3, 4, 5, 6]))
        graph.append(node("Gather", ["table", "ids"], "x", attr("axis", axis)))
        if batched {
            graph.append(input("cursor", kind: 7))
            graph.append(weight("C", [4, 1], [1, 0, -1, 0]))
            graph.append(weight("S", [4, 1], [0, 1, 0, -1]))
            graph.append(node("RotaryEmbedding", ["x", "C", "S", "cursor"], "y", attr("num_heads", 1)))
        } else {
            graph.append(node("Identity", ["x"], "y"))
        }
        graph.append(bytes(12, port("y", nil, 2, batch: batched ? 1 : nil)))
        graph.append(extra)
        return int(1, 11) + bytes(7, graph) + bytes(8, int(2, 23))
    }
}

@Test func tokenIndicesAreDistinctFromTheSessionCursor() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = dir.appending(path: "tokens.onnx")
    try ONNXWire.embedding().write(to: file)
    let model = try await Adaptive.load(model: file, options: .init(learning: .disabled))
    guard case .editable(let engine) = model else {
        Issue.record("expected an editable ONNX graph")
        return
    }
    #expect(engine.model.summary.inputs == [.init("ids", indices: .int64)])
    #expect(engine.model.summary.managedPositions == ["cursor"])
    #expect(engine.model.summary.indexBounds == ["ids": 3])
    #expect(engine.model.summary.operations["gather"] == 1)
    let ids = try TensorValues(shape: [1, 2], dtype: .int64, values: [0, -1]).materialize()
    let next = try NDArray([Int64(-2)], [1, 1])
    let actual = try await model.call(.sequence(prompt: ids, continuation: next))
    #expect(try actual.output.tensor("y").values(Float.self, shape: [1, 3, 2]) == [1, 2, -6, 5, -3, -4])
    let stream = try model.session()
    _ = try await stream.prefill(ids)
    for index in [Int64.min, -4, 3, Int64.max] {
        let bad = try NDArray([index], [1, 1])
        await #expect(throws: AdaptiveError.self) { try await stream.decode(bad) }
    }
    let narrow = try NDArray([Int32(1)], [1, 1])
    await #expect(throws: AdaptiveError.self) { try await stream.decode(narrow) }
    #expect(await stream.position == 2)
    let output = try await stream.decode(next)
    #expect(try output.values(Float.self) == [-3, -4])

    if (try? MetalExecutor()) != nil {
        let gpu = try Adaptive.load(model: engine.model.program, mode: .fixed("sequence/resident-metal"))
        let result = try await gpu.run(.sequence(prompt: ids, continuation: next))
        #expect(try engine.model.equivalent(result.output, actual.output))
        #expect(result.receipt.residency?.uploadedBytes == 3 * MemoryLayout<Float>.stride)
    }
}

@Test func lookupInputsAreTypedBoundedAndCannotEscape() async throws {
    let single = try ONNX.decode(ONNXWire.embedding(type: 6, axis: -2, batched: false), budget: 24)
    let engine = try Adaptive.load(model: single)
    let ids = try NDArray([Int32(-3), 1, -1], [3])
    let result = try await engine.run(FunctionInput("forward", ["ids": ids]))
    #expect(try result.output.tensor("y").values(Float.self, shape: [3, 2]) == [1, 2, 3, 4, 5, 6])
    let edges = ONNXWire.node("Identity", ["ids"], "leak")
    for bad in [
        ONNXWire.embedding(type: 1), ONNXWire.embedding(axis: 1), ONNXWire.embedding(extra: edges),
        ONNXWire.embedding(extra: ONNXWire.node("Gather", ["table", "cursor"], "other")),
    ] {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(bad, budget: 80) }
    }
    let fraction = try Matrix(rows: 1, columns: 1, [1.5])
    await #expect(throws: AdaptiveError.self) { try await engine.model.graph.execute(fraction, route: "host") }
}

@Test func indexAndFloatPortsKeepDeclaredOrderAndCheckEveryTable() async throws {
    let program = try TensorProgram(
        inputs: [.init("bias", width: 2), .init("code", indices: .int32)],
        steps: [
            .init("a", .gather("A"), inputs: ["code"]),
            .init("b", .gather("B"), inputs: ["code"]),
            .init("sum", .add, inputs: ["a", "b"]),
            .init("y", .add, inputs: ["sum", "bias"]),
        ], weights: [
            "A": try Matrix(rows: 3, columns: 2, [1, 2, 3, 4, 5, 6]),
            "B": try Matrix(rows: 2, columns: 2, [1, 2, 3, 4]),
        ], output: "y")
    #expect(program.indexBounds == ["code": 2])
    let model = try Adaptive.load(model: program)
    let bias = try NDArray([Float(1), 2], [1, 2])
    let id = try NDArray([Int32(-1)], [1])
    let result = try await model.run(FunctionInput("forward", ["code": id, "bias": bias]))
    #expect(try result.output.tensor("y").values(Float.self) == [9, 12])
    let out = try NDArray([Int32(2)], [1])
    await #expect(throws: AdaptiveError.self) {
        try await model.run(FunctionInput("forward", ["bias": bias, "code": out]))
    }
}
