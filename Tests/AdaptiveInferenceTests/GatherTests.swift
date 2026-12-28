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

private extension ONNXWire {
    static func translatedIndices(
        type: Int = 6, cast: Int = 7, offset: Int = 5, useShift: Bool = true,
        shared: Bool = false, scale: Int? = nil, reversed: Bool = false, extra: Data = Data()
    ) -> Data {
        var graph = text(2, "indirect")
        let shape = bytes(1, text(2, "length"))
        let tensor = bytes(1, int(1, type) + bytes(2, shape))
        graph.append(bytes(11, text(1, "z") + bytes(2, tensor)))
        graph.append(node("Identity", ["z"], "first"))
        graph.append(node("Cast", ["first"], "wide", attr("to", cast)))
        graph.append(weight("T", [3, 2], [1, 2, 3, 4, 5, 6]))
        func constant(_ name: String, _ value: Int) -> Data {
            if cast == 6 { return bytes(5, text(8, name) + int(2, 6) + int(5, value)) }
            return index(name, [value])
        }
        var operand = "wide"
        if let scale {
            graph.append(constant("stride", scale))
            graph.append(node("Mul", ["stride", operand], "scaled"))
            operand = "scaled"
        }
        if useShift {
            graph.append(constant("delta", offset))
            let inputs = reversed ? ["delta", operand] : [operand, "delta"]
            graph.append(node("Sub", inputs, "shift"))
            operand = "shift"
        }
        graph.append(node("Gather", ["T", operand], shared ? "left" : "y"))
        if shared {
            graph.append(node("Gather", ["T", "wide"], "right"))
            graph.append(node("Add", ["left", "right"], "y"))
        }
        graph.append(bytes(12, port("y", nil, 2)))
        graph.append(extra)
        return int(1, 11) + bytes(7, graph) + bytes(8, int(2, 23))
    }
}

@Test func lookupTranslationIsProvedAndAppliedBeforeFloatPacking() async throws {
    let a = try ONNX.decode(ONNXWire.translatedIndices(), budget: 128)
    let b = try ONNX.decode(ONNXWire.translatedIndices(offset: 4), budget: 128)
    #expect(a.digest != b.digest)
    #expect(a.indexBounds == ["z": 3])
    let accepted = try IntegerDomain(2, 7)
    #expect(a.indexRanges["z"] == accepted)
    let engine = try Adaptive.load(model: a)
    let ids = try NDArray([Int32(2), 4, 5, 7], [4])
    let actual = try await engine.run(FunctionInput("forward", ["z": ids]))
    #expect(try actual.output.tensor("y").values(Float.self) == [1, 2, 5, 6, 1, 2, 5, 6])
    for n in [Int32.min, 1, 8, Int32.max] {
        let outside = try NDArray([n], [1])
        #expect(throws: AdaptiveError.self) { try a.matrix(["z": outside], limit: 1) }
    }
    let large = 1 << 54
    let extended = try ONNX.decode(ONNXWire.translatedIndices(type: 7, offset: large), budget: 128)
    let exact = try NDArray([Int64(large + 1)], [1])
    #expect(try extended.matrix(["z": exact], limit: 1).elements == [1])
    #expect(try extended.probe(rows: 1, pass: 0).elements == [-3])
    #expect(try extended.probe(rows: 1, pass: 1).elements == [2])
}

@Test func lookupInferenceRejectsOverflowAndEscapingAliases() throws {
    let extra = ONNXWire.node("Identity", ["wide"], "unused")
    for data in [
        ONNXWire.translatedIndices(type: 7, cast: 1, useShift: false),
        ONNXWire.translatedIndices(scale: 0),
        ONNXWire.translatedIndices(offset: Int.min),
        ONNXWire.translatedIndices(extra: extra),
        ONNXWire.translatedIndices(offset: 6, shared: true),
    ] {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(data, budget: 128) }
    }
    let expression = IndexTransform(scale: 1, offset: .min)
    let shifted = try expression.preimage(of: IntegerDomain(-3, 2))
    #expect(shifted.lower == Int64.max - 2 && shifted.upper == Int64.max)
    #expect(throws: AdaptiveError.self) { try expression.preimage(of: IntegerDomain(0, 3)) }
}

@Test func typedIdentityChainsIntersectEveryReaderWithoutFloatingRegions() throws {
    let p = try TensorProgram(
        inputs: [.init("id", indices: .int64)], steps: [
            .init("alias", .identity, inputs: ["id"]),
            .init("alias2", .identity, inputs: ["alias"]),
            .init("first", .gather("A"), inputs: ["alias"]),
            .init("second", .gather("B"), inputs: ["alias2"]),
            .init("sum", .add, inputs: ["first", "second"]),
        ], weights: [
            "A": try Matrix(rows: 2, columns: 1, [1, 2]),
            "B": try Matrix(rows: 4, columns: 1, [3, 4, 5, 6]),
        ], output: "sum")
    let common = try IntegerDomain(-2, 1)
    #expect(p.indexRanges["id"] == common)
    #expect(!p.steps.contains(where: { $0.kernel == .identity }))
}

@Test func oneSharedIDKeepsDistinctOffsetsAndConstrainsTheOriginalDomain() async throws {
    let program = try ONNX.decode(ONNXWire.translatedIndices(offset: 2, shared: true), budget: 128)
    let common = try IntegerDomain(-1, 2)
    #expect(program.indexRanges == ["z": common])
    #expect(program.inputs == [.init("z", indices: .int32)])
    #expect(program.inputWidth == 2)
    let raw = try NDArray([Int32(-1), 0, 1, 2], [4])
    #expect(try program.matrix(["z": raw], limit: 4).elements == [-3, -1, -2, 0, -1, 1, 0, 2])
    #expect(try program.probe(rows: 1, pass: 0).elements == [-3, -1])
    #expect(try program.probe(rows: 1, pass: 1).elements == [0, 2])
    for id in [Int32(-2), 3] {
        let outside = try NDArray([id], [1])
        #expect(throws: AdaptiveError.self) { try program.matrix(["z": outside], limit: 1) }
    }
    let engine = try Adaptive.load(model: program)
    let result = try await engine.run(FunctionInput("forward", ["z": raw]))
    #expect(try result.output.tensor("y").values(Float.self) == [6, 8, 4, 6, 8, 10, 6, 8])
    let same = try ONNX.decode(ONNXWire.translatedIndices(offset: 0, shared: true), budget: 128)
    #expect(same.inputWidth == 1 && same.digest != program.digest)
    let singleton = try ONNX.decode(ONNXWire.translatedIndices(offset: 5, shared: true), budget: 128)
    let one = try IntegerDomain(2, 2)
    #expect(singleton.indexRanges["z"] == one)
}

@Test func stridedAndReversedLookupsPreserveAllIntermediateIntegerWidths() throws {
    // Int64 ID -> exact Int32 -> 2*id + 1 in an Int32 scalar path.
    let strided = try ONNX.decode(
        ONNXWire.translatedIndices(type: 7, cast: 6, offset: -1, scale: 2), budget: 128)
    let ids = try NDArray([Int64(-2), -1, 0], [3])
    let valid = try IntegerDomain(-2, 0)
    #expect(strided.indexRanges["z"] == valid)
    #expect(try strided.matrix(["z": ids], limit: 3).elements == [-3, -1, 1])
    let wrap = try NDArray([Int64(1) << 32], [1])
    #expect(throws: AdaptiveError.self) { try strided.matrix(["z": wrap], limit: 1) }

    let reverse = try ONNX.decode(ONNXWire.translatedIndices(offset: 1, scale: 2, reversed: true), budget: 128)
    let reversed = try IntegerDomain(0, 2)
    #expect(reverse.indexRanges["z"] == reversed)
    let forward = try NDArray([Int32(0), 1, 2], [3])
    #expect(try reverse.matrix(["z": forward], limit: 3).elements == [1, -1, -3])
    let empty = IndexTransform(scale: -5, offset: 2)
    #expect(throws: AdaptiveError.self) { try empty.preimage(of: IntegerDomain(-2, 1)) }

    // The final expression is the identity but an earlier addition
    // would have overflowed for every strictly positive input.
    let boundary = Int128(Int32.max)
    let guarded = try IndexTranslation(type: .int64)
        .applying(adding: boundary, type: .int32)
        .applying(adding: -boundary, type: .int64)
        .lookingUp(rows: 3)
    let constrained = try IntegerDomain(-3, 0)
    #expect(guarded.domain == constrained)
}
