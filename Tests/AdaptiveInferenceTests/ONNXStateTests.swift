import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

@Test func onnxTemporalConvolutionWithExplicitLayoutAndDilation() async throws {
    let swap = ONNXWire.integers("perm", [0, 2, 1])
    let padding = ONNXWire.integers("pads", [2, 0]) + ONNXWire.integers("dilations", [2]) + ONNXWire.attr("group", 2)
    let filter = ONNXWire.weight("filter", [2, 1, 2], [2, 1, -1, 1])
    let data = ONNXWire.model([
        ONNXWire.node("Transpose", ["X"], "nc", swap), filter,
        ONNXWire.node("Conv", ["nc", "filter"], "conv", padding),
        ONNXWire.node("Transpose", ["conv"], "Y", swap),
    ], batch: 1)
    let program = try ONNX.decode(data, budget: 16)
    #expect(!program.channelsFirst && !program.outputChannelsFirst)
    #expect(program.stateSchema?.slots.first?.historyRows == 2)
    let analysis = try program.analyze(rows: 5)
    #expect(analysis.multiplyAccumulates["conv"] == 20)
    let x = try NDArray([Float(1), 1, 2, 3, 4, 9], [1, 3, 2])
    let token = try NDArray([Float(8), 27], [1, 1, 2])
    for route in ["host", "sequence/metal"] {
        let engine = try Adaptive.load(model: program, mode: .fixed(route))
        let session = try engine.session(capacity: 4)
        let y = try await session.prefill(x)
        let z = try await session.decode(token)
        #expect(try y.values(Float.self) == [1, 1, 2, 3, 6, 8])
        #expect(try z.values(Float.self) == [12, 24])
    }
    let same = ONNXWire.integers("pads", [1, 1]) + ONNXWire.integers("dilations", [2]) + ONNXWire.attr("group", 2)
    let future = ONNXWire.model([
        ONNXWire.node("Transpose", ["X"], "nc", swap), filter,
        ONNXWire.node("Conv", ["nc", "filter"], "conv", same), ONNXWire.node("Transpose", ["conv"], "Y", swap),
    ], batch: 1)
    #expect(try ONNX.decode(future, budget: 16).stateSchema == nil)
}

private extension ONNXWire {
    static func cachePort(_ name: String, _ symbol: String, width: Int = 2) -> Data {
        var dims = bytes(1, int(1, 1)) + bytes(1, int(1, 1))
        dims.append(bytes(1, text(2, symbol)))
        dims.append(bytes(1, int(1, width)))
        return text(1, name) + bytes(2, bytes(1, int(1, 1) + bytes(2, dims)))
    }

    static func statefulAttention(
        width: Int = 2, extra: Data = Data(), causal: Int = 1, opset: Int = 24, left: Int? = nil
    ) -> Data {
        var attrs = attr("q_num_heads", 1) + attr("kv_num_heads", 1) + attr("is_causal", causal)
        if let left { attrs.append(attr("left_window_size", left)) }
        attrs.append(text(2, "c") + text(2, "d"))
        let op = node("Attention", ["X", "k", "v", "", "a", "b"], "Y", attrs)
        return model([
            op, bytes(11, port("v", nil, 2, batch: 1)), bytes(11, port("k", nil, 2, batch: 1)),
            bytes(11, cachePort("b", "past")), bytes(11, cachePort("a", "past")),
            bytes(12, cachePort("d", "total")), bytes(12, cachePort("c", "total", width: width)), extra,
        ], opset: opset, batch: 1)
    }
}

@Test func automaticCachePortsAndNamedInputBinding() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = dir.appending(path: "feedback.onnx")
    try ONNXWire.statefulAttention().write(to: file)
    let options = LoadOptions(plans: PlanDirectory(dir.appending(path: "plans")), learning: .disabled)
    let model = try await Adaptive.load(model: file, options: options)
    let slot = try #require(model.graphState?.slots.first)
    #expect(slot.ports?.pastKey == "a" && slot.ports?.pastValue == "b")
    #expect(slot.ports?.presentKey == "c" && slot.ports?.presentValue == "d")
    let session = try model.session(capacity: 3)
    let zero = try NDArray([Float](repeating: 0, count: 4), [1, 2, 2])
    let one = try NDArray([Float(0), 0], [1, 1, 2])
    let prompt = try ["X": zero, "k": zero, "v": NDArray([Float(1), 2, 3, 4], [1, 2, 2])]
    let step = try ["k": one, "v": NDArray([Float(5), 6], [1, 1, 2]), "X": one]
    let y = try await session.prefill(prompt, expectedSteps: 1)
    #expect(try y.values(Float.self) == [1, 2, 2, 3])
    await #expect(throws: AdaptiveError.self) { try await session.decode(["X": one, "k": zero, "v": one]) }
    await #expect(throws: AdaptiveError.self) { try await session.decode(["X": one, "k": one]) }
    #expect(await session.position == 2)
    let z = try await session.decode(step)
    #expect(try z.values(Float.self) == [3, 4])
    let request = try await model.call(.sequence(prompt: prompt, continuation: step))
    #expect(try request.output.tensor("Y").values(Float.self) == [1, 2, 2, 3, 3, 4])
    let fresh = try await model.call(FunctionInput("forward", step))
    #expect(try fresh.output.tensor("Y").values(Float.self) == [5, 6])
    let invalid = [
        ONNXWire.statefulAttention(width: 3), ONNXWire.statefulAttention(causal: 0),
        ONNXWire.statefulAttention(extra: ONNXWire.node("Identity", ["c"], "observed")),
        ONNXWire.statefulAttention(extra: ONNXWire.node("Identity", ["a"], "stolen")),
        ONNXWire.statefulAttention(extra: ONNXWire.bytes(11, ONNXWire.cachePort("unused", "past"))),
        ONNXWire.statefulAttention(opset: 24, left: 3), ONNXWire.statefulAttention(opset: 25, left: -2),
    ]
    for file in invalid {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(file, budget: 0) }
    }
    let local = try ONNX.decode(ONNXWire.statefulAttention(opset: 25, left: 3), budget: 0)
    #expect(local.stateSchema?.slots.first?.window == 4)
}

@Test func onnxForwardRecurrencesUsePersistentHiddenAndCellVectors() async throws {
    let source = try NDArray([Float(1), -0.5, 0, 0.1, 0.5, 1], [1, 3, 2])
    let token = try NDArray([Float(-0.2), 0.8], [1, 1, 2])
    for (op, gates, flag) in [("RNN", 1, 0), ("GRU", 3, 0), ("GRU", 3, 1), ("LSTM", 4, 0)] {
        let w = try fixture(gates * 2, 2, seed: 53)
        let r = try fixture(gates * 2, 2, seed: 87)
        let b = try fixture(1, gates * 4, seed: 71)
        var attrs = ONNXWire.attr("layout", 1) + ONNXWire.attr("hidden_size", 2)
        if op == "GRU" { attrs.append(ONNXWire.attr("linear_before_reset", flag)) }
        let parts = [
            ONNXWire.node(op, ["X", "W", "R", "B"], "series", attrs),
            ONNXWire.weight("W", [1, gates * 2, 2], w.elements), ONNXWire.weight("R", [1, gates * 2, 2], r.elements),
            ONNXWire.weight("B", [1, gates * 4], b.elements), ONNXWire.node("Squeeze", ["series", "axis"], "Y"),
        ]
        let valid = ONNXWire.model(parts + [ONNXWire.index("axis", [2])], batch: 1)
        let program = try ONNX.decode(valid, budget: 512)
        let schema = try #require(program.stateSchema)
        #expect(schema.slots.count == 1 && schema.slots[0].kind == .recurrent)
        #expect(try schema.bytes(capacity: 10000, storage: .pagedCPU) == (op == "LSTM" ? 16 : 8))
        let matrix = try Matrix(rows: 4, columns: 2, source.values(Float.self) + token.values(Float.self))
        let full = try await TensorGraph(program: program).execute(matrix, route: "host").tensor
        let editable = try EditableModel(program: program)
        for route in ["host", "sequence/resident-metal"] {
            guard editable.identity.routes.contains(where: { $0.id == route }) else { continue }
            let engine = try Adaptive.load(model: editable, mode: .fixed(route))
            let session = try engine.session(capacity: 4)
            let y = try await session.prefill(source)
            let z = try await session.decode(token)
            let result = try Matrix(rows: 4, columns: 2, y.values(Float.self) + z.values(Float.self))
            #expect(try result.worstRowError(to: full) < 0.005)
        }
        let invalid = ONNXWire.model(parts + [ONNXWire.index("axis", [0])], batch: 1)
        #expect(throws: AdaptiveError.self) { try ONNX.decode(invalid, budget: 512) }
    }
}

@Test func gruResetOrderMatchesClosedForm() throws {
    let x = try Matrix(rows: 1, columns: 1, [1])
    let weights = try [
        "w": Matrix(rows: 3, columns: 1, [0, 0, 0]),
        "r": Matrix(rows: 3, columns: 1, [0, 0, 1]),
        "b": Matrix(rows: 1, columns: 6, [0, 0, 0, 0, 0, 1]),
    ]
    for flag in [false, true] {
        let layer = try RecurrentLayer(
            .gru, hiddenSize: 1, inputWeight: "w", recurrentWeight: "r", bias: "b", linearBeforeReset: flag)
        var state: [Float] = [2]
        let y = try layer.evaluate(x, weights: weights, state: &state)
        let expected = 1 + 0.5 * tanhf(flag ? 1.5 : 2)
        #expect(abs(y.elements[0] - expected) < 1e-6 && state == y.elements)
    }
}

@Test func pairedRecurrentFeedbackIsHiddenFromTheDataInterface() async throws {
    func file(
        _ op: String, hidden: Int = 2, initial: String = "past", fixed: Int? = nil,
        extra: Data = Data(), complete: Bool = true
    ) throws -> Data {
        let gates = op == "LSTM" ? 4 : op == "GRU" ? 3 : 1
        var args = ["X", "W", "R", "", "", initial]
        var attrs = ONNXWire.attr("layout", 1) + ONNXWire.attr("hidden_size", 2) + ONNXWire.text(2, "future")
        var parts = [
            ONNXWire.bytes(11, ONNXWire.port(initial, 1, hidden, batch: 1)),
            ONNXWire.bytes(12, ONNXWire.port("future", 1, 2, batch: 1)),
            ONNXWire.weight("W", [1, gates * 2, 2], try fixture(gates * 2, 2, seed: 1).elements),
            ONNXWire.weight("R", [1, gates * 2, 2], try fixture(gates * 2, 2, seed: 9).elements),
            ONNXWire.node("Squeeze", ["series", "axis"], "Y"), ONNXWire.index("axis", [2]), extra,
        ]
        if op == "LSTM" && complete {
            args.append("in_cell")
            attrs.append(ONNXWire.text(2, "out_cell"))
            parts.append(ONNXWire.bytes(11, ONNXWire.port("in_cell", 1, 2, batch: 1)))
            parts.append(ONNXWire.bytes(12, ONNXWire.port("out_cell", 1, 2, batch: 1)))
        }
        parts.append(ONNXWire.node(op, args, "series", attrs))
        return ONNXWire.model(parts, rows: fixed, batch: 1)
    }
    for op in ["RNN", "GRU", "LSTM"] {
        let program = try ONNX.decode(file(op), budget: 512)
        let pair = try #require(program.stateSchema?.slots.first?.recurrentPorts)
        #expect(pair.initialHidden == "past" && pair.finalHidden == "future")
        #expect((pair.initialCell != nil) == (op == "LSTM"))
        #expect(program.inputs == [.init("X", width: 2)])
        #expect(try ONNX.decode(file(op, initial: "other"), budget: 512).digest != program.digest)
        let x = try fixture(4, 2, seed: 72)
        let full = try await TensorGraph(program: program).execute(x, route: "host").tensor
        let engine = try Adaptive.load(model: program)
        let session = try engine.session()
        _ = try await session.prefill(NDArray(Array(x.elements.prefix(6)), [1, 3, 2]), expectedSteps: 1)
        let y = try await session.decode(NDArray(Array(x.elements.suffix(2)), [1, 1, 2]))
        let result = try Matrix(rows: 1, columns: 2, y.values(Float.self))
        #expect(try result.relativeError(to: full.taking(3..<4)) < 0.0001)
    }
    for bad in try [
        file("RNN", hidden: 1), file("GRU", fixed: 2), file("LSTM", complete: false),
        file("RNN", extra: ONNXWire.node("Identity", ["past"], "leak")),
        file("LSTM", extra: ONNXWire.node("Identity", ["out_cell"], "leak")),
        file("GRU", extra: ONNXWire.node("Identity", ["X"], "future")),
    ] {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(bad, budget: 512) }
    }
}
