import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

@Test func tablePositionsAreAbsoluteAcrossLocalCacheWraps() async throws {
    func file(extra: Data = Data()) -> Data {
        let dims = ONNXWire.bytes(1, ONNXWire.int(1, 1)) + ONNXWire.bytes(1, ONNXWire.text(2, "rows"))
        let indices = ONNXWire.bytes(1, ONNXWire.int(1, 7) + ONNXWire.bytes(2, dims))
        let position = ONNXWire.text(1, "index") + ONNXWire.bytes(2, indices)
        let rotary = ONNXWire.node("RotaryEmbedding", ["X", "c", "s", "index"], "r", ONNXWire.attr("num_heads", 1))
        var attention = ONNXWire.attr("q_num_heads", 1) + ONNXWire.attr("kv_num_heads", 1)
        attention.append(ONNXWire.attr("is_causal", 1))
        attention.append(ONNXWire.attr("left_window_size", 0))
        var graph = ONNXWire.text(2, "absolute")
        graph.append(ONNXWire.bytes(11, ONNXWire.port("X", nil, 2, batch: 1)))
        graph.append(ONNXWire.bytes(11, position))
        graph.append(ONNXWire.bytes(12, ONNXWire.port("Y", nil, 2, batch: 1)))
        graph.append(ONNXWire.weight("c", [4, 1], [1, 0, -1, 0]))
        graph.append(ONNXWire.weight("s", [4, 1], [0, 1, 0, -1]))
        graph.append(rotary)
        graph.append(ONNXWire.node("Attention", ["r", "r", "r"], "Y", attention))
        graph.append(extra)
        return ONNXWire.int(1, 13) + ONNXWire.bytes(7, graph) + ONNXWire.bytes(8, ONNXWire.int(2, 25))
    }
    let program = try ONNX.decode(file(), budget: 32)
    #expect(program.managedPositions == ["index"])
    #expect(program.inputs == [.init("X", width: 2)])
    #expect(program.stateSchema?.positionLimit == 4)
    #expect(program.graph.nodes.compactMap(\.state) == ["Y"])
    #expect(throws: AdaptiveError.self) { try program.analyze(rows: 5) }
    #expect(throws: AdaptiveError.self) {
        try ONNX.decode(file(extra: ONNXWire.node("Identity", ["index"], "shared")), budget: 32)
    }
    let x = try NDArray([Float(1), 2], [1, 1, 2])
    let answers: [[Float]] = [[1, 2], [-2, 1], [-1, -2], [2, -1]]
    let ids = (try? MetalExecutor()) == nil ? ["host"] : ["host", "sequence/metal"]
    for id in ids {
        let engine = try Adaptive.load(model: program, mode: .fixed(id))
        #expect(throws: AdaptiveError.self) { try engine.session(capacity: 5) }
        let session = try engine.session()
        for i in answers.indices {
            let y: NDArray
            if i == 0 { y = try await session.prefill(x, expectedSteps: 3) }
            else { y = try await session.decode(x) }
            #expect(try y.values(Float.self) == answers[i])
        }
        await #expect(throws: AdaptiveError.self) { try await session.decode(x) }
        #expect(await session.position == 4)
    }
}

@Test func partialRotationsLeaveTheTailOfEveryHeadUnchanged() throws {
    let weights = try [
        "cos": Matrix(rows: 1, columns: 2, [0, 0]), "sin": Matrix(rows: 1, columns: 2, [1, 1]),
    ]
    let x = try Matrix(rows: 1, columns: 12, [1,2,3,4,5,6,7,8,9,10,11,12])
    for interleaved in [true, false] {
        let table = try RotaryTable(
            headWidth: 6, rotatedWidth: 4, cosine: "cos", sine: "sin", interleaved: interleaved)
        let expected: [Float] = interleaved
            ? [-2,1,-4,3,5,6,-8,7,-10,9,11,12] : [-3,-4,1,2,5,6,-9,-10,7,8,11,12]
        #expect(try table.evaluate(x, weights: weights, position: 0).elements == expected)
    }
}

private extension ONNXWire {
    static func headGraph(
        native: Bool = false, causal: Bool = true, axis: Int = -1, diagonal: Int = 1,
        penalty: Float = -.infinity, scale: Float = 1 / sqrtf(2), shared: Bool = false
    ) -> Data {
        let swap = integers("perm", [0, 2, 1, 3])
        var body = [
            index("split", [1, 0, 1, 2]), index("merge", [1, 0, -1]),
            node("Reshape", ["X", "split"], "splitHeads"),
            node("Transpose", ["splitHeads"], "heads", swap),
            node("Transpose", ["ctx"], "merged", swap),
            node("Reshape", ["merged", "merge"], "Y"),
        ]
        if native {
            body.append(node("Attention", ["heads", "heads", "heads"], "ctx", attr("is_causal", causal ? 1 : 0)))
        } else {
            body.append(node("Transpose", ["heads"], "keys", integers("perm", [0, 1, 3, 2])))
            body.append(node("MatMul", ["heads", "keys"], "scores"))
            body.append(weight("factor", [], [scale]))
            body.append(node("Mul", ["scores", "factor"], "scaled"))
            if causal {
                let tensor = int(1, 1) + int(2, 1) + bytes(9, floats([penalty]))
                let fill = bytes(5, text(1, "value") + int(20, 4) + bytes(5, tensor))
                body.append(node("Shape", ["scores"], "dimensions"))
                body.append(node("ConstantOfShape", ["dimensions"], "limit", fill))
                body.append(node("Constant", [], "offset", attr("value_int", diagonal)))
                body.append(node("Trilu", ["limit", "offset"], "mask"))
                body.append(node("Add", ["mask", "scaled"], "visible"))
            }
            body.append(node("Softmax", [causal ? "visible" : "scaled"], "p", attr("axis", axis)))
            body.append(node("MatMul", ["p", "heads"], "ctx"))
        }
        if shared { body.append(node("Identity", ["heads"], "escape")) }
        return model(body, opset: native ? 23 : 17, batch: 1)
    }
}

@Test func recoveredHeadViewsProveKeyAxisAndCausality() async throws {
    let x = try Matrix(rows: 2, columns: 2, [1, 0, 0, 1])
    let p = 1 / (1 + expf(-1 / sqrtf(2)))
    for causal in [false, true] {
        for native in [true, false] {
            let program = try ONNX.decode(ONNXWire.headGraph(native: native, causal: causal), budget: 4)
            #expect(program.steps.map { $0.kernel.operation } == ["attention"])
            #expect((program.stateSchema != nil) == causal)
            let graph = try TensorGraph(program: program)
            let expected: [Float] = causal ? [1, 0, 1 - p, p] : [p, 1 - p, 1 - p, p]
            let result = try await graph.execute(x, route: "host").tensor
            #expect(zip(result.elements, expected).allSatisfy { abs($0 - $1) < 1e-6 })
            if causal {
                let model = try Adaptive.load(model: program)
                let left = try NDArray([Float(1), 0], [1, 1, 2]), right = try NDArray([Float(0), 1], [1, 1, 2])
                let output = try await model.run(.sequence(prompt: left, continuation: right))
                let values = try output.output.tensor("Y").values(Float.self)
                #expect(zip(values, expected).allSatisfy { abs($0 - $1) < 1e-6 })
            }
        }
    }
    for bad in [
        ONNXWire.headGraph(axis: 2), ONNXWire.headGraph(diagonal: 0), ONNXWire.headGraph(penalty: -10_000),
        ONNXWire.headGraph(scale: 0.1), ONNXWire.headGraph(shared: true),
    ] {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(bad, budget: 32) }
    }
}
