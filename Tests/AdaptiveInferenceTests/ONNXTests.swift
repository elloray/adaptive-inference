import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

@Test func importONNXMatrixAndBiasInBothOrientations() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let projection = [
        ONNXWire.node("Add", ["b", "p"], "z"),
        ONNXWire.node("MatMul", ["X", "W"], "p"),
        ONNXWire.weight("W", [2, 3], [1, 2, 3, 4, 5, 6]),
        ONNXWire.bytes(13, ONNXWire.port("W", 2, 3)),
    ]
    let gemm = [
        ONNXWire.weight("W", [3, 2], [1, 4, 2, 5, 3, 6], raw: false),
        ONNXWire.node("Gemm", ["X", "W", "b"], "z", ONNXWire.attr("transB", 1) + ONNXWire.scale("alpha", 1)),
        ONNXWire.bytes(13, ONNXWire.port("W", 3, 2)),
    ]
    let tail = [
        ONNXWire.node("Softmax", ["r"], "Y", ONNXWire.attr("axis", -1)),
        ONNXWire.node("Relu", ["z"], "r"),
        ONNXWire.weight("b", [3], [1, 2, -1]),
        ONNXWire.bytes(13, ONNXWire.port("z", nil, 3)),
    ]
    for (i, body) in [projection, gemm].enumerated() {
        let data = ONNXWire.model(tail + body, rows: i == 0 ? nil : 1, width: 3)
        let program = try ONNX.decode(data, budget: 36)
        #expect(program.input == "X" && program.output == "Y" && program.inputWidth == 2)
        #expect(program.steps.map { $0.kernel.operation } == ["projection", "bias", "relu", "softmax"])
        if case .projection(let id) = program.steps[0].kernel {
            #expect(program.weights[id]?.elements == [1, 4, 2, 5, 3, 6])
        } else {
            Issue.record("expected projection")
        }
        if i == 0 {
            #expect(try program.analyze(rows: 2).shapes["Y"]?.dimensions == [2, 3])
        } else {
            #expect(throws: AdaptiveError.self) { try program.analyze(rows: 2) }
        }
        let url = root.appending(path: "tiny-\(i).onnx")
        try data.write(to: url)
        let options = LoadOptions(
            digest: Evidence.digest(data), plans: PlanDirectory(root.appending(path: "plans")), learning: .disabled)
        let handle = try await Adaptive.load(model: url, options: options)
        let call = try FunctionInput("forward", ["X": NDArray([Float(2), -1], [1, 2])])
        let result = try await handle.call(call)
        let value = try result.output.tensor("Y").values(Float.self, shape: [1, 3])
        // [2, -1] W + b = [-1, 1, -1]. Softmax sees [0, 1, 0].
        let e = expf(1)
        let expected = [1 / (2 + e), e / (2 + e), 1 / (2 + e)]
        #expect(zip(value, expected).allSatisfy { abs($0 - $1) < 1e-6 })
        let wrong = try FunctionInput("forward", ["input": NDArray([Float(2), -1], [1, 2])])
        await #expect(throws: AdaptiveError.self) { try await handle.call(wrong) }
    }
}

@Test func onnxSiluRequiresSameValueAndExclusiveUse() throws {
    let gate = ONNXWire.node("Sigmoid", ["X"], "gate")
    for operands in [["X", "gate"], ["gate", "X"]] {
        let one = ONNXWire.model([ONNXWire.node("Mul", operands, "Y"), gate, ONNXWire.bytes(13, ONNXWire.port("gate", nil, 2))])
        let fused = try ONNX.decode(one, budget: 0)
        #expect(fused.steps.map(\.kernel) == [.silu] && fused.steps.first?.inputs == ["input"])
    }
    let shared = ONNXWire.model([gate, ONNXWire.node("Mul", ["gate", "X"], "m"), ONNXWire.node("Add", ["m", "gate"], "Y")])
    let branch = try ONNX.decode(shared, budget: 0)
    #expect(branch.steps.map(\.kernel) == [.sigmoid, .multiply, .add])
    let other = ONNXWire.model([gate, ONNXWire.node("Identity", ["X"], "z"), ONNXWire.node("Mul", ["gate", "z"], "Y")])
    #expect(try ONNX.decode(other, budget: 0).steps.last?.kernel == .multiply)
}

@Test func onnxTiedWeightsChargeEachOrientationOnce() throws {
    let w = ONNXWire.weight("W", [2, 2], [1, 2, 3, 4])
    let first = ONNXWire.node("MatMul", ["X", "W"], "h")
    for transpose in [0, 1] {
        let model = ONNXWire.model([w, first, ONNXWire.node("Gemm", ["h", "W"], "Y", ONNXWire.attr("transB", transpose))])
        let bytes = (1 + transpose) * 16
        #expect(try ONNX.decode(model, budget: bytes).weights.count == 1 + transpose)
        #expect(throws: AdaptiveError.self) { try ONNX.decode(model, budget: bytes - 1) }
    }
}

@Test func importONNXGroupedAttentionWithoutIntermediateShapes() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    // The two Q heads project to opposite unit vectors. Both use a single
    // KV head. Width must come from the projection through an identity.
    let projections = [
        ONNXWire.node("Identity", ["projected"], "Q"),
        ONNXWire.node("MatMul", ["X", "Wq"], "projected"),
        ONNXWire.node("MatMul", ["X", "Wk"], "K"),
        ONNXWire.node("MatMul", ["X", "Wv"], "V"),
        ONNXWire.weight("Wq", [2, 4], [1, 0, 0, 1, 0, 1, 1, 0]),
        ONNXWire.weight("Wk", [2, 2], [1, 0, 0, 1]),
        ONNXWire.weight("Wv", [2, 2], [1, 0, 0, 1]),
    ]
    for causal in [false, true] {
        let version = causal ? 24 : 23
        var attrs = ONNXWire.attr("q_num_heads", 2) + ONNXWire.attr("kv_num_heads", 1)
        if causal { attrs.append(ONNXWire.attr("is_causal", 1)) }
        let last = ONNXWire.node("Attention", ["Q", "K", "V"], "Y", attrs)
        let data = ONNXWire.model([last] + projections, rows: causal ? 2 : nil, width: 4, opset: version, batch: 1)
        let program = try ONNX.decode(data, budget: 64)
        #expect(program.batched && program.rows == (causal ? 2 : nil))
        let geometry = try Attention(heads: 2, kvHeads: 1, width: 2)
        #expect(program.steps.last?.kernel == .attention(geometry, causal: causal))
        #expect(try program.analyze(rows: 2).shapes["Y"]?.dimensions == [2, 4])
        let candidates = program.generatedPaths(gpu: false, ane: true, limit: 12)
        let whole = candidates.contains { path in
            path.blocks.count == 1 && path.blocks[0].target == .ane
                && path.blocks[0].region.steps.count == program.steps.count
        }
        #expect(whole == !causal)

        let url = root.appending(path: "gqa-\(version).onnx")
        try data.write(to: url)
        let options = LoadOptions(plans: PlanDirectory(root.appending(path: "plans")), learning: .disabled)
        let model = try await Adaptive.load(model: url, options: options)
        let x: [Float] = [1, 0, 0, 1]
        let result = try await model.call(FunctionInput("forward", ["X": NDArray(x, [1, 2, 2])]))
        let y = try result.output.tensor("Y").values(Float.self, shape: [1, 2, 4])
        #expect(result.receipt.decision.route == "host")
        if !causal, case .editable(let engine) = model {
            // Exercise the file entry point all the way through generated,
            // shape-specific backends on hosts exposing the corresponding devices.
            let eligible = await engine.model.available(for: result.receipt.request)
            let generated = program.generatedPaths(gpu: true, ane: true, limit: 12)
            for path in generated where path.owner.count == program.steps.count && eligible.contains(path.id) {
                let pinned = LoadOptions(mode: .fixed(path.id), learning: .disabled)
                let handle = try await Adaptive.load(model: url, options: pinned)
                let alternative = try await handle.call(FunctionInput("forward", ["X": NDArray(x, [1, 2, 2])]))
                #expect(alternative.receipt.decision.route == path.id)
                #expect(try TensorValues.equivalent(alternative.output, result.output))
            }
        }
        let p = 1 / (1 + expf(-1 / sqrtf(2)))
        let first: [Float] = causal ? [1, 0, 1, 0] : [p, 1 - p, 1 - p, p]
        let expected = first + [1 - p, p, p, 1 - p]
        #expect(zip(y, expected).allSatisfy { abs($0 - $1) < 1e-6 })
        for shape in [[2, 2], [2, 1, 2]] {
            let wrong = try FunctionInput("forward", ["X": NDArray(x, shape)])
            await #expect(throws: AdaptiveError.self) { try await model.call(wrong) }
        }
        let short = try FunctionInput("forward", ["X": NDArray([Float(1), 0], [1, 1, 2])])
        if causal {
            await #expect(throws: AdaptiveError.self) { try await model.call(short) }
        } else {
            let item = try await model.call(short)
            #expect(try item.output.tensor("Y").shape == [1, 1, 4])
        }
    }
}

@Test func onnxAttentionRejectsIncompatibleContractsAndAxes() throws {
    let heads = ONNXWire.attr("q_num_heads", 1) + ONNXWire.attr("kv_num_heads", 1)
    func attention(_ attrs: Data, args: [String] = ["X", "X", "X"]) -> Data {
        ONNXWire.node("Attention", args, "Y", attrs)
    }
    let simple = attention(heads)
    let batched = ONNXWire.model([simple], opset: 24, batch: 1)
    #expect(try ONNX.decode(batched, budget: 0).batched)
    for axis in [-1, 2] {
        let softmax = ONNXWire.node("Softmax", ["X"], "Y", ONNXWire.attr("axis", axis))
        #expect(try ONNX.decode(ONNXWire.model([softmax], batch: 1), budget: 0).steps.first?.kernel == .softmax)
    }
    let invalid = [
        ONNXWire.model([simple], opset: 22, batch: 1),
        ONNXWire.model([simple], opset: 23),
        ONNXWire.model([simple], opset: 24, batch: 2),
        ONNXWire.model([ONNXWire.node("Softmax", ["X"], "Y", ONNXWire.attr("axis", 1))], batch: 1),
        ONNXWire.model([ONNXWire.node("Gemm", ["X", "w"], "Y"), ONNXWire.weight("w", [2, 2], [1, 0, 0, 1])], batch: 1),
    ]
    let unsupported = [
        attention(ONNXWire.attr("q_num_heads", 1)),
        attention(ONNXWire.attr("q_num_heads", 0) + ONNXWire.attr("kv_num_heads", 1)),
        attention(ONNXWire.attr("q_num_heads", 3) + ONNXWire.attr("kv_num_heads", 1)),
        attention(ONNXWire.attr("q_num_heads", 2) + ONNXWire.attr("kv_num_heads", 1)),
        attention(heads + ONNXWire.attr("is_causal", 2)),
        attention(heads + ONNXWire.scale("scale", 0.1)),
        attention(heads + ONNXWire.attr("softmax_precision", 1)),
        attention(heads, args: ["X", "X", "X", "X"]),
        attention(heads + ONNXWire.text(2, "present_key")),
    ]
    for model in invalid + unsupported.map({ ONNXWire.model([$0], opset: 24, batch: 1) }) {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(model, budget: 64) }
    }
}

@Test func onnxRejectsMalformedAndUnsupportedModels() throws {
    let y = ONNXWire.node("Identity", ["X"], "Y")
    let p = ONNXWire.node("MatMul", ["X", "W"], "Y")
    let w = ONNXWire.weight("W", [2, 2], [1, 2, 3, 4])
    let good = ONNXWire.model([y])
    let bad: [Data] = [
        Data(good.dropLast()), Data(repeating: 255, count: 10), good + ONNXWire.int(1, 8),
        good + ONNXWire.bytes(25, Data()), ONNXWire.model([y], rows: 2049), ONNXWire.model([y], dtype: 10),
        ONNXWire.model([y], opset: 12), ONNXWire.model([y], width: 3), ONNXWire.model([y, y]),
        ONNXWire.model([y, ONNXWire.bytes(11, ONNXWire.port("Z", nil, 2))]),
        ONNXWire.model([ONNXWire.node("Identity", ["X"], "Y", ONNXWire.text(7, "custom"))]),
        ONNXWire.model([ONNXWire.node("Relu", ["Y"], "Y")]), ONNXWire.model([ONNXWire.node("Identity", ["input"], "Y")]),
        ONNXWire.model([ONNXWire.node("Softmax", ["X"], "Y", ONNXWire.attr("axis", 0))]),
        ONNXWire.model([ONNXWire.node("Sigmoid", ["X"], "Y", ONNXWire.attr("unexpected", 0))]),
        ONNXWire.model([ONNXWire.node("Gemm", ["X", "W"], "Y", ONNXWire.scale("beta", 2)), w]),
        ONNXWire.model([ONNXWire.node("Gemm", ["X", "W"], "Y", ONNXWire.attr("transA", 1)), w]),
        ONNXWire.model([p, ONNXWire.weight("W", [2], [1, 2])]),
        ONNXWire.model([p, ONNXWire.weight("W", [2, 2], [1, 2, 3, .infinity])]),
        ONNXWire.model([p, ONNXWire.weight("W", [2, 2], [1, 2, 3, 4], extra: ONNXWire.int(14, 1))]),
        ONNXWire.model([p, ONNXWire.weight("W", [2, 2], [1, 2, 3, 4], extra: ONNXWire.bytes(13, Data()))]),
        ONNXWire.model([ONNXWire.node("Add", ["X", "W"], "Y"), w]),
        ONNXWire.model(Array(repeating: y, count: 129)),
    ]
    for data in bad {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(data, budget: 64) }
    }
}

@Test func onnxSamplesUseAnAdjacentDigestBoundFile() throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let file = root.appending(path: "linear.onnx")
    let data = ONNXWire.model([ONNXWire.node("Identity", ["X"], "Y")])
    try data.write(to: file)
    let digest = Evidence.digest(data)
    let url = TuningInputs.sampleURL(for: file)
    #expect(url.lastPathComponent == "linear.onnx.samples.json")
    let bundle = """
        {"version":1,"model":"\(digest)","batches":[{
          "examples":[{"entry":"forward","inputs":{"X":{"dtype":"float32","shape":[1,2],"values":[1,2]}}}],
          "qualification":[{"entry":"forward","inputs":{"X":{"dtype":"float32","shape":[1,2],"values":[3,4]}}}]
        }]}
        """
    try Data(bundle.utf8).write(to: url)
    guard case .graph(let sets) = try TuningInputs.bundled(for: file, digest: digest) else {
        Issue.record("wrong sample decoder")
        return
    }
    #expect(sets.count == 1)
    #expect(throws: AdaptiveError.self) { try TuningInputs.bundled(for: file, digest: "different") }
}

@Test func packedQKVFileCreatesSessionsWithoutAManifest() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = dir.appending(path: "packed.onnx")
    let split = ONNXWire.attr("axis", -1) + ONNXWire.text(2, "k") + ONNXWire.text(2, "v")
    let attention = ONNXWire.attr("q_num_heads", 2) + ONNXWire.attr("kv_num_heads", 1) + ONNXWire.attr("is_causal", 1)
    let parts = [
        ONNXWire.node("Attention", ["q", "k", "v"], "Y", attention),
        ONNXWire.node("Split", ["packed", "sizes"], "q", split),
        ONNXWire.node("MatMul", ["X", "matrix"], "packed"),
        ONNXWire.weight("matrix", [2, 8], [1, 0, 0, 1, 0.5, 0, 1, 0, 0, 1, 1, 0, 0, 0.5, 0, 1]),
    ]
    let data = ONNXWire.model(parts + [ONNXWire.index("sizes", [4, 2, 2])], width: 4, opset: 24, batch: 1)
    try data.write(to: file)
    let budget = try MemoryBudget(bytes: 3 * 2 * 8)
    let options = LoadOptions(
        plans: PlanDirectory(dir.appending(path: "plans")), stateBudget: budget, learning: .disabled)
    let handle = try await Adaptive.load(model: file, goal: .energy, options: options)
    #expect(handle.graphState?.cacheCount == 1)
    let p = try NDArray([Float(1), 0, 0, 1], [1, 2, 2])
    let token = try NDArray([Float(-1), 2], [1, 1, 2])
    let complete = try await handle.call(.sequence(prompt: p, continuation: token))
    #expect(complete.receipt.request == RequestClass("sequence", shape: [2, 2], expectedSteps: 1))
    #expect(budget.reserved == 0)
    let session = try handle.session()
    let a = try await session.prefill(p, expectedSteps: 1)
    #expect(budget.reserved == 48)
    let b = try await session.decode(token)
    let values = try a.values(Float.self) + b.values(Float.self)
    #expect(try complete.output.tensor("Y").values(Float.self, shape: [1, 3, 4]) == values)
    for sizes in [[2, 2, 2], [4, 1, 3], [4, 0, 4], [Int.max, 1, 1]] {
        let malformed = ONNXWire.model(parts + [ONNXWire.index("sizes", sizes)], width: 4, opset: 24, batch: 1)
        #expect(throws: AdaptiveError.self) { try ONNX.decode(malformed, budget: 64) }
    }
}

@Test func typedConstantsNormalizationAndCausalSum() async throws {
    let parts = [
        ONNXWire.node("Constant", [], "axis", ONNXWire.attr("value_int", -2)),
        ONNXWire.node("Constant", [], "one", ONNXWire.scale("value_float", 1)),
        ONNXWire.node("CumSum", ["X", "axis"], "s"),
        ONNXWire.node("Sub", ["one", "s"], "z"),
        ONNXWire.node("LayerNormalization", ["z", "w", "b"], "n", ONNXWire.scale("epsilon", 1)),
        ONNXWire.node("ReduceMean", ["n", "axes"], "m"),
        ONNXWire.node("Sub", ["n", "m"], "Y"),
        ONNXWire.weight("w", [2], [1, 1]), ONNXWire.weight("b", [2], [0, 0]), ONNXWire.index("axes", [-1]),
    ]
    let program = try ONNX.decode(ONNXWire.model(parts, opset: 18), budget: 20)
    #expect(program.stateSchema?.slots.map(\.kind) == [.runningSum])
    let model = try TensorGraph(program: program)
    let x = try Matrix(rows: 2, columns: 2, [1, 3, 4, 0])
    let result = try await model.execute(x, route: "host").tensor
    let a = 1 / sqrtf(2)
    #expect(try result.relativeError(to: Matrix(rows: 2, columns: 2, [a, -a, -a, a])) < 1e-6)
    #expect(throws: AdaptiveError.self) { try ONNX.decode(ONNXWire.model(parts, opset: 18), budget: 19) }
    let invalid = [
        ONNXWire.node("Constant", [], "axis", ONNXWire.attr("value_int", 1)), ONNXWire.node("CumSum", ["X", "axis"], "Y"),
    ]
    #expect(throws: AdaptiveError.self) { try ONNX.decode(ONNXWire.model(invalid), budget: 0) }
}

@Test func contiguousSlicesAndConcatenation() async throws {
    let file = ONNXWire.model([
        ONNXWire.node("Concat", ["last", "first"], "Y", ONNXWire.attr("axis", 1)),
        ONNXWire.node("Slice", ["X", "negative", "end", "axis"], "last"),
        ONNXWire.node("Slice", ["X", "zero", "one", "axis"], "first"),
        ONNXWire.index("negative", [-1]), ONNXWire.index("end", [Int.max]), ONNXWire.index("axis", [1]),
        ONNXWire.index("zero", [0]), ONNXWire.index("one", [1]),
    ])
    let model = try TensorGraph(program: ONNX.decode(file, budget: 0))
    let x = try Matrix(rows: 2, columns: 2, [1, 2, 3, 4])
    let y = try await model.execute(x, route: "host").tensor
    #expect(y.elements == [2, 1, 4, 3])
}

@Test func inferenceBatchNormAndBoundedActivationsRespectAxisOrder() async throws {
    let swap = ONNXWire.integers("perm", [0, 2, 1])
    let base = [
        ONNXWire.node("Transpose", ["X"], "nc", swap),
        ONNXWire.weight("g", [2], [2, 1]), ONNXWire.weight("b", [2], [1, -1]),
        ONNXWire.weight("mean", [2], [4, 1]), ONNXWire.weight("var", [2], [3, 0]),
        ONNXWire.weight("delta", [2, 1], [1, -1]), ONNXWire.weight("limit", [], [3]),
        ONNXWire.node("Add", ["norm", "delta"], "shift"),
        ONNXWire.node("Clip", ["shift", "", "limit"], "bounded"),
        ONNXWire.node("HardSwish", ["bounded"], "a"),
        ONNXWire.node("Transpose", ["a"], "Y", swap),
    ]
    func file(_ training: Int) -> Data {
        let options = ONNXWire.attr("training_mode", training) + ONNXWire.scale("epsilon", 1)
        let norm = ONNXWire.node("BatchNormalization", ["nc", "g", "b", "mean", "var"], "norm", options)
        return ONNXWire.model(base + [norm], batch: 1)
    }
    #expect(throws: AdaptiveError.self) { try ONNX.decode(file(1), budget: 128) }
    let program = try ONNX.decode(file(0), budget: 128)
    let x = try Matrix(rows: 3, columns: 2, [1, 0, 4, 4, 9, 8])
    let result = try await TensorGraph(program: program).execute(x, route: "host").tensor
    // Before HardSwish the two channels are min(x0 - 2, 3) and min(x1 - 3, 3).
    let expected = try Matrix(rows: 3, columns: 2, [-1 / 3, 0, 5 / 3, 2 / 3, 3, 3])
    #expect(try result.worstRowError(to: expected) < 1e-5)
    let timeConstant = ONNXWire.weight("wrong", [1, 2, 1], [1, 2])
    let invalid = ONNXWire.model([timeConstant, ONNXWire.node("Add", ["X", "wrong"], "Y")], rows: 2, batch: 1)
    #expect(throws: AdaptiveError.self) { try ONNX.decode(invalid, budget: 128) }
}
