import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

// Small, self-contained protobuf fixtures. No generated models or exporters.
private enum Wire {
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

@Test func importONNXMatrixAndBiasInBothOrientations() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let projection = [
        Wire.node("Add", ["b", "p"], "z"),
        Wire.node("MatMul", ["X", "W"], "p"),
        Wire.weight("W", [2, 3], [1, 2, 3, 4, 5, 6]),
        Wire.bytes(13, Wire.port("W", 2, 3)),
    ]
    let gemm = [
        Wire.weight("W", [3, 2], [1, 4, 2, 5, 3, 6], raw: false),
        Wire.node("Gemm", ["X", "W", "b"], "z", Wire.attr("transB", 1) + Wire.scale("alpha", 1)),
        Wire.bytes(13, Wire.port("W", 3, 2)),
    ]
    let tail = [
        Wire.node("Softmax", ["r"], "Y", Wire.attr("axis", -1)),
        Wire.node("Relu", ["z"], "r"),
        Wire.weight("b", [3], [1, 2, -1]),
        Wire.bytes(13, Wire.port("z", nil, 3)),
    ]
    for (i, body) in [projection, gemm].enumerated() {
        let data = Wire.model(tail + body, rows: i == 0 ? nil : 1, width: 3)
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
    let gate = Wire.node("Sigmoid", ["X"], "gate")
    for operands in [["X", "gate"], ["gate", "X"]] {
        let one = Wire.model([Wire.node("Mul", operands, "Y"), gate, Wire.bytes(13, Wire.port("gate", nil, 2))])
        let fused = try ONNX.decode(one, budget: 0)
        #expect(fused.steps.map(\.kernel) == [.silu] && fused.steps.first?.inputs == ["input"])
    }
    let shared = Wire.model([gate, Wire.node("Mul", ["gate", "X"], "m"), Wire.node("Add", ["m", "gate"], "Y")])
    let branch = try ONNX.decode(shared, budget: 0)
    #expect(branch.steps.map(\.kernel) == [.sigmoid, .multiply, .add])
    let other = Wire.model([gate, Wire.node("Identity", ["X"], "z"), Wire.node("Mul", ["gate", "z"], "Y")])
    #expect(try ONNX.decode(other, budget: 0).steps.last?.kernel == .multiply)
}

@Test func onnxTiedWeightsChargeEachOrientationOnce() throws {
    let w = Wire.weight("W", [2, 2], [1, 2, 3, 4])
    let first = Wire.node("MatMul", ["X", "W"], "h")
    for transpose in [0, 1] {
        let model = Wire.model([w, first, Wire.node("Gemm", ["h", "W"], "Y", Wire.attr("transB", transpose))])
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
        Wire.node("Identity", ["projected"], "Q"),
        Wire.node("MatMul", ["X", "Wq"], "projected"),
        Wire.node("MatMul", ["X", "Wk"], "K"),
        Wire.node("MatMul", ["X", "Wv"], "V"),
        Wire.weight("Wq", [2, 4], [1, 0, 0, 1, 0, 1, 1, 0]),
        Wire.weight("Wk", [2, 2], [1, 0, 0, 1]),
        Wire.weight("Wv", [2, 2], [1, 0, 0, 1]),
    ]
    for causal in [false, true] {
        let version = causal ? 24 : 23
        var attrs = Wire.attr("q_num_heads", 2) + Wire.attr("kv_num_heads", 1)
        if causal { attrs.append(Wire.attr("is_causal", 1)) }
        let last = Wire.node("Attention", ["Q", "K", "V"], "Y", attrs)
        let data = Wire.model([last] + projections, rows: causal ? 2 : nil, width: 4, opset: version, batch: 1)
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
    let heads = Wire.attr("q_num_heads", 1) + Wire.attr("kv_num_heads", 1)
    func attention(_ attrs: Data, args: [String] = ["X", "X", "X"]) -> Data {
        Wire.node("Attention", args, "Y", attrs)
    }
    let simple = attention(heads)
    let batched = Wire.model([simple], opset: 24, batch: 1)
    #expect(try ONNX.decode(batched, budget: 0).batched)
    for axis in [-1, 2] {
        let softmax = Wire.node("Softmax", ["X"], "Y", Wire.attr("axis", axis))
        #expect(try ONNX.decode(Wire.model([softmax], batch: 1), budget: 0).steps.first?.kernel == .softmax)
    }
    let invalid = [
        Wire.model([simple], opset: 22, batch: 1),
        Wire.model([simple], opset: 23),
        Wire.model([simple], opset: 24, batch: 2),
        Wire.model([Wire.node("Softmax", ["X"], "Y", Wire.attr("axis", 1))], batch: 1),
        Wire.model([Wire.node("Gemm", ["X", "w"], "Y"), Wire.weight("w", [2, 2], [1, 0, 0, 1])], batch: 1),
    ]
    let unsupported = [
        attention(Wire.attr("q_num_heads", 1)),
        attention(Wire.attr("q_num_heads", 0) + Wire.attr("kv_num_heads", 1)),
        attention(Wire.attr("q_num_heads", 3) + Wire.attr("kv_num_heads", 1)),
        attention(Wire.attr("q_num_heads", 2) + Wire.attr("kv_num_heads", 1)),
        attention(heads + Wire.attr("is_causal", 2)),
        attention(heads + Wire.scale("scale", 0.1)),
        attention(heads + Wire.attr("softmax_precision", 1)),
        attention(heads, args: ["X", "X", "X", "X"]),
        attention(heads + Wire.text(2, "present_key")),
    ]
    for model in invalid + unsupported.map({ Wire.model([$0], opset: 24, batch: 1) }) {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(model, budget: 64) }
    }
}

@Test func onnxRejectsMalformedAndUnsupportedModels() throws {
    let y = Wire.node("Identity", ["X"], "Y")
    let p = Wire.node("MatMul", ["X", "W"], "Y")
    let w = Wire.weight("W", [2, 2], [1, 2, 3, 4])
    let good = Wire.model([y])
    let bad: [Data] = [
        Data(good.dropLast()), Data(repeating: 255, count: 10), good + Wire.int(1, 8),
        good + Wire.bytes(25, Data()), Wire.model([y], rows: 2049), Wire.model([y], dtype: 10),
        Wire.model([y], opset: 12), Wire.model([y], width: 3), Wire.model([y, y]),
        Wire.model([y, Wire.bytes(11, Wire.port("Z", nil, 2))]),
        Wire.model([Wire.node("Identity", ["X"], "Y", Wire.text(7, "custom"))]),
        Wire.model([Wire.node("Relu", ["Y"], "Y")]), Wire.model([Wire.node("Identity", ["input"], "Y")]),
        Wire.model([Wire.node("Softmax", ["X"], "Y", Wire.attr("axis", 0))]),
        Wire.model([Wire.node("Sigmoid", ["X"], "Y", Wire.attr("unexpected", 0))]),
        Wire.model([Wire.node("Gemm", ["X", "W"], "Y", Wire.scale("beta", 2)), w]),
        Wire.model([Wire.node("Gemm", ["X", "W"], "Y", Wire.attr("transA", 1)), w]),
        Wire.model([p, Wire.weight("W", [2], [1, 2])]),
        Wire.model([p, Wire.weight("W", [2, 2], [1, 2, 3, .infinity])]),
        Wire.model([p, Wire.weight("W", [2, 2], [1, 2, 3, 4], extra: Wire.int(14, 1))]),
        Wire.model([p, Wire.weight("W", [2, 2], [1, 2, 3, 4], extra: Wire.bytes(13, Data()))]),
        Wire.model([Wire.node("Add", ["X", "W"], "Y"), w]),
        Wire.model(Array(repeating: y, count: 129)),
    ]
    for data in bad {
        #expect(throws: AdaptiveError.self) { try ONNX.decode(data, budget: 64) }
    }
}

@Test func onnxSamplesUseAnAdjacentDigestBoundFile() throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let file = root.appending(path: "linear.onnx")
    let data = Wire.model([Wire.node("Identity", ["X"], "Y")])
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
