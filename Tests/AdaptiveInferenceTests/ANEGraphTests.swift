import CoreML
import Foundation
import Testing
@testable import AdaptiveInference

/// Use the system reader and CPU execution as an independent check of the
/// serialized model. This does not claim ANE placement or measure speed.
private func predictANEGraph(_ bytes: Data, input: Matrix, width: Int) throws -> Matrix {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let url = dir.appending(path: "Region.mlmodel")
    try bytes.write(to: url)
    let compiled = try MLModel.compileModel(at: url)
    defer { try? FileManager.default.removeItem(at: compiled) }
    let configuration = MLModelConfiguration()
    configuration.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf: compiled, configuration: configuration)
    let x = try MLMultiArray(
        shape: [1, NSNumber(value: input.columns), 1, NSNumber(value: input.rows)], dataType: .float32)
    for row in 0..<input.rows {
        for channel in 0..<input.columns {
            x[[0, NSNumber(value: channel), 0, NSNumber(value: row)]] =
                NSNumber(value: input.elements[row * input.columns + channel])
        }
    }
    let features = try MLDictionaryFeatureProvider(dictionary: ["x": x])
    let output = try model.prediction(from: features)
    let y = try #require(output.featureValue(for: "y")?.multiArrayValue)
    try #require(y.dataType == .float32)
    try #require(y.shape.map(\.intValue) == [1, width, 1, input.rows])
    var values = [Float]()
    for row in 0..<input.rows {
        for channel in 0..<width {
            values.append(y[[0, NSNumber(value: channel), 0, NSNumber(value: row)]].floatValue)
        }
    }
    return try Matrix(rows: input.rows, columns: width, values)
}

@Test func aneGraphGroupedAttentionAndUnequalProjectionFusion() throws {
    let x = try fixture(7, 5, seed: 11)
    let q = try fixture(12, 5, seed: 17)
    let k = try fixture(6, 5, seed: 41)
    let v = try fixture(6, 5, seed: 63)
    let bias = try fixture(1, 12, seed: 71)
    let geometry = try Attention(heads: 4, kvHeads: 2, width: 3)
    let region = TensorRegion(
        input: "source", output: "context", inputWidth: 5, outputWidth: 12,
        steps: [
            .init("q", .projection("wq"), inputs: ["source"]),
            .init("shift", .bias("b"), inputs: ["q"]),
            .init("k", .projection("wk"), inputs: ["source"]),
            .init("v", .projection("wv"), inputs: ["source"]),
            .init("context", .attention(geometry, causal: false), inputs: ["shift", "k", "v"]),
        ], weights: ["wq": q, "wk": k, "wv": v, "b": bias],
        widths: ["source": 5, "q": 12, "shift": 12, "k": 6, "v": 6, "context": 12])
    #expect(ANEGraph.canFuse(region))
    let expected = try geometry.evaluate(
        query: naive(x, q).adding(bias.elements), key: naive(x, k), value: naive(x, v))
    let separate = try ANEGraph.encode(region, rows: x.rows, fused: false)
    let fused = try ANEGraph.encode(region, rows: x.rows, fused: true)
    #expect(separate != fused)
    #expect(try ANEGraph.encode(region, rows: x.rows, fused: true) == fused)
    for bytes in [separate, fused] {
        let actual = try predictANEGraph(bytes, input: x, width: 12)
        #expect(try actual.relativeError(to: expected) < 0.0001)
    }
}

@Test func aneGraphQueryTilesKeepTheFullKeyAxis() throws {
    let rows = 259
    // The highest scoring keys for the first head live in the three-row
    // tail. The second head prefers the prefix. Both must see all 259 keys.
    var values = [Float]()
    for i in 0..<rows {
        values.append(contentsOf: i < 256 ? [1, 0] : [20, Float(i - 255)])
    }
    let input = try Matrix(rows: rows, columns: 2, values)
    let weights = try Matrix(rows: 4, columns: 2, [1, 0, 0, 1, -1, 0, 0, -1])
    let geometry = try Attention(heads: 2, kvHeads: 1, width: 2)
    let region = TensorRegion(
        input: "src", output: "ctx", inputWidth: 2, outputWidth: 4,
        steps: [
            .init("q", .projection("w"), inputs: ["src"]),
            .init("ctx", .attention(geometry, causal: false), inputs: ["q", "src", "src"]),
        ], weights: ["w": weights], widths: ["src": 2, "q": 4, "ctx": 4])
    let expected = try geometry.evaluate(query: naive(input, weights), key: input, value: input)
    let bytes = try ANEGraph.encode(region, rows: rows, fused: false, tiled: true)
    let untiled = try ANEGraph.encode(region, rows: rows, fused: false)
    #expect(bytes != untiled)
    let actual = try predictANEGraph(bytes, input: input, width: 4)
    #expect(try actual.relativeError(to: expected) < 0.0001)
    let tail = try expected.taking(256..<rows)
    #expect(try actual.taking(256..<rows).relativeError(to: tail) < 0.0001)
    let single = try ANEGraph.encode(region, rows: 256, fused: false, tiled: true)
    let original = try ANEGraph.encode(region, rows: 256, fused: false)
    #expect(single == original)
    #expect(throws: AdmissionFailure.self) {
        try ANEGraph.encode(region, rows: 2048 * 256 + 1, fused: false, tiled: true)
    }
}

@Test func aneGraphPointwiseAndChannelSoftmax() throws {
    let x = try Matrix(rows: 2, columns: 3, [-2, 0, 3, 500, 501, 499])
    // Use names that could collide with generated layer names or I/O.
    let region = TensorRegion(
        input: "y", output: "x", inputWidth: 3, outputWidth: 3,
        steps: [
            .init("src", .identity, inputs: ["y"]),
            .init("pos", .relu, inputs: ["src"]),
            .init("gate", .sigmoid, inputs: ["src"]),
            .init("mix", .multiply, inputs: ["pos", "gate"]),
            .init("a", .silu, inputs: ["src"]),
            .init("sum", .add, inputs: ["mix", "a"]),
            .init("x", .softmax, inputs: ["sum"]),
        ], weights: [:],
        widths: ["y": 3, "src": 3, "pos": 3, "gate": 3, "mix": 3, "a": 3, "sum": 3, "x": 3])
    #expect(!ANEGraph.canFuse(region))
    let bytes = try ANEGraph.encode(region, rows: x.rows, fused: false)
    let actual = try predictANEGraph(bytes, input: x, width: x.columns)
    var probabilities = [Float]()
    for row in 0..<x.rows {
        let logits = x.elements[(row * 3)..<(row * 3 + 3)].map { ($0 + max($0, 0)) / (1 + expf(-$0)) }
        let maximum = try #require(logits.max())
        let exps = logits.map { expf($0 - maximum) }
        let sum = exps.reduce(0, +)
        probabilities.append(contentsOf: exps.map { $0 / sum })
    }
    let expected = try Matrix(rows: x.rows, columns: x.columns, probabilities)
    #expect(try actual.relativeError(to: expected) < 0.0001)
}

@Test func aneGraphRejectsUnsupportedAndMalformedRegions() throws {
    let geometry = try Attention(heads: 1, kvHeads: 1, width: 2)
    let causal = TensorProgram.Step("out", .attention(geometry, causal: true), inputs: ["in", "in", "in"])
    #expect(!ANEGraph.supports(causal))
    let badBias = try fixture(2, 2)
    func encode(_ step: TensorProgram.Step, rows: Int = 3) throws -> Data {
        let region = TensorRegion(
            input: "in", output: "out", inputWidth: 2, outputWidth: 2,
            steps: [step], weights: ["b": badBias], widths: ["in": 2, "out": 2])
        return try ANEGraph.encode(region, rows: rows, fused: true)
    }
    #expect(throws: AdaptiveError.self) { try encode(causal) }
    #expect(throws: AdaptiveError.self) { try encode(.init("out", .add, inputs: ["in"])) }
    #expect(throws: AdaptiveError.self) { try encode(.init("out", .bias("b"), inputs: ["in"])) }
    #expect(throws: AdaptiveError.self) { try encode(.init("out", .projection("missing"), inputs: ["in"])) }
    #expect(throws: AdaptiveError.self) { try encode(.init("out", .identity, inputs: ["late"])) }
    #expect(throws: AdaptiveError.self) { try encode(.init("out", .identity, inputs: ["in"]), rows: 0) }
    #expect(throws: AdaptiveError.self) { try encode(.init("out", .identity, inputs: ["in"]), rows: Int.max) }
}

@Test func temporalConvolutionNormalizationAndChannelSlicesCompileTogether() throws {
    let x = try fixture(7, 4)
    let conv = try TemporalConvolution(taps: 3, dilation: 2, groups: 2, paddingLeft: 2)
    let weights = try [
        "filter": fixture(6, 6, seed: 155), "g": Matrix(rows: 1, columns: 3, [0.5, 1, 1.5]),
        "bias": Matrix(rows: 1, columns: 3, [-0.5, 0.1, 2]),
    ]
    let steps: [TensorProgram.Step] = [
        .init("features", .convolution(conv, weight: "filter"), inputs: ["x"]),
        .init("selected", .slice(start: 2, count: 3), inputs: ["features"]),
        .init("norm", .normalize(.layerNorm, gain: "g", bias: "bias", epsilon: 1e-5), inputs: ["selected"]),
        .init("result", .unary(.geluTanh), inputs: ["norm"]),
    ]
    let region = TensorRegion(
        input: "x", output: "result", inputWidth: 4, outputWidth: 3, steps: steps, weights: weights,
        widths: ["x": 4, "features": 6, "selected": 3, "norm": 3, "result": 3])
    var expected = x
    for step in steps { expected = try step.kernel.evaluate([expected], weights: weights) }
    let bytes = try ANEGraph.encode(region, rows: 7, fused: false)
    let y = try predictANEGraph(bytes, input: x, width: 3)
    #expect(try y.worstRowError(to: expected) < 0.005)
}
