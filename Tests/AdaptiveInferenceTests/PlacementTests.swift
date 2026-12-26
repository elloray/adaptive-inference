import Foundation
import CoreAI
import Testing
@testable import AdaptiveInference

@Test(.enabled(if: hasFixtures)) func regionPlacement() async throws {
    let source = try Artifact.open(fixtures.appending(path: "classifier.aimodel"))
    let variant = try await TensorGraph.Variant(
        "core", asset: source, preference: .ane, entry: "classify",
        input: "x", output: "scores", rows: 8, replacing: ["project", "act"])
    let weights = try Matrix(rows: 5, columns: 7, (0..<35).map { Float($0) / 35 - 0.5 })
    let head = try fixture(3, 5, seed: 59)
    let steps: [TensorGraph.Step] = [
        .init("sum", .add, inputs: ["input", "input"]),
        .init("project", .projection("w"), inputs: ["sum"]),
        .init("act", .silu, inputs: ["project"]),
        .init("logits", .projection("head"), inputs: ["act"]),
    ]
    let model = try TensorGraph(
        inputWidth: 7, steps: steps, weights: ["w": weights, "head": head],
        metal: MetalExecutor(), variants: [variant])
    let x = try fixture(8, 7, seed: 71)
    let reference = try naive(naive(x.map { $0 + $0 }, weights).silu(), head)
    for route in ["host", "core", "core/mps", "prefix-1", "suffix-1", "mps", "channels"] {
        let engine = try Adaptive.load(model: model, mode: .fixed(route))
        let out = try await engine.run(x)
        #expect(try out.output.tensor.relativeError(to: reference) < 0.005)
        if route == "core/mps" { #expect(out.output.boundaries == 2) }
    }
    let leak = [TensorGraph.Step("leak", .add, inputs: ["act", "project"])]
    #expect(throws: AdaptiveError.self) {
        try TensorGraph(
            inputWidth: 7, steps: Array(steps.dropLast()) + leak, weights: ["w": weights], variants: [variant])
    }
    let wrong = try fixture(9, 7)
    let available = await model.available(for: try model.classify(wrong))
    #expect(!available.contains("core/mps") && !available.contains("core"))
}

@Test(.enabled(if: hasFixtures)) func textGraphOwnership() throws {
    let model = try Qwen2(at: denseRoot)
    let graph = try model.dataflow()
    #expect(graph.shapes["logits"]?.dimensions == [1, model.vocabSize])
    #expect(graph.shapes["layer.1.k"]?.dimensions == [-1, model.attention.kvWidth])
    #expect(try graph.projectionCuts(using: .accelerate).isEmpty)
    #expect(try !graph.projectionCuts(using: .metal).isEmpty)
    let kvOwners = graph.nodes.compactMap(\.state)
    #expect(kvOwners == ["layer.0.kv", "layer.1.kv"])
}
