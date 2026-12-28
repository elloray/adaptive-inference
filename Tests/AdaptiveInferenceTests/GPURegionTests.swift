import Foundation
import Testing
@testable import AdaptiveInference

@Test func gpuRegionSpecializesAResidualAndReusesConstants() async throws {
    let weight = try fixture(7, 3, seed: 33)
    let bias = try fixture(1, 7, seed: 5)
    let region = TensorRegion(
        input: "x", output: "prob", inputWidth: 3, outputWidth: 7,
        steps: [
            .init("p", .projection("w"), inputs: ["x"]),
            .init("z", .bias("b"), inputs: ["p"]),
            .init("a", .silu, inputs: ["z"]),
            .init("bypass", .relu, inputs: ["z"]),
            .init("gate", .sigmoid, inputs: ["p"]),
            .init("gated", .multiply, inputs: ["bypass", "gate"]),
            .init("sum", .add, inputs: ["a", "gated"]),
            .init("skip", .identity, inputs: ["sum"]),
            .init("prob", .softmax, inputs: ["skip"]),
        ], weights: ["w": weight, "b": bias],
        widths: [
            "x": 3, "p": 7, "z": 7, "a": 7, "bypass": 7, "gate": 7,
            "gated": 7, "sum": 7, "skip": 7, "prob": 7,
        ])
    let program = try GPURegion(region, rows: 5, metal: MetalExecutor())
    let x = try fixture(5, 3, seed: 1)
    let y = try fixture(5, 3, seed: 16)
    async let first = program.run(x)
    async let second = program.run(y)
    let (a, b) = try await (first, second)
    for (input, output) in [(x, a), (y, b)] {
        let p = try naive(input, weight)
        let z = try p.adding(bias.elements)
        let gated = try z.combine(p) { max(0, $0) / (1 + expf(-$1)) }
        let expected = try z.silu().combine(gated, +).rowSoftmax()
        #expect(try output.relativeError(to: expected) < 1e-4)
    }
    await #expect(throws: AdaptiveError.self) { try await program.run(fixture(3, 5)) }
    await #expect(throws: AdaptiveError.self) { try await program.run(fixture(5, 4)) }
}

@Test func gpuRegionRespectsGroupedHeadsAndCausalVisibility() async throws {
    let metal = try MetalExecutor()
    let x = try fixture(7, 5, seed: 72)
    let layout = try Attention(heads: 4, kvHeads: 2, width: 16)
    let q = try fixture(layout.queryWidth, 5, seed: 17)
    let k = try fixture(layout.kvWidth, 5, seed: 34)
    let v = try fixture(layout.kvWidth, 5, seed: 63)
    for causal in [false, true] {
        let region = TensorRegion(
            input: "in", output: "y", inputWidth: 5, outputWidth: layout.queryWidth,
            steps: [
                .init("q", .projection("q"), inputs: ["in"]),
                .init("k", .projection("k"), inputs: ["in"]),
                .init("v", .projection("v"), inputs: ["in"]),
                .init("y", .attention(layout, causal: causal), inputs: ["q", "k", "v"]),
            ], weights: ["q": q, "k": k, "v": v],
            widths: [
                "in": 5, "q": layout.queryWidth, "k": layout.kvWidth,
                "v": layout.kvWidth, "y": layout.queryWidth,
            ])
        let program = try GPURegion(region, rows: x.rows, metal: metal)
        let output = try await program.run(x)
        let expected = try layout.evaluate(
            query: naive(x, q), key: naive(x, k), value: naive(x, v), causalOffset: causal ? 0 : nil)
        #expect(try output.relativeError(to: expected) < 1e-4)
    }
}

@Test func gpuRegionRejectsInvalidEdgesAndOversizedScoresBeforeCompilation() throws {
    let metal = try MetalExecutor()
    let invalid = TensorProgram.Step("y", .add, inputs: ["x"])
    #expect(!GPURegion.supports(invalid))
    let malformed: [TensorProgram.Step] = [
        invalid, .init("y", .multiply, inputs: ["x", "missing"]), .init("y", .bias("b"), inputs: ["x"]),
    ]
    for step in malformed {
        let region = TensorRegion(
            input: "x", output: "y", inputWidth: 8, outputWidth: 8,
            steps: [step], weights: ["b": try fixture(2, 8)], widths: ["x": 8, "y": 8])
        #expect(throws: AdaptiveError.self) { try GPURegion(region, rows: 2, metal: metal) }
    }
    let layout = try Attention(heads: 2, kvHeads: 2, width: 4)
    let large = TensorRegion(
        input: "x", output: "y", inputWidth: 8, outputWidth: 8,
        steps: [.init("y", .attention(layout, causal: true), inputs: ["x", "x", "x"])],
        weights: [:], widths: ["x": 8, "y": 8])
    #expect(throws: AdmissionFailure.self) { try GPURegion(large, rows: 8192, metal: metal) }
}
