import Foundation
import Metal
import Testing
@testable import AdaptiveInference

/// Give each projection an independent layout. Exercise a non-divisible
/// head width, a tile longer than the ring and single-token wraparound.
@Test func stridedAttentionPreservesPrivateHistoryAcrossTileBoundaries() throws {
    guard let metal = try? MetalExecutor() else { return }
    let g = try Attention(heads: 4, kvHeads: 2, width: 7)
    let op = TensorProgram.Step.Kernel.attention(g, causal: true, window: 4)
    let program = try TensorProgram(
        input: "x", inputWidth: g.queryWidth,
        steps: [
            .init("k", .projection("w"), inputs: ["x"]),
            .init("y", op, inputs: ["x", "k", "k"]),
        ], weights: ["w": fixture(g.kvWidth, g.queryWidth)], output: "y")
    let kernels = try MetalSequence(metal, program: program)
    let slot = try #require(program.stateSchema?.slots.first { $0.kind == .keyValue })
    let q = try fixture(13, g.queryWidth, seed: 77)
    let k = try fixture(13, g.kvWidth, seed: 78)
    let v = try fixture(13, g.kvWidth, seed: 79)
    let truth = try g.evaluate(query: q, key: k, value: v, causalOffset: 0, window: 4)
    for combination in 0..<16 {
        let state = try #require(try kernels.allocate(slot, capacity: 13))
        func order(_ i: Int) -> ResidentTensor.Order {
            combination & (1 << i) == 0 ? .rows : .channels
        }
        for range in [0..<6, 6..<9, 9..<10, 10..<12, 12..<13] {
            let input = try [q, k, v].enumerated().map { index, matrix in
                try ResidentTensor(matrix.taking(range), order: order(index), metal: metal)
            }
            let batch = try SequenceBatch(metal)
            let result = try kernels.apply(
                op, inputs: input, state: state, start: range.lowerBound, capacity: 13,
                batch: batch, outputOrder: order(3))
            try batch.finish()
            #expect(result.order == order(3))
            #expect(try result.host().worstRowError(to: truth.taking(range)) < 0.0001)
        }
    }
}

private func sequenceBoundary() throws -> TensorProgram {
    let g = try Attention(heads: 2, kvHeads: 1, width: 4)
    return try TensorProgram(
        input: "x", inputWidth: 8,
        steps: [
            .init("q", .projection("q"), inputs: ["x"]),
            .init("k", .projection("k"), inputs: ["x"]),
            .init("v", .projection("v"), inputs: ["x"]),
            .init("a", .attention(g, causal: true, window: 3), inputs: ["q", "k", "v"]),
            .init("y", .projection("o"), inputs: ["a"]),
        ], weights: [
            "q": fixture(8, 8, seed: 12), "k": fixture(4, 8, seed: 13),
            "v": fixture(4, 8, seed: 14), "o": fixture(8, 8, seed: 15),
        ], output: "y")
}

@Test func layoutNegotiationUsesProducerEdgesAndChargesRepeatedKVReads() throws {
    let program = try sequenceBoundary()
    let path = program.streamingPath(on: .coreMLNeuralEngine)
    let views = SequenceLayout(program: program, path: path)
    let step = try #require(program.steps.first { $0.name == "a" })
    for name in step.inputs { #expect(views.input(name, to: step.kernel) == .channels) }
    #expect(views.output("a") == .channels)
    #expect(views.input("q", to: .relu) == .rows)
    let bytes = try program.analyze(rows: 1).bytes
    #expect(views.stridedBytes(step, rows: 1, bytesPerRow: bytes) == 0)
    #expect(views.stridedBytes(step, rows: 8, bytesPerRow: bytes) > Double(8 * 4 * (8 + 4 + 4 + 8)))
    #expect(SequenceLayout(program: program, path: .empty).isEmpty)
    #expect(SequenceLayout(program: program, path: program.streamingPath(on: .metal)).isEmpty)
}

@Test func sharedKVEdgesNeedNoExplicitTransposeAcrossPrefillAndDecode() async throws {
    guard let metal = try? MetalExecutor(), HardwareProfile.current().neuralEngines > 0 else { return }
    let program = try sequenceBoundary()
    let schema = try #require(program.stateSchema)
    let compiler = try StreamCompiler(
        program: program, schema: schema, maxRows: 32, budget: MemoryBudget(bytes: 1 << 20),
        metal: metal, allowANE: true, chunkLimit: 4)
    let x = try fixture(12, 8, seed: 62)
    let expected = try await TensorGraph(program: program).execute(x, route: "host").tensor
    let key = RequestClass("sequence", shape: [9, 8], expectedSteps: 3)
    for id in ["sequence/ane+metal", "sequence/ane+metal-strided", "sequence/prefill-ane+metal-strided"] {
        let bound = try await compiler.bind(key, route: id, capacity: 12, resources: .current())
        let result = try await bound.runReporting(x.taking(0..<9), continuation: x.taking(9..<12))
        #expect(try result.output.worstRowError(to: expected) < 0.005)
        #expect(result.residency.crossBackendBytes > 0)
        if id.hasSuffix("-strided") {
            #expect(result.residency.deviceLayoutBytes == 0)
            #expect(result.residency.handoffs?.reorderedBytes == 0)
        } else {
            #expect(result.residency.deviceLayoutBytes > 0)
        }
    }
}

@Test func stridedRowOperatorsPreserveAbsolutePositionsAndHistory() throws {
    guard let metal = try? MetalExecutor() else { return }
    let conv = try TemporalConvolution(taps: 3, dilation: 2, groups: 2)
    let table = try RotaryTable(headWidth: 8, rotatedWidth: 4, cosine: "c", sine: "s", interleaved: true)
    let program = try TensorProgram(
        input: "x", inputWidth: 8,
        steps: [
            .init("z", .convolution(conv, weight: "f"), inputs: ["x"]),
            .init("r", .rotary(width: 4, theta: 10000), inputs: ["z"]),
            .init("t", .rotaryTable(table), inputs: ["r"]),
            .init("b", .channel(.subtract, weight: "d", left: true), inputs: ["t"]),
            .init("a", .binary(.add), inputs: ["b", "x"]),
            .init("out", .cumulativeSum(exclusive: true), inputs: ["a"]),
        ], weights: [
            "f": fixture(8, 12, seed: 33), "d": fixture(1, 8, seed: 34),
            "c": fixture(11, 2, seed: 35), "s": fixture(11, 2, seed: 36),
        ], output: "out")
    let x = try fixture(11, 8, seed: 94)
    let schema = try #require(program.stateSchema)
    let kernels = try MetalSequence(metal, program: program)
    var state = [String: any MTLBuffer]()
    for slot in schema.slots { state[slot.node] = try kernels.allocate(slot, capacity: 11) }
    var control = ["input": x]
    for step in program.steps {
        let args = try step.inputs.map { try #require(control[$0]) }
        control[step.name] = try step.kernel.evaluate(args, weights: program.weights)
    }
    for range in [0..<6, 6..<10, 10..<11] {
        let batch = try SequenceBatch(metal)
        var values = ["input": try ResidentTensor(x.taking(range), order: .channels, metal: metal)]
        for step in program.steps {
            let args = try step.inputs.map { try #require(values[$0]) }
            values[step.name] = try kernels.apply(
                step.kernel, inputs: args, state: state[step.name], start: range.lowerBound,
                capacity: 11, batch: batch, outputOrder: .channels)
        }
        try batch.finish()
        for step in program.steps {
            let expected = try #require(control[step.name]).taking(range)
            let result = try #require(values[step.name]).host()
            #expect(try result.relativeError(to: expected) < 0.0001)
        }
    }
}
