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
        let expected = try layout.evaluate(
            query: naive(x, q), key: naive(x, k), value: naive(x, v), causalOffset: causal ? 0 : nil)
        for order in [ResidentTensor.Order.rows, .channels] {
            let program = try GPURegion(region, rows: x.rows, metal: metal, order: order)
            let output = try await program.run(x)
            #expect(try output.relativeError(to: expected) < 1e-4)
        }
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

@Test func mixedRegionsKeepActivationsUntilTheFinalReader() async throws {
    guard let metal = try? MetalExecutor(), HardwareProfile.current().neuralEngines > 0 else { return }
    let program = try TensorProgram(
        input: "features", inputWidth: 3,
        steps: [
            .init("p", .projection("w"), inputs: ["features"]),
            .init("s", .silu, inputs: ["p"]),
            .init("y", .normalize(.rmsNorm, gain: "g", bias: nil, epsilon: 0.00001), inputs: ["s"]),
        ], weights: ["w": fixture(4, 3, seed: 33), "g": Matrix(rows: 1, columns: 4, [1, 1, 1, 1])], output: "y")
    let graph = try TensorGraph(program: program, metal: metal)
    let mixed = program.generatedPaths(gpu: true, ane: true, limit: 12).filter { $0.blocks.count == 2 }
    #expect(Set(mixed.map { $0.blocks[0].target.rawValue }) == ["gpu", "ane"])
    #expect(mixed.contains { $0.blocks.allSatisfy { $0.order == .channels } })
    #expect(mixed.contains { $0.blocks.contains { $0.order == .rows } })
    #expect(Set(mixed.map(\.id)).count == mixed.count)
    for rows in [1, 7] {
        let input = try fixture(rows, 3)
        let baseline = try await graph.execute(input, route: "host").tensor
        for path in mixed {
            let item = try await graph.execute(input, route: path.id)
            #expect(try item.tensor.worstRowError(to: baseline) < 0.005)
            #expect(item.residency.uploadedBytes == rows * 3 * 4)
            #expect(item.residency.readbackBytes == rows * 4 * 4)
            #expect(item.residency.sharedHandoffs == 1)
            #expect(item.residency.crossBackendBytes == rows * 4 * 4)
            let aliases = rows == 1 || path.blocks[0].order == path.blocks[1].order
            let bytes = rows * 4 * 4
            let traffic = try #require(item.residency.handoffs)
            #expect(traffic.crossings == 1)
            #expect(traffic.directBytes + traffic.reorderedBytes + traffic.copiedBytes == bytes)
            #expect(item.residency.deviceLayoutBytes == (aliases ? 0 : bytes))
            if aliases { #expect(traffic.reorderedBytes == 0) }
            else { #expect(traffic.directBytes == 0) }
            if item.residency.fallbackCopyBytes == 0 && aliases { #expect(traffic.directBytes == bytes) }
        }
    }
}

@Test func forkReusesSharedViewsUntilRelease() throws {
    guard let metal = try? MetalExecutor() else { return }
    let input = try fixture(3, 5)
    var store = ActivationStore(input)
    let tensor = try store.device("input", .rows, metal: metal, consumer: .metal)
    store.store("producer", tensor, producer: .metal)
    let first = try store.device("producer", .channels, metal: metal, consumer: .coreMLNeuralEngine)
    let second = try store.device("producer", .channels, metal: metal, consumer: .coreMLNeuralEngine)
    #expect(first.buffer === second.buffer)
    #expect(try first.host() == input)
    #expect(store.traffic.deviceLayoutBytes == 60)
    #expect(store.traffic.handoffs?.reorderedBytes == 120)
    #expect(store.traffic.handoffs?.directBytes == 0)
    #expect(store.traffic.uploadedBytes == 60)
    #expect(store.traffic.readbackBytes == 0)
    #expect(try store.host("producer") == input)
    #expect(try store.host("producer") == input)
    #expect(store.traffic.readbackBytes == 60)
    store.release("producer")
    #expect(throws: AdaptiveError.self) { try store.host("producer") }
}

@Test func hostBackedAndFusedProjectionsReportDifferentActivationTransfers() async throws {
    let program = try TensorProgram(
        input: "x", inputWidth: 3,
        steps: [
            .init("a", .projection("w"), inputs: ["x"]),
            .init("b", .projection("v"), inputs: ["x"]),
            .init("out", .add, inputs: ["a", "b"]),
        ], weights: ["w": fixture(5, 3), "v": fixture(5, 3, seed: 33)], output: "out")
    let graph = try TensorGraph(program: program, metal: MetalExecutor())
    let x = try fixture(7, 3)
    let separate = try await graph.execute(x, route: "mps")
    let fused = try await graph.execute(x, route: "fused/mps")
    #expect(try fused.tensor.relativeError(to: separate.tensor) < 0.0001)
    #expect(separate.residency.uploadedBytes == 2 * 7 * 3 * 4)
    #expect(fused.residency.uploadedBytes == 7 * 3 * 4)
    #expect(separate.residency.readbackBytes == 2 * 7 * 5 * 4)
    #expect(fused.residency.readbackBytes == separate.residency.readbackBytes)
}

@Test func channelMajorGPUUsesTheSemanticAxesForGroupsAndBroadcasts() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let input = try fixture(5, 6, seed: 47)
    let program = try TensorProgram(
        input: "input", inputWidth: 6, steps: [
            .init("head", .normalize(.headRMSNorm, gain: "g", bias: nil, epsilon: 0.00001), inputs: ["input"]),
            .init("norm", .normalize(.layerNorm, gain: "scale", bias: "b", epsilon: 0.00001), inputs: ["head"]),
            .init("offset", .channel(.subtract, weight: "offset", left: true), inputs: ["norm"]),
            .init("mean", .mean, inputs: ["offset"]),
            .init("centered", .binary(.subtract), inputs: ["offset", "mean"]),
            .init("slice", .slice(start: 1, count: 3), inputs: ["centered"]),
            .init("joined", .concatenate, inputs: ["slice", "mean"]),
            .init("sum", .cumulativeSum(exclusive: false), inputs: ["joined"]),
            .init("y", .unary(.logSoftmax), inputs: ["sum"]),
        ],
        weights: [
            "g": fixture(1, 3), "scale": fixture(1, 6, seed: 50),
            "b": fixture(1, 6, seed: 51), "offset": fixture(1, 6, seed: 61),
        ],
        output: "y")
    let graph = try TensorGraph(program: program, metal: metal)
    let expected = try await graph.execute(input, route: "host").tensor
    let path = try #require(program.generatedPaths(gpu: true, ane: false, limit: 1).first)
    let block = try #require(path.blocks.first)
    #expect(block.region.steps.count == program.steps.count)
    let gpu = try GPURegion(block.region, rows: input.rows, metal: metal, order: .channels)
    let output = try await gpu.run(input)
    #expect(try output.relativeError(to: expected) < 1e-4)
}

@Test func sameLayoutCrossesExecutorsWhileFallbackAndHostPackingStayVisible() throws {
    guard let metal = try? MetalExecutor() else { return }
    let input = try fixture(3, 5)
    var store = ActivationStore(input)
    let a = try store.device("input", .channels, metal: metal, consumer: .metal)
    #expect(try a.host() == input)
    store.store("gpu", a, producer: .metal)
    let b = try store.device("gpu", .channels, metal: metal, consumer: .coreMLNeuralEngine)
    #expect(a.buffer === b.buffer)
    #expect(store.traffic.handoffs?.directBytes == 60)
    store.store("ane", b, copied: true, producer: .coreMLNeuralEngine)
    _ = try store.device("ane", .channels, metal: metal, consumer: .metal)
    #expect(store.traffic.handoffs?.copiedBytes == 60)
    #expect(store.traffic.crossBackendBytes == 120)
    #expect(store.traffic.deviceLayoutBytes == 0)
    #expect(try store.host("ane") == input)
    #expect(store.traffic.hostLayoutBytes == 120)
    store.store("ane", input)
    #expect(try store.host("ane") == input)
    #expect(store.traffic.readbackBytes == 60)
}

@Test func structuralHandoffsCountFencesAndMaterializationsIndependently() {
    var shared = ColdViews()
    shared.store("v", .channels, backend: .metal)
    shared.access("v", as: .channels, bytes: 60, rows: 3, backend: .coreMLNeuralEngine)
    #expect(shared.direct == 60 && shared.boundary == 0 && shared.commands == 0)
    var swapped = ColdViews()
    swapped.store("v", .rows, backend: .metal)
    for _ in 0..<2 {
        swapped.access("v", as: .channels, bytes: 60, rows: 3, backend: .coreMLNeuralEngine)
    }
    #expect(swapped.commands == 1 && swapped.layout == 60 && swapped.reordered == 120)
    var bill = ColdCosts.Bill(route: "probe", execution: .mixed)
    bill.switches = 1
    bill.account(shared)
    #expect(bill.switchCost > 0 && bill.directHandoff == 60)
    bill.account(swapped, runs: 3)
    #expect(bill.layoutSubmissions == 3 && bill.layout == 180)
    swapped.store("one", .channels, backend: .coreMLNeuralEngine)
    swapped.access("one", as: .rows, bytes: 60, rows: 1, backend: .metal)
    #expect(swapped.direct == 60 && swapped.commands == 1)
}
