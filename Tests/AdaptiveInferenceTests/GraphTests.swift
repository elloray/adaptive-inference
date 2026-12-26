import Foundation
import CoreAI
import Testing
@testable import AdaptiveInference

@Test func graphEdgesCostAndState() throws {
    let source = try TensorShape([8, 7])
    let nodes: [Dataflow.Node] = [
        .init("input", .input(source)),
        .init("projection", .linear(channels: 5), inputs: ["input"], state: "session"),
        .init("activation", .activation, inputs: ["projection"], state: "session"),
    ]
    let graph = try Dataflow(nodes, outputs: ["activation"])
    #expect(graph.shapes["activation"]?.dimensions == [8, 5])
    #expect(try graph.peakBytes() == 8 * (7 + 5) * 4)
    #expect(throws: AdaptiveError.self) {
        try graph.cuts(for: ["input": .accelerate, "projection": .metal, "activation": .coreAI(.ane)])
    }
    #expect(throws: AdaptiveError.self) { try Dataflow(nodes.reversed(), outputs: ["activation"]) }
    let estimate = try RouteEstimate(
        graph: graph,
        stages: [
            "input": .init(device: .accelerate, ms: 1, mj: 3),
            "projection": .init(device: .metal, ms: 2, mj: 2, loadMS: 8, loadMJ: 10, scratch: 80),
            "activation": .init(device: .metal, ms: 3, mj: 5),
        ], uses: 2
    ) { _ in (1, 2, 64) }
    #expect(estimate.ms == 11 && estimate.mj == 17 && estimate.cuts.count == 1)
    #expect(estimate.peakBytes == 464)
    #expect(throws: AdaptiveError.self) { try TensorShape([-1, 4]).bytes() }
}

@Test func pureComputationIsLocal() async throws {
    let input = try fixture(4, 3)
    let w = try fixture(5, 3)
    let model = try TensorGraph(
        inputWidth: 3,
        steps: [
            .init("a", .projection("w"), inputs: ["input"]),
            .init("b", .projection("w"), inputs: ["input"]),
            .init("sum", .add, inputs: ["a", "b"]),
        ], weights: ["w": w], metal: try MetalExecutor())
    let first = try await Adaptive.load(model: model, goal: .energy).run(input)
    #expect(first.output.reused == 1 && !first.receipt.decision.calibrated)
    for route in model.resident {
        let other = try fixture(6, 3, seed: 23)
        let second = try await model.execute(other, route: route)
        let expected = try naive(other, w).map { $0 * 2 }
        #expect(try second.tensor.relativeError(to: expected) < 1e-5)
    }
}

@Test(.enabled(if: hasFixtures)) func transferableGraph() async throws {
    let asset = try Artifact.open(fixtures.appending(path: "classifier.aimodel"))
    let variant = try await TensorGraph.Variant(
        "core", asset: asset, preference: .cpu, entry: "classify",
        input: "x", output: "scores", rows: 8)
    let weights = try Matrix(rows: 5, columns: 7, (0..<35).map { Float($0) / 35 - 0.5 })
    let graph = try TensorGraph(
        inputWidth: 7,
        steps: [
            .init("hidden", .projection("w"), inputs: ["input"]),
            .init("scores", .silu, inputs: ["hidden"]),
        ],
        weights: ["w": weights], metal: try MetalExecutor(), variants: [variant])
    let input = try fixture(8, 7, seed: 721)
    let reference = try naive(input, weights).silu()
    for route in graph.resident {
        let result = try await graph.execute(input, route: route)
        #expect(try result.tensor.relativeError(to: reference) < 1e-5)
    }
    let set = try CalibrationSet(
        examples: [fixture(8, 7, seed: 51)], qualification: [fixture(8, 7, seed: 120)], sequenceDigest: "held")
    // This short test exercises the fit/reload API only. No timing is used as evidence.
    let plan = try await Calibrator.fit(graph, sets: [set], minimumMS: 0.2, warmupMS: 0.1, minimumWarmups: 1) {
        try $0.tensor.relativeError(to: $1.tensor) < 1e-5
    }
    let tmp = try folder()
    defer { try? FileManager.default.removeItem(at: tmp) }
    let path = tmp.appending(path: "plan.json")
    try plan.save(at: path)
    let old = try PlanIdentity(
        model: graph.identity.model, revision: "tensor-graph-v4", routes: graph.identity.routes,
        hardware: graph.identity.hardware)
    #expect(throws: AdaptiveError.self) { try Calibration.load(from: path, identity: old) }
    let loaded = try Calibration.load(from: path, identity: graph.identity)
    let online = try Adaptive.load(model: graph, goal: .energy, calibration: loaded)
    let item = try await online.run(input)
    #expect(item.receipt.decision.objective == .performance && !item.receipt.decision.calibrated)
    #expect(try item.output.tensor.relativeError(to: reference) < 1e-5)
    let wrong = try fixture(9, 7)
    let fixed = try Adaptive.load(model: graph, mode: .fixed("core"))
    await #expect(throws: AdaptiveError.self) { try await fixed.run(wrong) }
    let other = try await online.run(wrong)
    #expect(!other.receipt.decision.calibrated && other.receipt.decision.route == graph.baseline)
}

@Test(.enabled(if: hasFixtures)) func modelURLAndBindings() async throws {
    let path = fixtures.appending(path: "classifier.aimodel")
    let asset = try Artifact.open(path)
    let model = try await Adaptive.load(model: path, goal: .performance, options: .init(preference: .cpu))
    let x = try fixture(8, 7)
    let call = try FunctionInput("residual", ["x": NDArray(x.elements, [1, 8, 7])])
    let result = try await model.call(call)
    let values = try result.output.tensor("twice").values(Float.self)
    #expect(values == x.elements.map { $0 * 2 })
    let fn = try await BoundFunction(asset: asset, entry: "residual", preference: .cpu, gpu: MetalExecutor())
    for backing in BoundFunction.Storage.allCases {
        let y = try await fn.run(x.elements, storage: backing)
        #expect(y.values == values && y.logicalBytes == 8 * 7 * 8)
        print("Binding", backing.rawValue, y.hostStagingBytes, "logical", y.logicalBytes, "repack", y.repacked)
    }
    let profile = try await Profile.measure(
        transform: .init(asset: asset, entry: "residual", input: x.elements, reference: values),
        iterations: 2)
    #expect(profile.readings.count == 7)
    print("Probe results", profile.readings.map { ($0.name, $0.qualified, $0.failure) })
    #expect(profile.readings.prefix(3).allSatisfy { $0.qualified })
    let directory = try folder()
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appending(path: "probe.json")
    try profile.save(at: file)
    #expect(try Profile.load(from: file, graph: asset.digest).readings.count == 7)
    #expect(throws: AdaptiveError.self) { try Profile.load(from: file, graph: "other") }
}

@Test func crossesDevicesWithoutDroppingHistory() async throws {
    let spec = try Attention(heads: 4, kvHeads: 2, width: 3)
    let q = try fixture(21, 12), k = try fixture(21, 6, seed: 7), v = try fixture(21, 6, seed: 517)
    let target = try attentionReference(spec, q, k, v, prefix: 0)
    let gpu = try MetalExecutor()
    let bytes = 2 * 21 * 6 * 4
    let tiny = try MemoryBudget(bytes: bytes)
    let limited = try PortableKV(attention: spec, capacity: 21, layout: .tokenMajor, budget: tiny)
    await #expect(throws: AdmissionFailure.self) { try await limited.move(to: .gpu(gpu)) }
    #expect(tiny.reserved == bytes)
    for layout in [PortableKV.Layout.tokenMajor, .headMajor, .channelsFirst] {
        let pool = try MemoryBudget(bytes: 3 * bytes)
        let state = try PortableKV(attention: spec, capacity: 21, layout: layout, budget: pool)
        try await state.prefill(key: k.taking(0..<5), value: v.taking(0..<5))
        for t in 5..<21 {
            if [7, 11, 15, 20].contains(t) {
                let transfer = try await state.move(to: t == 7 || t == 15 ? .gpu(gpu) : .cpu)
                #expect(transfer.logicalBytes == bytes && transfer.position == t && transfer.elapsedMS > 0)
                #expect(pool.reserved == bytes)
            }
            let r = t..<(t + 1)
            let y = try await state.decode(query: q.taking(r), key: k.taking(r), value: v.taking(r))
            #expect(try y.relativeError(to: target.taking(r)) < 1e-5)
        }
        #expect(await state.position == 21)
        await state.reset()
        #expect(await state.position == 0)
    }
}
