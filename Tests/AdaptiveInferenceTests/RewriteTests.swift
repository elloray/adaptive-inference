import Testing
@testable import AdaptiveInference

/// Channel counts deliberately differ. Only the single shared input and
/// dependency order determine whether a group can be formed.
private func editable(
    metal: MetalExecutor? = nil, limit: Int = 1 << 26, placements: Int = 16
) throws -> (TensorGraph, Attention, [String: Matrix]) {
    let a = try Attention(heads: 4, kvHeads: 2, width: 1)
    let w = try [
        "one": fixture(4, 3, seed: 12), "two": fixture(2, 3, seed: 19),
        "three": fixture(2, 3, seed: 22),
    ]
    let model = try TensorGraph(
        inputWidth: 3,
        steps: [
            .init("left", .projection("one"), inputs: ["input"]),
            .init("center", .projection("two"), inputs: ["input"]),
            .init("right", .projection("three"), inputs: ["input"]),
            .init("context", .attention(a, causal: true), inputs: ["left", "center", "right"]),
            .init("output", .add, inputs: ["context", "left"]),
        ], weights: w, metal: metal, maxPlacements: placements, maxScoreElements: limit)
    return (model, a, w)
}

@Test func inferredRewritesMatchIndependentReference() async throws {
    let (model, a, w) = try editable(metal: MetalExecutor())
    let x = try fixture(513, 3, seed: 65)
    let left = try naive(x, w["one"]!)
    let target = try attentionReference(a, left, naive(x, w["two"]!), naive(x, w["three"]!), prefix: 0)
        .combine(left, +)
    let request = try model.classify(x)
    let routes = await model.available(for: request)
    let required: Set<String> = [
        "host", "channels", "fused", "fused/mps", "mps", "attention/heads",
        "attention/batched", "attention/pairs", "attention/tile256", "attention/tile512",
    ]
    #expect(required.isSubset(of: routes))
    for name in routes.sorted() {
        let handle = try Adaptive.load(model: model, mode: .fixed(name))
        let actual = try await handle.run(x)
        #expect(try actual.output.tensor.relativeError(to: target) < 1e-5)
        #expect(actual.output.fusedGroups == (name.hasPrefix("fused") ? 1 : 0))
    }
    let short = await model.available(for: try model.classify(try x.taking(0..<8)))
    #expect(!short.contains("attention/heads") && !short.contains("attention/tile256"))
    #expect(short.contains("attention/pairs") && short.contains("attention/batched"))
    let middle = await model.available(for: try model.classify(try x.taking(0..<257)))
    #expect(!middle.contains("attention/tile512") && middle.contains("attention/tile256"))
}

@Test func pruneScratchBeforeExecution() async throws {
    let input = try fixture(37, 3, seed: 7)
    let (bounded, _, _) = try editable(limit: 37 * 3)
    let (ordinary, _, _) = try editable()
    let (compact, _, _) = try editable(placements: 1)
    let req = try bounded.classify(input)
    #expect(bounded.identity != ordinary.identity)
    #expect(compact.resident == ["host"])
    let permitted = await bounded.available(for: req)
    #expect(permitted == ["host", "channels", "fused"])
    let x = try await Adaptive.load(model: bounded).run(input)
    let y = try await Adaptive.load(model: ordinary).run(input)
    #expect(x.output.tensor == y.output.tensor)
    let forced = try Adaptive.load(model: bounded, mode: .fixed("attention/batched"))
    await #expect(throws: AdaptiveError.self) { try await forced.run(input) }
    await #expect(throws: AdmissionFailure.self) {
        try await bounded.admit(req, route: "host", resources: Resources(available: 37 * 3 * 4 - 1))
    }
    await #expect(throws: AdmissionFailure.self) {
        try await bounded.admit(req, route: "fused", resources: Resources(available: 37 * 3 * 4))
    }
    let impossible = await bounded.available(for: RequestClass("forward", shape: [Int.max, 3]))
    #expect(impossible.isEmpty)
    let noAttention = try TensorGraph(
        inputWidth: 3,
        steps: [
            .init("first", .projection("a"), inputs: ["input"]),
            .init("second", .projection("b"), inputs: ["input"]),
            .init("residual", .add, inputs: ["first", "second"]),
            .init("tail", .add, inputs: ["residual", "input"]),
        ], weights: ["a": fixture(3, 3, seed: 71), "b": fixture(3, 3, seed: 89)])
    let fused = try await noAttention.execute(input, route: "fused")
    let plain = try await noAttention.execute(input, route: "host")
    #expect(fused.fusedGroups == 1)
    #expect(try fused.tensor.relativeError(to: plain.tensor) < 1e-6)
}

@Test func automaticGraphRewritesRequireQualification() async throws {
    let (model, _, _) = try editable()
    let set = try CalibrationSet(
        examples: [fixture(17, 3, seed: 26)],
        qualification: [fixture(17, 3, seed: 27)], sequenceDigest: "editable")
    let plan = try await Calibrator.fit(
        model, sets: [set], minimumMS: 0.1,
        warmupMS: 0.1, minimumWarmups: 1
    ) {
        try $0.tensor.relativeError(to: $1.tensor) < 1e-5
    }
    #expect(plan.qualified == ["host", "channels", "fused", "attention/batched", "attention/pairs"])
    let engine = try Adaptive.load(model: model, calibration: plan)
    let checked = try await engine.run(fixture(17, 3, seed: 171))
    #expect(checked.receipt.decision.calibrated)
    let unseen = try await engine.run(fixture(19, 3, seed: 172))
    #expect(unseen.receipt.decision.route == model.baseline && !unseen.receipt.decision.calibrated)
}
