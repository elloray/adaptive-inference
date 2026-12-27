import Testing
@testable import AdaptiveInference

@Test func indivisibleValuesAndStateConstrainFutureChoices() throws {
    let graph = try Dataflow(
        [
            .init("x", .input(TensorShape([1, 2]))),
            .init("a", .activation, inputs: ["x"], state: "session", mayTransfer: false),
            .init("b", .activation, inputs: ["a"]),
            .init("c", .activation, inputs: ["b"]),
            .init("d", .activation, inputs: ["c"], state: "session"),
        ], outputs: ["d"])
    var menus: [String: [Backend]] = [
        "x": [.accelerate], "a": [.accelerate, .metal], "b": [.metal, .accelerate],
        "c": [.accelerate, .metal, .coreAI(.ane)], "d": [.metal],
    ]
    let paths = try graph.placements(on: menus)
    #expect(paths.count == 3)
    for path in paths {
        #expect(path["a"] == .metal && path["b"] == .metal && path["d"] == .metal)
        _ = try graph.cuts(for: path)
    }
    #expect(try graph.placements(on: menus, limit: 1) == Array(paths.prefix(1)))
    menus["b"] = [.accelerate]
    #expect(throws: AdaptiveError.self) { try graph.placements(on: menus) }
}

@Test func boundedSearchCanMoveAnInteriorBranch() throws {
    let graph = try Dataflow(
        [
            .init("x", .input(TensorShape([-1, 2]))),
            .init("a", .linear(channels: 2), inputs: ["x"]),
            .init("b", .linear(channels: 32), inputs: ["a"]),
            .init("c", .linear(channels: 1), inputs: ["x"]),
            .init("d", .linear(channels: 1), inputs: ["b"]),
            .init("out", .residual, inputs: ["c", "d"]),
        ], outputs: ["out"])
    let menus: [String: [Backend]] = Dictionary(
        uniqueKeysWithValues: graph.nodes.map { node -> (String, [Backend]) in
            if case .linear = node.operation { return (node.name, [.accelerate, .metal]) }
            return (node.name, [.accelerate])
        })
    let request = ["x": [3, 2]]
    let small = try graph.placements(on: menus, limit: 6, shapes: request)
    #expect(try graph.placements(on: menus, limit: 6, shapes: request) == small)
    #expect(small.count == 6)
    #expect(small.contains { $0.filter { $0.value == .metal }.map(\.key) == ["b"] })
    #expect(small.contains { $0["a"] == .metal && $0["b"] == .metal && $0["c"] == .accelerate && $0["d"] == .metal })
    let all = try graph.placements(on: menus, limit: 16, shapes: request)
    #expect(all.count == 16 && Set(all).count == 16)
}

@Test func measuredCostsAccountForSetupResidencyAndDirectionalTransfers() throws {
    let graph = try Dataflow(
        [
            .init("x", .input(TensorShape([-1, 2]))),
            .init("p", .linear(channels: 4), inputs: ["x"]),
            .init("out", .residual, inputs: ["p", "p"]),
        ], outputs: ["out"])
    let request = ["x": [2, 2]]
    let paths = try graph.placements(
        on: ["x": [.accelerate], "p": [.accelerate, .metal], "out": [.accelerate]], shapes: request)
    // Synthetic cost fixtures exercise arithmetic only.
    let costs: [String: [RouteEstimate.Stage]] = [
        "x": [.init(device: .accelerate, ms: 0, mj: 0)],
        "p": [
            .init(device: .accelerate, ms: 9, mj: 3),
            .init(device: .metal, ms: 1, mj: 6, loadMS: 8, loadMJ: 4, scratch: 32),
        ],
        "out": [.init(device: .accelerate, ms: 1, mj: 1)],
    ]
    func rank(
        _ goal: Goal, uses: Int = 1, resident: Bool = false,
        energy: Bool = true, available: Int = .max, returnPath: Bool = true
    ) throws -> Dataflow.Ranking {
        try graph.rank(
            paths, costs: costs, goal: goal, uses: uses,
            resident: resident ? ["p"] : [], shapes: request, available: available
        ) { _, source, target, bytes in
            if source == .accelerate && target == .metal && bytes == 16 { return (1, 1, 8) }
            if returnPath && source == .metal && target == .accelerate && bytes == 32 {
                return (2, energy ? 1 : nil, 8)
            }
            return nil
        }
    }
    #expect(try rank(.performance).candidates.first?.index == 0)
    let reused = try rank(.performance, uses: 4)
    let best = try #require(reused.candidates.first)
    #expect(best.index == 1)
    let e = best.estimate
    #expect(e.executionMS == 2 && e.transferMS == 3 && e.amortizedLoadMS == 2)
    #expect(e.ms == 7 && e.mj == 10 && e.cuts.count == 2 && e.boundaryBytes == 48)
    #expect(e.peakBytes == 80)
    #expect(try rank(.performance, resident: true).candidates.first?.estimate.ms == 5)
    #expect(try rank(.energy, resident: true).candidates.first?.index == 0)
    #expect(try rank(.balanced, resident: true).candidates.first?.index == 0)
    let fallback = try rank(.energy, resident: true, energy: false)
    #expect(fallback.objective == .performance && fallback.candidates.first?.index == 1)
    #expect(try rank(.performance, available: 79).excluded[1] != nil)
    #expect(try rank(.performance, returnPath: false).excluded[1] != nil)
    struct Offline: Error {}
    let skipped = try graph.rank(paths, costs: costs, goal: .performance, shapes: request) {
        _, _, _, _ in throw Offline()
    }
    #expect(skipped.candidates.map(\.index) == [0] && skipped.excluded[1] != nil)
    #expect(throws: CancellationError.self) {
        try graph.rank(paths, costs: costs, goal: .performance, shapes: request) {
            _, _, _, _ in throw CancellationError()
        }
    }
}

@Test func unorderedExecutionKeepsStableRoutesAndValidatesDiscardedWeights() async throws {
    let steps: [TensorGraph.Step] = [
        .init("last", .projection("w"), inputs: ["b"]),
        .init("b", .projection("w"), inputs: ["a"]),
        .init("a", .projection("w"), inputs: ["input"]),
        .init("unused", .silu, inputs: ["a"]),
    ]
    let w = try Matrix(rows: 2, columns: 2, [1, 0, 0, 1])
    let gpu = try MetalExecutor()
    let graph = try TensorGraph(inputWidth: 2, steps: steps, weights: ["w": w], metal: gpu, output: "last")
    let other = try TensorGraph(
        inputWidth: 2, steps: steps.reversed(), weights: ["w": w], metal: gpu, output: "last")
    #expect(graph.identity == other.identity)
    #expect(graph.graph.nodes.map(\.name) == ["input", "a", "b", "last"])
    #expect(graph.resident.isSuperset(of: ["split-1", "split-0-2", "prefix-1", "suffix-1"]))
    let x = try Matrix(rows: 1, columns: 2, [1, 2])
    let value = try await graph.execute(x, route: "split-1")
    #expect(value.tensor == x && value.boundaries == 2)
    let bad = steps + [.init("dead", .projection("bad"), inputs: ["unused"])]
    #expect(throws: AdaptiveError.self) {
        try TensorGraph(inputWidth: 2, steps: bad, weights: ["w": w, "bad": fixture(3, 1)], output: "last")
    }
    await #expect(throws: AdmissionFailure.self) {
        try await graph.admit(graph.classify(x), route: "host", resources: .init(available: 15))
    }
}

private struct ScreenedWorkload: Workload {
    let identity: PlanIdentity
    let baseline = "a"
    let resident: Set<String> = ["a", "b"]
    let selection: Set<String>
    func classify(_ input: Int) -> RequestClass { forward }
    func execute(_ input: Int, route: String) async throws -> Int { input }
    func calibrationRoutes(_ input: Int, candidates: Set<String>) async throws -> Set<String> {
        try require(input == 1, "qualification input leaked into profiling")
        return selection
    }
}

@Test func timingScreenCannotPromoteOrDisplaceTheReference() async throws {
    let samples = try CalibrationSet(examples: [1], qualification: [2], sequenceDigest: "opaque")
    func fit(_ selection: Set<String>, power: Calibrator.Meter? = nil) async throws -> Calibration {
        let model = try ScreenedWorkload(identity: mockIdentity(), selection: selection)
        return try await Calibrator.fit(
            model, sets: [samples], minimumMS: 0.1, warmupMS: 0.1, minimumWarmups: 1, power: power
        ) { $0 == $1 }
    }
    let screened = try await fit(["a"])
    #expect(screened.qualified == ["a"] && screened.failures.isEmpty)
    #expect(screened.rejections?.first?.reason == Calibrator.deferred)
    let metered = try await fit(["a"], power: { _ in nil })
    #expect(metered.qualified == ["a", "b"] && metered.rejections == nil)
    await #expect(throws: AdaptiveError.self) { try await fit(["b"]) }
    await #expect(throws: AdaptiveError.self) { try await fit(["a", "b", "c"]) }
}

@Test func stageScreenDefersOnlySeparatedAlternatives() throws {
    let graph = try Dataflow(
        [
            .init("input", .input(TensorShape([-1, 2]))),
            .init("a", .linear(channels: 2), inputs: ["input"]),
            .init("b", .linear(channels: 2), inputs: ["a"]),
            .init("c", .linear(channels: 2), inputs: ["b"]),
        ], outputs: ["c"])
    let routes = ["a", "b", "c"].map { name in
        Route(name, stages: graph.nodes.map { .init($0.name, on: $0.name == name ? .metal : .accelerate) })
    }
    var samples: [String: [Backend: [Double]]] = [
        "a": [.accelerate: [10, 10, 10], .metal: [1, 1, 2]],
        "b": [.accelerate: [10, 10, 10], .metal: [2, 4, 5]],
        "c": [.accelerate: [10, 10, 10], .metal: [7, 8, 8]],
    ]
    let shortlist = try TensorGraph.shortlist(graph, routes: routes, samples: samples, shape: [3, 2], budget: 1)
    #expect(shortlist == ["a", "b"])
    samples["c"]?[.metal] = nil
    let fallback = try TensorGraph.shortlist(graph, routes: routes, samples: samples, shape: [3, 2], budget: 1)
    #expect(fallback == ["a", "b", "c"])
}
