import Testing
@testable import AdaptiveInference

/// Route IDs carry no device information. The two host implementations differ
/// only in their algorithm. One layout change is within measurement noise.
private struct AlternatingShapes: Workload {
    let identity: PlanIdentity
    let baseline = "r0"
    let resident: Set<String> = ["r0", "r1", "r2"]
    let calibration: Calibration
    static let small = RequestClass("features", shape: [4])
    static let large = RequestClass("features", shape: [16])

    init(alternative: [Double] = [8.8, 8.5, 8.7], role: String = "transform") throws {
        let routes: [Route] = [
            .init("r0", stages: [.init("transform", on: .accelerate, variant: "plain")]),
            .init("r1", stages: [.init("transform", on: .accelerate, variant: "fused")]),
            .init("r2", stages: [.init(role, on: .metal, variant: "tiled")]),
        ]
        let id = try PlanIdentity(model: "variable", revision: "2", routes: routes)
        var rows = [RequestMeasurement]()
        for request in [Self.small, Self.large] {
            for (index, route) in routes.enumerated() {
                let ms =
                    request == Self.small
                    ? [[5.0, 5, 5], [6.0, 6, 6], [9.0, 9, 9]][index]
                    : [[11.0, 11, 11], [9.0, 9, 9], alternative][index]
                for round in ms.indices {
                    rows.append(
                        .init(
                            route.id, request: request, round: round, sequence: "s\(round)",
                            ms: ms[round], mj: ms[round] * 2, samples: 20, correct: true))
                }
            }
        }
        identity = id
        calibration = try Calibration(identity: id, observations: rows, rounds: 3, baseline: "r0")
    }
    func classify(_ input: Int) throws -> RequestClass { input == 4 || input == -4 ? Self.small : Self.large }
    func execute(_ input: Int, route: String) async throws -> String {
        if input < 0 { throw AdaptiveError("after submission") }
        return route
    }
    func controller() throws -> Scheduler {
        try Scheduler(identity: identity, baseline: baseline, calibration: calibration)
    }
}

@Test func requireEvidenceForMovingBetweenShapes() async throws {
    let a = try AlternatingShapes()
    for goal in Goal.allCases {
        let live = try Adaptive.load(model: a, goal: goal, calibration: a.calibration)
        #expect(try await live.run(4).output == "r0")
        let item = try await live.run(16)
        // In the closest round, 8.8/9 improves each axis by only 2.2%,
        // but the product improves by 4.4% and clears the margin.
        let expected = goal == .balanced ? "r2" : "r1"
        #expect(item.output == expected)
        if goal != .balanced {
            #expect(item.receipt.decision.reason == "retained placement across request classes")
        }
        #expect(try await live.run(16).output == expected)
        let fixedPlan = try Adaptive.load(model: a, goal: goal, mode: .frozen, calibration: a.calibration)
        #expect(try await fixedPlan.run(4).output == "r0")
        #expect(try await fixedPlan.run(16).output == "r2")
    }
    let fresh = try Adaptive.load(model: a, goal: .energy, calibration: a.calibration)
    await #expect(throws: AdaptiveError.self) { _ = try await fresh.run(-4) }
    #expect(try await fresh.run(16).output == "r2")
    let override = try Adaptive.load(model: a, goal: .energy, calibration: a.calibration)
    _ = try await override.run(4)
    #expect(try await override.run(16, goal: .performance).output == "r2")
}

@Test func completionCannotOverrideAdmissionOrStrongEvidence() throws {
    func select(
        _ example: AlternatingShapes, served: Bool = true, candidates: Set<String>? = nil,
        loaded: Set<String>? = nil
    ) throws -> String {
        var controller = try example.controller()
        let first = try controller.choose(
            AlternatingShapes.small, goal: .performance, resident: example.resident)
        if served { controller.recordCompletion(first, for: AlternatingShapes.small) }
        return try controller.choose(
            AlternatingShapes.large, goal: .performance, resident: loaded ?? example.resident,
            allowed: candidates
        ).route
    }
    let model = try AlternatingShapes()
    #expect(try select(model) == "r1")
    #expect(try select(model, served: false) == "r2")
    #expect(try select(model, candidates: ["r0", "r2"]) == "r2")
    #expect(try select(model, loaded: ["r2"]) == "r2")
    #expect(try select(AlternatingShapes(alternative: [7.0, 7.5, 7])) == "r2")
    #expect(try select(AlternatingShapes(role: "unrelated")) == "r2")
}

@Test func sustainedRegressionSupersedesPlacementReuse() throws {
    let model = try AlternatingShapes()
    var engine = try model.controller()
    let a = try engine.choose(AlternatingShapes.small, goal: .performance, resident: model.resident)
    engine.recordCompletion(a, for: AlternatingShapes.small)
    for _ in 0..<3 {
        let b = try engine.choose(AlternatingShapes.large, goal: .performance, resident: model.resident)
        #expect(b.route == "r1")
        engine.recordCompletion(b, for: AlternatingShapes.large)
        engine.observe(b, for: AlternatingShapes.large, ms: 20)
    }
    let moved = try engine.choose(AlternatingShapes.large, goal: .performance, resident: model.resident)
    #expect(moved.switched && moved.route == "r2")
}
