import Testing
@testable import AdaptiveInference

@Test func pairedDominanceCanResolveAMarginalWin() throws {
    // No single axis crosses 3%, but the gain recurs on both axes throughout.
    let a = records("a", [100, 104, 96], [1000, 980, 1020])
    let b = records("b", [98, 102, 94], [980, 960, 1000])
    let plan = try table(a, b)
    for feedback in [false, true] {
        var policy = try Scheduler(
            identity: plan.identity, baseline: "a", calibration: plan, adaptive: feedback)
        for goal in Goal.allCases {
            let item = try policy.choose(forward, goal: goal, resources: simulated(plan.identity.hardware))
            #expect(item.route == "b" && item.objective == goal && item.calibrated)
            #expect(item.estimatedMS == 98 && item.estimatedMJ == 980)
            if goal != .balanced { #expect(item.reason.contains("every matched round")) }
        }
    }
}

@Test func pairedDominanceNeedsIndependentCompleteEvidence() throws {
    let a = records("a", [100, 100, 100], [100, 100, 100])
    for b in [
        records("b", [98, 98, 101], [98, 98, 98]),
        records("b", [98, 98, 98], [98, 98, 101]),
        records("b", [98, 98, 98], [98, 98, 100]),
        records("b", [99, 99, 99], [99, 99, 99]),
        records("b", [98, 98, 98]),
        records("b", [98, 98, 98], [98, 98, 98], sequence: "other"),
        records("b", [98, 98, 98], [98, 98, 98], correct: false),
        (0..<3).map {
            .init(
                "b", request: forward, round: $0, sequence: "s\($0)", ms: 98, mj: 98,
                samples: $0 == 2 ? 9 : 10, correct: true)
        },
    ] {
        let plan = try table(a, b)
        var policy = try controller(plan)
        for goal in [Goal.performance, .energy] {
            let item = try policy.choose(forward, goal: goal, resources: simulated(plan.identity.hardware))
            #expect(item.route == "a")
        }
    }
}

@Test func coldSetupAndLiveResourcesApplyBeforeComparingBothAxes() throws {
    let ref = records("a", [100, 100, 100], [100, 100, 100])
    let alternative = (0..<3).map {
        RequestMeasurement(
            "b", request: forward, round: $0, sequence: "s\($0)", ms: 98, mj: 98,
            samples: 12, correct: true, loadMS: 1, loadMJ: 5)
    }
    let plan = try table(ref, alternative)
    let available = simulated(plan.identity.hardware)
    for goal in [Goal.performance, .energy] {
        var policy = try controller(plan)
        #expect(try policy.choose(forward, goal: goal, resources: available).route == "a")
        #expect(try policy.choose(forward, goal: goal, resources: available, expectedUses: 20).route == "b")
        #expect(try policy.choose(forward, goal: goal, resources: available, allowed: ["a"]).route == "a")
        #expect(try policy.choose(forward, goal: goal, resources: available, resident: ["b"]).route == "b")
        policy.exclude("b")
        #expect(try policy.choose(forward, goal: goal, resources: available, resident: ["b"]).route == "a")
    }
}

private struct ScreenedWorkload: Workload {
    let identity: PlanIdentity
    let baseline = "a"
    var resident: Set<String> { Set(identity.routes.map(\.id)) }
    func classify(_ input: Int) -> RequestClass { forward }
    func execute(_ input: Int, route: String) async throws -> Int { input }
}

@Test func onlyQualifiedRoutesOccupyTimingPositions() async throws {
    let ids = ["a", "skipped", "b", "c", "skipped2", "d", "e", "f"]
    let routes = ids.map { Route($0, stages: [.init("f", on: .accelerate)]) }
    let model = try ScreenedWorkload(identity: PlanIdentity(model: "rotation", revision: "1", routes: routes))
    let inputs = try CalibrationSet(examples: [1], qualification: [2], sequenceDigest: "pair")
    let plan = try await Calibrator.fit(
        model, sets: [inputs], minimumMS: 0.1, warmupMS: 0.1, minimumWarmups: 1,
        screen: { _ in ["skipped": "shape", "skipped2": "shape"] }
    ) { $0 == $1 }
    #expect(plan.observations.count == 18)
    #expect(plan.observations.map(\.route) == Array("abcdefcdefabefabcd").map(String.init))
}
