import Foundation
import Testing
@testable import AdaptiveInference

/// Synthetic observations exercise decision semantics only. None of the
/// execution names encode a device, length or operator type.
private struct Branches: Workload {
    let identity: PlanIdentity
    let calibration: Calibration
    let baseline = "reference"
    let rejected: String?
    var resident: Set<String> { Set(identity.routes.map(\.id)) }
    var graphExecutions: [String: GraphExecution] { GraphExecution.functions(identity.routes) }

    init(
        direct: [Double] = [8, 8, 8], split: [Double] = [7.95, 7.95, 7.95],
        staged: [Double]? = nil, directEnergy: [Double]? = [6, 6, 6],
        splitEnergy: [Double]? = [3, 3, 3], load: Double = 0, rejected: String? = nil
    ) throws {
        var routes: [Route] = [
            .init("reference", stages: [.init("all", on: .coreAI(.system))]),
            .init("a/b", stages: [.init("all", on: .coreAI(.gpu))]),
            .init("z", stages: [.init("l", on: .coreAI(.cpu)), .init("r", on: .coreAI(.ane))]),
        ]
        var observations = records("reference", [10, 10, 10], [10, 10, 10])
        observations += records("a/b", direct, directEnergy)
        observations += records("z", split, splitEnergy, load: load)
        if let staged {
            routes.append(.init("s", stages: [.init("l", on: .coreAI(.gpu)), .init("r", on: .coreAI(.gpu))]))
            observations += records("s", staged, [5, 5, 5])
        }
        let identity = try PlanIdentity(model: "branches", revision: "v1", routes: routes)
        self.identity = identity
        calibration = try Calibration(identity: identity, observations: observations, rounds: 3, baseline: baseline)
        self.rejected = rejected
    }

    func classify(_ input: Int) -> RequestClass { forward }
    func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        if rejected == route { throw AdmissionFailure.busy }
    }
    func execute(_ input: Int, route: String) async throws -> Int { input }
    func scheduler() throws -> Scheduler {
        try Scheduler(
            identity: identity, baseline: baseline, calibration: calibration, graphExecutions: graphExecutions)
    }
}

@Test func aPartitionMustBeatTheBestWholeGraphInTheEffectiveObjective() async throws {
    let graph = try Branches()
    for mode in [ExecutionMode.dynamic, .frozen] {
        let engine = try Adaptive.load(model: graph, mode: mode, calibration: graph.calibration)
        let fast = try await engine.run(123)
        let decision = fast.receipt.decision
        #expect(fast.output == 123 && decision.route == "a/b")
        let comparison = try #require(decision.graph?.mixed)
        #expect(comparison.reference == "a/b" && comparison.candidate == "z")
        #expect(!comparison.accepted && comparison.wins == 3 && comparison.medianSaving < 0.01)
        let compact = try await engine.run(123, goal: .energy).receipt.decision
        #expect(compact.route == "z" && compact.graph?.selected == .mixed)
        #expect(compact.graph?.mixed?.medianSaving == 0.5)
        let restored = try JSONDecoder().decode(Decision.self, from: Evidence.data(compact))
        #expect(restored.graph?.mixed?.accepted == true)
        let joint = try await engine.run(123, goal: .balanced).receipt.decision
        #expect(joint.route == "z" && joint.graph?.mixed?.referenceCost == 48)
    }
    let fixed = try Adaptive.load(model: graph, mode: .fixed("z"), calibration: graph.calibration)
    let pinned = try await fixed.run(123).receipt.decision
    #expect(pinned.route == "z" && pinned.graph == nil)
    let cold = try await Adaptive.load(model: graph).run(123).receipt.decision
    #expect(cold.route == graph.baseline && cold.measuredGoal == nil && cold.graph == nil)
}

@Test func requireAnIndependentBenefitForEachLevelOfPartitioning() throws {
    let graph = try Branches(split: [6.9, 6.9, 6.9], staged: [7, 7, 7])
    var policy = try graph.scheduler()
    let live = simulated(graph.identity.hardware)
    let stage = try policy.choose(forward, goal: .performance, resources: live)
    #expect(stage.route == "s" && stage.graph?.staged?.accepted == true)
    #expect(stage.graph?.mixed?.reference == "s" && stage.graph?.mixed?.accepted == false)
    let noStages = try policy.choose(
        forward, goal: .performance, resources: live, allowed: ["reference", "a/b", "z"])
    #expect(noStages.route == "z" && noStages.graph?.mixed?.accepted == true)
    let restored = try policy.choose(forward, goal: .performance, resources: live)
    #expect(restored.route == "s")
    let forced = try policy.choose(forward, goal: .performance, resources: live, allowed: ["z"])
    #expect(forced.route == "z" && forced.graph?.whole == nil && forced.graph?.mixed == nil)
}

@Test func noisyWinsAndMissingEnergyCannotAuthorizeASplit() throws {
    let noisy = try Branches(direct: [9, 7, 8], split: [6.9, 7.2, 8.1])
    var scheduler = try noisy.scheduler()
    let latency = try scheduler.choose(forward, goal: .performance, resources: simulated(noisy.identity.hardware))
    #expect(latency.route == "a/b" && latency.graph?.mixed?.wins == 1)
    let missing = try Branches(directEnergy: nil)
    var fallback = try missing.scheduler()
    let energy = try fallback.choose(forward, goal: .energy, resources: simulated(missing.identity.hardware))
    #expect(energy.route == "a/b" && energy.measuredGoal == .performance && energy.estimatedMJ == nil)
    #expect(energy.graph?.mixed?.referenceCost == 8 && !energy.calibrated)
    let marginal = try Branches(
        direct: [9.8, 9.8, 9.8], split: [9.6, 9.6, 9.6], directEnergy: [10, 10, 10])
    var close = try marginal.scheduler()
    let simple = try close.choose(forward, goal: .performance, resources: simulated(marginal.identity.hardware))
    #expect(simple.route == "reference" && simple.graph?.mixed?.reference == "a/b")
    let adjacent = try Branches(direct: [10, 10, 10], split: [9.6, 9.6, 9.6], staged: [9.8, 9.8, 9.8])
    var staged = try adjacent.scheduler()
    let retained = try staged.choose(forward, goal: .performance, resources: simulated(adjacent.identity.hardware))
    #expect(retained.route == "reference" && retained.graph?.mixed?.reference == "s")
}

@Test func aJointWholeGraphWinDoesNotRelaxTheSplitMargin() throws {
    let graph = try Branches(direct: [9.8, 9.8, 9.8], split: [9.6, 9.6, 9.6])
    var policy = try graph.scheduler()
    let decision = try policy.choose(forward, goal: .performance, resources: simulated(graph.identity.hardware))
    #expect(decision.route == "a/b")
    let mixed = try #require(decision.graph?.mixed)
    #expect(mixed.reference == "a/b" && mixed.candidate == "z")
    #expect(!mixed.accepted && mixed.wins == 3 && mixed.medianSaving < 0.03)
}

@Test func aLoadOrFailedAdmissionCanChangeTheWholeComparator() async throws {
    let graph = try Branches(split: [6, 6, 6], load: 4)
    var scheduler = try graph.scheduler()
    let live = simulated(graph.identity.hardware)
    let cold = try scheduler.choose(forward, goal: .performance, resources: live)
    #expect(cold.route == "a/b" && cold.graph?.mixed?.candidateCost == 10)
    let reused = try scheduler.choose(forward, goal: .performance, resources: live, expectedUses: 4)
    #expect(reused.route == "z" && reused.graph?.mixed?.candidateCost == 7)
    let warm = try scheduler.choose(forward, goal: .performance, resources: live, resident: ["z"])
    #expect(warm.route == "z" && warm.graph?.mixed?.candidateCost == 6)
    #expect(try scheduler.choose(forward, goal: .performance, resources: live).route == "a/b")

    let denied = try Branches(rejected: "a/b")
    let engine = try Adaptive.load(model: denied, calibration: denied.calibration)
    let result = try await engine.run(99)
    let d = result.receipt.decision
    #expect(d.route == "z" && d.graph?.mixed?.reference == "reference")
    #expect(result.receipt.declined["a/b"] != nil && !d.switched)
}

@Test func regressionTrialsCannotRecoverAScreenedRoute() throws {
    let graph = try Branches()
    var scheduler = try graph.scheduler()
    let live = simulated(graph.identity.hardware)
    for _ in 0..<3 {
        let d = try scheduler.choose(forward, goal: .performance, resources: live)
        #expect(d.route == "a/b")
        scheduler.observe(d, for: forward, ms: 14)
    }
    let trial = try scheduler.choose(forward, goal: .performance, resources: live)
    #expect(trial.route == "reference" && trial.graph?.mixed?.accepted == false)
    #expect(throws: AdaptiveError.self) {
        try Scheduler(identity: graph.identity, baseline: graph.baseline, graphExecutions: ["z": .mixed])
    }
}

@Test func mixedExplorationIncludesAnIntactControlAndPreservesOverlap() throws {
    let graph = try Dataflow(
        [
            .init("input", .input(TensorShape([-1, 2]))),
            .init("a", .linear(channels: 2), inputs: ["input"]),
            .init("b", .linear(channels: 2), inputs: ["a"]),
            .init("c", .linear(channels: 2), inputs: ["b"]),
        ], outputs: ["c"])
    let splits = ["a", "b", "c"].map { name in
        Route(name, stages: graph.nodes.map { .init($0.name, on: $0.name == name ? .metal : .accelerate) })
    }
    let whole = Route("direct", stages: graph.nodes.map { .init($0.name, on: .accelerate) })
    // All split medians lose. Keep the fastest split as a control and
    // retain c because its observed interval overlaps the intact route.
    let samples: [String: [Backend: [Double]]] = [
        "a": [.accelerate: [2, 2, 2], .metal: [3, 3, 3]],
        "b": [.accelerate: [2, 2, 2], .metal: [5, 5, 5]],
        "c": [.accelerate: [2, 2, 2], .metal: [1, 7, 7]],
    ]
    let keep = try TensorGraph.shortlist(
        graph, routes: splits, controls: [whole], samples: samples, shape: [4, 2], budget: 2)
    #expect(keep == ["a", "c"])
}

@Test func lateExclusionAndFailedRollbackRespectCurrentEligibility() throws {
    let graph = try Branches(split: [6, 6, 6])
    let live = simulated(graph.identity.hardware)
    var policy = try graph.scheduler()
    let pending = try policy.propose(forward, goal: .performance, resources: live)
    policy.exclude(pending.decision.route)
    let accepted = policy.accept(pending)
    #expect(!accepted)
    let replacement = try policy.choose(forward, goal: .performance, resources: live)
    #expect(!replacement.switched && replacement.route == "a/b")

    var trials = try graph.scheduler()
    for _ in 0..<3 {
        let d = try trials.choose(forward, goal: .performance, resources: live)
        trials.observe(d, for: forward, ms: 14)
    }
    let trial = try trials.choose(forward, goal: .performance, resources: live)
    #expect(trial.route == "a/b")
    for _ in 0..<3 { trials.observe(trial, for: forward, ms: 15) }
    trials.exclude("z")
    let result = try trials.choose(forward, goal: .performance, resources: live)
    #expect(result.route == "a/b" && result.reason.contains("former route no longer eligible"))
}

@Test func missingColdSetupJoulesStillAllowsMeasuredWarmComparisons() throws {
    let graph = try Branches(split: [6, 6, 6], load: 4)
    var policy = try graph.scheduler()
    let resources = simulated(graph.identity.hardware)
    let available: Set<String> = ["reference", "a/b"]
    let cold = try policy.choose(forward, goal: .energy, resources: resources, resident: available)
    #expect(cold.calibrated && cold.route == "a/b" && cold.estimatedMJ == 6)
    #expect(cold.reason.contains("setup energy"))
    let ready = try policy.choose(forward, goal: .energy, resources: resources, resident: available.union(["z"]))
    #expect(ready.calibrated && ready.route == "z" && ready.estimatedMJ == 3)
}
