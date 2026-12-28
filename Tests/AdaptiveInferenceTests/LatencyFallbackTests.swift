import Foundation
import Testing

@testable import AdaptiveInference

@Test func missingEnergyUsesOnlyMeasuredLatencyOrTheReference() throws {
    let a = records("a", [10, 10, 10], [4, 4, 4])
    let b = records("b", [6, 6, 6])
    for goal in [Goal.energy, .balanced] {
        let plan = try table(a, b)
        let resources = simulated(plan.identity.hardware)
        var s = try controller(plan)
        let fast = try s.choose(forward, goal: goal, resources: resources)
        #expect(fast.requested == goal && fast.measuredGoal == .performance && !fast.calibrated)
        #expect(fast.route == "b" && fast.estimatedMS == 6 && fast.estimatedMJ == nil)
        #expect(fast.reason.contains("latency fallback"))
        let unseen = try s.choose(RequestClass("other", shape: [1]), goal: goal, resources: resources)
        #expect(unseen.requested == goal && unseen.objective == .performance && !unseen.calibrated)
        #expect(unseen.measuredGoal == nil && unseen.route == "a" && unseen.estimatedMJ == nil)
        #expect(unseen.reason.contains("reference only"))
        let changed = Resources(
            available: 1000, lowPower: !resources.lowPower, powerSource: resources.powerSource)
        let stale = try s.choose(forward, goal: goal, resources: changed)
        #expect(stale.measuredGoal == nil && stale.switched && stale.route == "a")
        #expect(stale.reason.contains("power conditions changed"))
        #expect(s.observe(stale, for: forward, ms: 500) == nil)
    }
}

@Test func latencyFallbackStillAdaptsAndSeparatesObjectives() throws {
    // The setup cost is timed but has no trustworthy energy measurement.
    let plan = try table(
        records("a", [10, 10, 10], [10, 10, 10]),
        records("b", [6, 6, 6], [7, 7, 7], load: 1))
    let resources = simulated(plan.identity.hardware)
    var s = try controller(plan)
    let cold = try s.choose(forward, goal: .energy, resources: resources)
    #expect(cold.route == "b" && cold.measuredGoal == .performance)
    for _ in 0..<3 {
        #expect(s.observe(cold, for: forward, ms: 17) == 17)
    }
    let override = try s.choose(forward, goal: .performance, resources: resources)
    #expect(override.route == "b" && override.calibrated)
    let trial = try s.choose(forward, goal: .energy, resources: resources)
    #expect(trial.route == "a" && trial.switched && trial.measuredGoal == .performance)
    #expect(!trial.calibrated && trial.estimatedMJ == nil)
    let warm = try s.choose(forward, goal: .energy, resources: resources, resident: ["b"])
    #expect(warm.route == "b" && warm.measuredGoal == .energy && warm.estimatedMJ == 7)
    // An old latency callback for the very same route cannot seed an energy trial.
    #expect(s.observe(cold, for: forward, ms: 101, mj: 102) == nil)
    let nowCold = try s.choose(forward, goal: .energy, resources: resources)
    #expect(nowCold.measuredGoal == .performance && !nowCold.switched)
    let at = Date()
    let window = try Calibrator.Window(start: at, end: at.addingTimeInterval(2), ms: 2000, requests: 100)
    let stale = s.observeSharedPower(warm, for: forward, window: window, power: nil)
    #expect(stale == .ignored)
    var frozen = try Scheduler(identity: plan.identity, baseline: "a", calibration: plan, adaptive: false)
    for _ in 0..<5 {
        let choice = try frozen.choose(forward, goal: .energy, resources: resources)
        #expect(choice.route == "b" && frozen.observe(choice, for: forward, ms: 1000) == nil)
    }
}

private struct UnmeteredWork: Workload {
    let identity: PlanIdentity
    let baseline = "a"
    let resident: Set<String> = ["a", "b"]
    func classify(_ input: Int) -> RequestClass { forward }
    func execute(_ input: Int, route: String) async -> Int { input * 2 }
}

@Test func failedOptionalReaderPreservesTimingAndExplicitErrors() async throws {
    let model = try UnmeteredWork(identity: mockIdentity())
    let batch = try CalibrationSet(examples: [1], qualification: [2], sequenceDigest: "double")
    let unavailable: Calibrator.Meter = { _ in throw AdaptiveError("insufficient coverage") }
    func fit(_ power: Calibrator.Meter?) async throws -> Calibration {
        try await Calibrator.fit(
            model, sets: [batch], minimumMS: 1, warmupMS: 1, minimumWarmups: 1,
            power: power
        ) { $0 == $1 }
    }
    #expect(LoadOptions().enrollmentPower == nil)
    let plan = try await fit(LoadOptions(sharedPower: unavailable).enrollmentPower)
    #expect(plan.failures.isEmpty && plan.qualified == ["a", "b"])
    #expect(plan.observations.count == 6 && plan.observations.allSatisfy { $0.mj == nil && $0.samples == 0 })
    let engine = try Adaptive.load(model: model, goal: .energy, calibration: plan)
    let result = try await engine.run(4)
    #expect(result.output == 8 && result.receipt.decision.measuredGoal == .performance)
    #expect(result.receipt.feedbackMS != nil && result.receipt.energyMJ == nil)
    await #expect(throws: AdaptiveError.self) { try await fit(unavailable) }
    let stopped = LoadOptions(calibrationPower: { _ in throw CancellationError() })
    await #expect(throws: CancellationError.self) { try await fit(stopped.enrollmentPower) }
}
