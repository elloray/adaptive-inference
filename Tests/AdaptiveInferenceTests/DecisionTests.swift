import Foundation
import Testing
@testable import AdaptiveInference

let forward = RequestClass("example", shape: [8])
let mockRoutes = [
    Route("a", stages: [.init("f", on: .accelerate)]),
    Route("b", stages: [.init("f", on: .metal)], additionalBytes: 100),
]

func mockIdentity(_ revision: String = "r1") throws -> PlanIdentity {
    try PlanIdentity(model: "test-model", revision: revision, routes: mockRoutes)
}

func simulated(_ profile: HardwareProfile, free: Int = 1000, pressure: Int = 1) -> Resources {
    .init(available: free, pressure: pressure, lowPower: profile.lowPower, powerSource: profile.powerSource)
}

func records(
    _ id: String, _ latency: [Double], _ energy: [Double]? = nil, load: Double = 0,
    sequence: String = "", correct: Bool = true, meanUnits: Double? = nil
) -> [RequestMeasurement] {
    latency.enumerated().map { r, ms in
        .init(
            id, request: forward, round: r, sequence: sequence + "s\(r)", ms: ms, mj: energy?[r],
            samples: energy == nil ? 0 : 20, correct: correct, loadMS: load, meanUnits: meanUnits)
    }
}

func table(_ a: [RequestMeasurement], _ b: [RequestMeasurement], failures: [String: String] = [:]) throws
    -> Calibration
{
    try Calibration(identity: mockIdentity(), observations: a + b, rounds: 3, baseline: "a", failures: failures)
}

func controller(_ plan: Calibration) throws -> Scheduler {
    try Scheduler(identity: plan.identity, baseline: plan.baseline, calibration: plan)
}

@Test func pairedObjectivesAndSafety() throws {
    let a = records("a", [10, 10, 10], [4, 4, 4])
    let b = records("b", [7, 7, 40], [5, 5, 50])
    let plan = try table(a, b)
    var s = try controller(plan)
    let resources = simulated(plan.identity.hardware)
    #expect(try s.choose(forward, goal: .performance, resources: resources).route == "b")
    #expect(try s.choose(forward, goal: .energy, resources: resources).route == "a")
    #expect(try s.choose(forward, goal: .balanced, resources: resources).route == "b")
    let low = simulated(plan.identity.hardware, free: 50)
    #expect(try s.choose(forward, goal: .performance, resources: low).route == "a")
    let power = Resources(
        available: 1000, lowPower: !plan.identity.hardware.lowPower, powerSource: resources.powerSource)
    let changed = try s.choose(forward, goal: .performance, resources: power)
    #expect(!changed.calibrated && changed.route == "a")
    var missing = try controller(table(records("a", [9, 9, 9]), b))
    let fallback = try missing.choose(forward, goal: .energy, resources: resources)
    #expect(!fallback.calibrated && fallback.objective == .performance && fallback.estimatedMS == 7)
    for other in [
        records("b", [9.8, 9.8, 9.8]), records("b", [4, 4]),
        records("b", [2, 3, 1], correct: false), records("b", [2, 3, 1], sequence: "different"),
    ] {
        var test = try controller(table(a, other))
        #expect(try test.choose(forward, goal: .performance, resources: resources).route == "a")
    }
    var blocked = try controller(table(a, b, failures: ["b": "timeout"]))
    #expect(try blocked.choose(forward, goal: .performance, resources: resources).route == "a")
    blocked.exclude("a")
    #expect(throws: AdaptiveError.self) {
        try blocked.choose(forward, goal: .performance, resources: resources)
    }
    #expect(throws: AdaptiveError.self) { try table(Array(a.dropLast()), b) }
    #expect(try RequestMeasurement.estimate(prefill: 4, perStep: 0.5, steps: 16) == 12)
}

@Test func noisyMinimumDoesNotHideAQualifiedAlternative() throws {
    // b has the best absolute median, but makes little difference in two
    // of three paired rounds. c beats the reference consistently.
    let third = Route("c", stages: [.init("f", on: .accelerate, variant: "other")])
    let identity = try PlanIdentity(model: "three choices", revision: "r1", routes: mockRoutes + [third])
    let sample = simulated(identity.hardware)
    for goal in Goal.allCases {
        let equal = [1.0, 1.0, 1.0]
        func row(_ id: String, _ cost: [Double]) -> [RequestMeasurement] {
            goal == .performance ? records(id, cost, equal) : records(id, equal, cost)
        }
        let source = row("a", [100, 103, 95]) + row("b", [98, 94, 93]) + row("c", [96, 98, 90])
        let plan = try Calibration(identity: identity, observations: source, rounds: 3, baseline: "a")
        for adaptive in [false, true] {
            var s = try Scheduler(identity: identity, baseline: "a", calibration: plan, adaptive: adaptive)
            let winner = try s.choose(forward, goal: goal, resources: sample)
            #expect(winner.route == "c")
            // If c cannot run, stay on the measured baseline.
            let fallback = try s.choose(forward, goal: goal, resources: sample, allowed: ["a", "b"])
            #expect(fallback.route == "a")
        }
    }
}

@Test func coldAndWarmAndPlanReload() throws {
    let plan = try table(records("a", [10, 10, 10]), records("b", [5, 5, 5], load: 20))
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let store = PlanDirectory(dir)
    let url = try store.install(plan)
    let loaded = try Calibration.load(from: url, identity: plan.identity)
    var cold = try controller(loaded)
    let resources = simulated(loaded.identity.hardware)
    #expect(try cold.choose(forward, goal: .performance, resources: resources).route == "a")
    #expect(try cold.choose(forward, goal: .performance, resources: resources, expectedUses: 10).route == "b")
    #expect(try cold.choose(forward, goal: .performance, resources: resources, resident: ["b"]).route == "b")
    #expect(
        try !cold.choose(RequestClass("other", shape: [7]), goal: .performance, resources: resources).calibrated
    )
    #expect(throws: AdaptiveError.self) { try Calibration.load(from: url, identity: mockIdentity("r2")) }
    try Data("{}".utf8).write(to: url)
    #expect(try store.load(for: plan.identity) == nil)
    #expect(throws: (any Error).self) { try store.load(for: plan.identity, explicit: url) }
}

@Test func feedbackSwitchesRollsBackAndNeverGuessesJoules() throws {
    let plan = try table(records("a", [10, 10, 10], [10, 10, 10]), records("b", [7, 7, 7], [7, 7, 7]))
    let available = simulated(plan.identity.hardware)
    var s = try controller(plan)
    for _ in 0..<3 {
        let pick = try s.choose(forward, goal: .performance, resources: available)
        #expect(pick.route == "b")
        s.observe(pick, for: forward, ms: 15)
    }
    for i in 0..<3 {
        let trial = try s.choose(forward, goal: .performance, resources: available)
        #expect(trial.route == "a" && trial.switched == (i == 0))
        s.observe(trial, for: forward, ms: 16)
    }
    let rollback = try s.choose(forward, goal: .performance, resources: available)
    #expect(rollback.route == "b" && rollback.reason.contains("rolled back"))
    for _ in 0..<8 {
        let energy = try s.choose(forward, goal: .energy, resources: available)
        #expect(energy.route == "b")
        s.observe(energy, for: forward, ms: 1000)
    }
    for _ in 0..<3 {
        let choice = try s.choose(forward, goal: .energy, resources: available)
        s.observe(choice, for: forward, ms: 5, mj: 15)
    }
    #expect(try s.choose(forward, goal: .energy, resources: available).route == "a")
}

@Test func feedbackCanRecoverAfterBothDevicesChangeSpeed() throws {
    let p = try table(records("a", [10, 10, 10]), records("b", [7, 7, 7]))
    let resources = simulated(p.identity.hardware)
    var s = try controller(p)
    for _ in 0..<3 {
        let d = try s.choose(forward, goal: .performance, resources: resources)
        #expect(d.route == "b")
        s.observe(d, for: forward, ms: 17)
    }
    // A real improvement on a. Keep it while healthy. Later, the other
    // device recovers as this one deteriorates.
    for cost in [10.0, 10, 10, 10, 16, 16, 16] {
        let d = try s.choose(forward, goal: .performance, resources: resources)
        #expect(d.route == "a")
        s.observe(d, for: forward, ms: cost)
    }
    let retry = try s.choose(forward, goal: .performance, resources: resources)
    #expect(retry.switched && retry.route == "b")
}

@Test func interruptedEnergyFeedbackDoesNotPinATrial() throws {
    let p = try table(records("a", [10, 10, 10], [10, 10, 10]), records("b", [7, 7, 7], [7, 7, 7]))
    let resources = simulated(p.identity.hardware)
    var s = try controller(p)
    for reading: Double? in [15, 15, nil, 15, 15, 15] {
        let d = try s.choose(forward, goal: .energy, resources: resources)
        #expect(d.route == "b")
        s.observe(d, for: forward, ms: 10, mj: reading)
    }
    for _ in 0..<3 {
        let d = try s.choose(forward, goal: .energy, resources: resources)
        #expect(d.route == "a")
        s.observe(d, for: forward, ms: 2)
    }
    let returned = try s.choose(forward, goal: .energy, resources: resources)
    #expect(returned.route == "b" && returned.reason.contains("feedback unavailable"))
}

actor FaultWork: Workload {
    nonisolated let identity: PlanIdentity
    nonisolated let baseline = "a"
    let resident: Set<String> = ["a", "b"]
    var calls: [String] = []
    let failAfter: Bool
    init(_ identity: PlanIdentity, after: Bool = false) { self.identity = identity; failAfter = after }
    nonisolated func classify(_ input: Int) throws -> RequestClass { forward }
    func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        if route == "b" && !failAfter { throw AdmissionFailure.busy }
    }
    func execute(_ input: Int, route: String) async throws -> Int {
        calls.append(route)
        if failAfter { throw ProgramFailure.entry("partial write") }
        return input
    }
}

@Test func changingWorkAndChangingThroughputAreDifferent() throws {
    let a = records("a", [12, 12, 12], meanUnits: 4)
    let b = records("b", [8, 8, 8], meanUnits: 4)
    #expect(throws: AdaptiveError.self) { try table(a, records("b", [8, 8, 8], meanUnits: 5)) }
    #expect(throws: AdaptiveError.self) { try table(a, records("b", [8, 8, 8])) }
    let p = try table(a, b)
    let resources = simulated(p.identity.hardware)
    var s = try controller(p)
    #expect(VariableWork(units: 0, elapsedMS: 1) == nil)
    #expect(VariableWork(units: 1, elapsedMS: .nan) == nil)
    // 4 ms fixed plus 1 ms per repetition. More work must not cause a trial.
    for units in [20, 11, 14, 20, 16, 24] {
        let d = try s.choose(forward, goal: .performance, resources: resources)
        #expect(d.route == "b" && !d.switched)
        let observation = VariableWork(units: units, elapsedMS: Double(units))
        let feedback = s.observe(d, for: forward, ms: Double(units + 4), work: observation)
        #expect(feedback == 8)
    }
    // Real degradation from 1 to 3 ms per repetition at equal work.
    for _ in 0..<3 {
        let d = try s.choose(forward, goal: .performance, resources: resources)
        #expect(d.route == "b")
        let observation = VariableWork(units: 4, elapsedMS: 12)
        #expect(s.observe(d, for: forward, ms: 16, work: observation) == 16)
    }
    let next = try s.choose(forward, goal: .performance, resources: resources)
    #expect(next.route == "a" && next.switched)
    #expect(s.observe(next, for: forward, ms: 2, work: VariableWork(units: 2, elapsedMS: 3)) == nil)
}

@Test func noReplayAfterSubmission() async throws {
    let p = try table(records("a", [10, 10, 10]), records("b", [5, 5, 5]))
    let work = FaultWork(p.identity)
    let online = try Adaptive.load(model: work, calibration: p)
    let safe = try await online.run(1)
    #expect(safe.output == 1 && safe.receipt.declined["b"] != nil)
    let fixed = try Adaptive.load(model: work, mode: .fixed("b"))
    await #expect(throws: AdmissionFailure.self) { try await fixed.run(2) }
    #expect(await work.calls == ["a"])
    let bad = FaultWork(p.identity, after: true)
    let engine = try Adaptive.load(model: bad, calibration: p)
    await #expect(throws: ProgramFailure.self) { try await engine.run(3) }
    #expect(await bad.calls == ["b"])
}

@Test func latencyBlocksFilterMicroburstsButNotSustainedChanges() throws {
    func tiny(_ route: String, ms: Double) -> [RequestMeasurement] {
        (0..<3).map {
            .init(
                route, request: forward, round: $0, sequence: "round-\($0)",
                ms: ms, correct: true, requestCount: 1000)
        }
    }
    let p = try table(tiny("a", ms: 0.05), tiny("b", ms: 0.04))
    let resources = simulated(p.identity.hardware)
    var s = try controller(p)
    func observe(_ time: Double, on name: String) throws {
        let d = try s.choose(forward, goal: .performance, resources: resources)
        #expect(d.route == name)
        #expect(s.observe(d, for: forward, ms: time) == time)
    }
    // A three-call burst is smaller than one comparison block.
    for _ in 0..<3 { try observe(0.06, on: "b") }
    for _ in 0..<27 { try observe(0.04, on: "b") }
    for _ in 0..<30 { try observe(0.09, on: "b") }
    for _ in 0..<30 { try observe(0.10, on: "a") }
    let restored = try s.choose(forward, goal: .performance, resources: resources)
    #expect(restored.route == "b" && restored.switched && restored.reason.contains("rolled back"))
}

@Test func changingSupplyInvalidatesPartialObservations() throws {
    let identity = try mockIdentity()
    let p = try table(records("a", [10, 10, 10]), records("b", [7, 7, 7]))
    var s = try controller(p)
    let available = simulated(identity.hardware)
    let other = Resources(
        available: available.available, lowPower: !available.lowPower, powerSource: available.powerSource)
    for _ in 0..<2 {
        let d = try s.choose(forward, goal: .performance, resources: available)
        s.observe(d, for: forward, ms: 20)
    }
    let missing = try s.choose(forward, goal: .performance, resources: other)
    #expect(!missing.calibrated && missing.route == "a")
    let next = try s.choose(forward, goal: .performance, resources: available)
    #expect(next.calibrated && next.route == "b")
}

@Test func supplySnapshotHonorsNotificationsExpiryAndReadFailures() {
    var probe = SupplySnapshot()
    let zero = ContinuousClock.now
    #expect(probe.read(at: zero, refresh: false, query: { "AC" }) == "AC")
    #expect(probe.read(at: zero + .milliseconds(5), refresh: false, query: { "unused" }) == "AC")
    #expect(probe.read(at: zero + .milliseconds(6), refresh: true, query: { "battery" }) == "battery")
    #expect(probe.read(at: zero + .seconds(2), refresh: false, query: { "AC" }) == "AC")
    #expect(probe.read(at: zero + .seconds(3), refresh: true, query: { "unknown" }) == "unknown")
    #expect(probe.read(at: zero + .seconds(3), refresh: false, query: { "UPS" }) == "UPS")
}
