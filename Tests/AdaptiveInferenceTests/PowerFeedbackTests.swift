import Foundation
import Testing
@testable import AdaptiveInference

@Test func meteredIntervalsRejectOverlapsGapsClockJumpsAndMixedRoutes() throws {
    let identity = try mockIdentity()
    let plan = try table(records("a", [10, 10, 10], [10, 10, 10]), records("b", [7, 7, 7], [7, 7, 7]))
    var policy = try controller(plan)
    let available = simulated(identity.hardware)
    let a = try policy.choose(forward, goal: .energy, resources: available, allowed: ["a"])
    let b = try policy.choose(forward, goal: .energy, resources: available, allowed: ["b"])
    let date = Date()
    let tick = ContinuousClock.now
    var segments = PowerIntervals()
    let other = RequestClass("example", shape: [4])
    func add(_ decision: Decision, _ t: Int, _ ms: Int, request: RequestClass = forward, shift: Double = 0)
        -> Calibrator.Window?
    {
        segments.begin()
        defer { segments.end() }
        return segments.append(
            decision, request: request,
            date: date.addingTimeInterval(Double(t) / 1000),
            until: date.addingTimeInterval(Double(t + ms) / 1000 + shift),
            start: tick + .milliseconds(t), end: tick + .milliseconds(t + ms)
        ).window
    }
    #expect(add(a, 0, 1000) == nil)
    #expect(add(b, 1000, 1000) == nil)
    #expect(add(b, 2000, 1000, request: other) == nil)
    #expect(add(b, 3100, 1000) == nil)
    segments.begin()
    #expect(add(b, 4100, 2100) == nil)
    segments.end()
    #expect(add(b, 6200, 2100, shift: 0.1) == nil)
    // Each gap is short. Their accumulated idle fraction is too large.
    for i in 0..<4 {
        #expect(add(a, 9000 + i * 550, 500) == nil)
    }
    #expect(add(a, 12000, 1000) == nil)
    let accepted = try #require(add(a, 13000, 1100))
    #expect(accepted.requests == 2 && accepted.ms == 2100)
    #expect(segments.status.discarded == 6)
}

@Test func meteredIntervalsRequireComparableCompletedWork() throws {
    let plan = try table(
        records("a", [10, 10, 10], [10, 10, 10], meanUnits: 3),
        records("b", [7, 7, 7], [7, 7, 7], meanUnits: 3))
    var policy = try controller(plan)
    let decision = try policy.choose(forward, goal: .energy, resources: simulated(plan.identity.hardware))
    #expect(!policy.comparableWork(for: decision, request: forward, work: nil))
    #expect(!policy.comparableWork(for: decision, request: forward, work: VariableWork(units: 4, elapsedMS: 5)))
    #expect(policy.comparableWork(for: decision, request: forward, work: VariableWork(units: 3, elapsedMS: 5)))
}

private struct WindowWork: Workload {
    let identity: PlanIdentity
    let baseline = "a"
    let resident: Set<String> = ["a", "b"]
    func classify(_ input: Int) -> RequestClass { forward }
    func execute(_ input: Int, route: String) async throws -> Int {
        try await Task.sleep(for: .milliseconds(input))
        return input
    }
}

@Test func controllerDoesNotTreatChipPowerAsRequestEnergy() async throws {
    let plan = try table(
        records("a", [3000, 3000, 3000], [5000, 5000, 5000]),
        records("b", [2100, 2100, 2100], [4000, 4000, 4000]))
    let work = WindowWork(identity: plan.identity)
    let sensor: Calibrator.Meter = { window in
        #expect(window.requests == 1 && window.ms >= 2000)
        return try Calibrator.Power(meanWatts: 1.8, samples: 19)
    }
    #expect(throws: AdaptiveError.self) {
        try Adaptive.load(model: work, goal: .energy, calibration: plan, meter: { 0 }, sharedPower: sensor)
    }
    let engine = try Adaptive.load(model: work, goal: .energy, calibration: plan, sharedPower: sensor)
    let item = try await engine.run(2010)
    #expect(item.output == 2010 && item.receipt.decision.route == "b")
    #expect(item.receipt.energyMJ == nil)
    #expect(await engine.powerFeedback().observed == 1)
    let fallback = try Adaptive.load(model: work, goal: .energy, sharedPower: sensor)
    _ = try await fallback.run(0)
    #expect(await fallback.powerFeedback().observed == 0)
}

private struct EnergySample: Codable {
    let start, end, ms, watts: Double
    let requests, samples: Int
}

private actor PowerTape {
    let log: ChipPowerLog
    private(set) var samples = [EnergySample]()
    init(at file: URL) throws { log = try ChipPowerLog(file) }
    func observe(_ w: Calibrator.Window) async throws -> Calibrator.Power {
        let p = try await log.measure(w)
        samples.append(
            .init(
                start: w.start.timeIntervalSince1970, end: w.end.timeIntervalSince1970,
                ms: w.ms, watts: p.meanWatts, requests: w.requests, samples: p.samples))
        return p
    }
}

private struct MeterReport: Codable {
    let readings: [EnergySample]
    let live: PowerFeedback
    let calls: Int
    let routes: [String: Int]
    let switches: Int
    let finalRelativeError: Double
}

@Test(.enabled(if: configuration["ADAPTIVE_POWER_FEEDBACK_DIR"] != nil))
func realChipFeedbackOnEditableGraph() async throws {
    let root = URL(fileURLWithPath: try #require(configuration["ADAPTIVE_POWER_FEEDBACK_DIR"]))
    let log = try PowerTape(at: root.appending(path: "power.jsonl"))
    let source: Calibrator.Meter = { try await log.observe($0) }
    let graph = try TensorGraph(
        inputWidth: 768,
        steps: [.init("projection", .projection("w"), inputs: ["input"])],
        weights: ["w": fixture(768, 768, seed: 390)], metal: MetalExecutor(), maxPlacements: 2)
    let probes = try CalibrationSet(
        examples: [fixture(512, 768, seed: 12)], qualification: [fixture(512, 768, seed: 40)],
        sequenceDigest: "generated-matrix-seeds-12-40")
    let plan = try await Calibrator.fit(graph, sets: [probes], power: source) {
        try $0.tensor.relativeError(to: $1.tensor) < 0.005
    }
    try plan.save(at: root.appending(path: "plan.json"))
    try #require(plan.qualified == ["host", "mps"] && plan.observations.count == 6)
    let model = try Adaptive.load(model: graph, goal: .energy, calibration: plan, sharedPower: source)
    let actual = try fixture(512, 768, seed: 74)
    let reference = try await graph.execute(actual, route: graph.baseline)
    let start = ContinuousClock.now
    var count = 0, switches = 0, routes = [String: Int]()
    var item: Inference<TensorGraph.Output>
    repeat {
        item = try await model.run(actual)
        guard item.receipt.decision.calibrated, item.receipt.energyMJ == nil else {
            throw AdaptiveError("wrong energy evidence")
        }
        count += 1
        if item.receipt.decision.switched { switches += 1 }
        routes[item.receipt.decision.route, default: 0] += 1
    } while milliseconds(.now - start) < 10_000
    let status = await model.powerFeedback()
    let readings = await log.samples
    let error = try item.output.tensor.relativeError(to: reference.tensor)
    let report = MeterReport(
        readings: readings, live: status, calls: count, routes: routes,
        switches: switches, finalRelativeError: error)
    try Evidence.save(report, at: root.appending(path: "feedback.json"))
    #expect(error < 0.005)
    #expect(status.observed + status.uncorroborated >= 3)
    #expect(
        readings.count == plan.observations.count + status.observed + status.uncorroborated + status.ignored)
}
