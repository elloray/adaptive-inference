import Foundation
import Testing
@testable import AdaptiveInference

/// Deterministic units for the policy contract. Device measurements are separate.
private struct WindowController {
    private var scheduler: Scheduler
    let resources: Resources

    init() throws {
        let plan = try table(
            records("a", [10, 10, 10], [10, 10, 10]),
            records("b", [7, 7, 7], [7, 7, 7]))
        resources = simulated(plan.identity.hardware)
        scheduler = try controller(plan)
    }

    mutating func submit(
        ms: Double, energy: Double?, expected: String, goal: Goal = .energy
    ) throws -> Scheduler.PowerUpdate {
        let start = Date(timeIntervalSince1970: 1_000)
        let decision = try scheduler.choose(forward, goal: goal, resources: resources)
        #expect(decision.route == expected)
        let window = try Calibrator.Window(
            start: start, end: start.addingTimeInterval(ms), ms: ms * 1_000, requests: 1_000)
        let power = try energy.map { try Calibrator.Power(meanWatts: $0 / ms, samples: 20) }
        return scheduler.observeSharedPower(decision, for: forward, window: window, power: power)
    }
}

@Test func sharedPowerSeparatesWorkFromBackgroundSpikes() throws {
    var control = try WindowController()
    // Power rises while service time improves. No trial based solely on power.
    for _ in 0..<8 {
        #expect(try control.submit(ms: 5, energy: 15, expected: "b") == .uncorroborated)
    }
    for _ in 0..<2 {
        #expect(try control.submit(ms: 14, energy: 15, expected: "b") == .observed)
    }
    #expect(try control.submit(ms: 7, energy: 15, expected: "b") == .uncorroborated)
    for _ in 0..<3 {
        #expect(try control.submit(ms: 14, energy: 15, expected: "b") == .observed)
    }
    // A faster candidate can still use too much energy. Keep its readings
    // during the trial, otherwise a genuine rollback would look like a lost meter.
    for _ in 0..<3 {
        #expect(try control.submit(ms: 4, energy: 16, expected: "a") == .observed)
    }
    #expect(try control.submit(ms: 7, energy: 7, expected: "b") == .observed)
}

@Test func sharedPowerKeepsRealImprovementsAndHandlesMissingSamples() throws {
    var control = try WindowController()
    for _ in 0..<3 {
        #expect(try control.submit(ms: 14, energy: 15, expected: "b") == .observed)
    }
    for _ in 0..<6 {
        #expect(try control.submit(ms: 10, energy: 10, expected: "a") == .observed)
    }
    #expect(try control.submit(ms: 15, energy: 15, expected: "b", goal: .performance) == .ignored)
    for _ in 0..<3 {
        #expect(try control.submit(ms: 20, energy: 20, expected: "a") == .observed)
    }
    for _ in 0..<3 {
        #expect(try control.submit(ms: 7, energy: nil, expected: "b") == .missing)
    }
    #expect(try control.submit(ms: 10, energy: 10, expected: "a") == .observed)
}
