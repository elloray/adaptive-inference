import Foundation
import Testing
@testable import AdaptiveInference

@Test func preflightFailureIsSeparateFromFinalPrediction() async throws {
    let model = try LengthSensitive(identity: mockIdentity())
    let data = try CalibrationSet(examples: [[1, 2]], qualification: [[8, 9]], sequenceDigest: "small")
    let plan = try await Calibrator.fit(
        model, sets: [data], minimumMS: 1, warmupMS: 1, minimumWarmups: 1,
        screen: { inputs in inputs == [[1, 2], [8, 9]] ? ["b": "intermediate mismatch"] : [:] }
    ) { $0 == $1 }
    #expect(plan.failures["b"] == "intermediate mismatch")
    #expect(plan.observations.count == 3 && plan.qualified == ["a"])
    for rejected in ["a", "unknown"] {
        await #expect(throws: AdaptiveError.self) {
            try await Calibrator.fit(
                model, sets: [data], minimumMS: 1, warmupMS: 1, minimumWarmups: 1,
                screen: { _ in [rejected: "issue"] }
            ) { $0 == $1 }
        }
    }
}

/// A route can be valid on a small class and fail on a larger one. Its
/// missing measurements must never be filled from the shorter class.
private struct LengthSensitive: Workload {
    let identity: PlanIdentity
    let baseline = "a"
    let resident: Set<String> = ["a", "b"]
    func classify(_ input: [Int]) -> RequestClass { .init("example", shape: [input.count]) }
    func execute(_ input: [Int], route: String) async throws -> [Int] {
        if route == "b", input.count > 2 { return input + [0] }
        return input
    }
}

@Test func independentShapeQualification() async throws {
    let work = try LengthSensitive(identity: mockIdentity())
    let small = try CalibrationSet(examples: [[1, 2]], qualification: [[8, 9]], sequenceDigest: "small")
    let large = try CalibrationSet(examples: [[1, 2, 3]], qualification: [[4, 5, 6]], sequenceDigest: "large")
    for sets in [[small, large], [large, small]] {
        let plan = try await Calibrator.fit(work, sets: sets, minimumMS: 1, warmupMS: 1, minimumWarmups: 1) {
            $0 == $1
        }
        #expect(plan.failures.isEmpty && plan.qualified == ["a", "b"])
        #expect(plan.rejections?.count == 1)
        let shortKey = work.classify([5, 6])
        let longKey = work.classify([7, 8, 9])
        #expect(plan.matched[shortKey]?["b"]?.count == 3)
        #expect(plan.matched[longKey]?["b"] == nil)
        #expect(plan.rejections?.first?.request == longKey)
        let root = try folder()
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = PlanDirectory(root)
        try directory.install(plan)
        let loaded = try #require(try directory.load(for: work.identity))
        let actual = try await Adaptive.load(model: work, calibration: loaded).run([3, 5, 7])
        #expect(actual.output == [3, 5, 7] && actual.receipt.decision.route == work.baseline)
    }
}

@Test func mismatchedRoundPairsAreNeverPrepared() throws {
    let a = records("a", [10, 10, 10]), b = records("b", [1, 1, 1])
    let misordered = try table(a, records("b", [1, 1, 1], sequence: "other"))
    #expect(misordered.qualified == ["a"])
    let blocked = try Calibration(
        identity: mockIdentity(), observations: a + b, rounds: 3, baseline: "a",
        rejections: [.init(request: forward, route: "b", reason: "independent failure")])
    #expect(blocked.qualified == ["a"])
    var engine = try controller(blocked)
    #expect(
        try engine.choose(forward, goal: .performance, resources: simulated(blocked.identity.hardware)).route
            == "a")
    #expect(throws: AdaptiveError.self) {
        try Calibration(
            identity: mockIdentity(), observations: a + b, rounds: 3, baseline: "a",
            rejections: [.init(request: forward, route: "a", reason: "invalid reference")])
    }
}
