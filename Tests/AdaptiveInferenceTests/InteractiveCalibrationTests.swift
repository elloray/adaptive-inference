import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

/// Short windows exercise the real calibration protocol only. They are
/// unsuitable for drawing conclusions about latency or energy.
@Test func mixedHorizonEvidenceNeedsFreshTimingsAndQualifiedClosedClasses() async throws {
    let program = try TensorProgram(
        input: "x", inputWidth: 2, batched: true, channelsFirst: true,
        steps: [.init("y", .cumulativeSum(exclusive: false), inputs: ["x"])],
        weights: [:], output: "y")
    let model = try EditableModel(program: program)
    func sample(_ n: Int, _ k: Float) throws -> FunctionInput {
        let prompt = try NDArray([k, 2, 1, k], [1, 2, 2])
        let data = (0..<(n * 2)).map { Float($0) + k }
        return try .sequence(prompt: prompt, continuation: NDArray(data, [1, 2, n]))
    }
    let sets = try [1, 4].map { n in
        try CalibrationSet(
            examples: [sample(n, 2)], qualification: [sample(n, 3)], sequenceDigest: "test-\(n)")
    }
    let routes: Set<String> = [model.baseline, "sequence/metal"]
    let others = model.identity.routes.filter { !routes.contains($0.id) }
    let ignored = Dictionary(uniqueKeysWithValues: others.map { ($0.id, "outside this fixture") })
    let closed = try await Calibrator.fit(
        model, sets: sets, minimumMS: 0.01, warmupMS: 0, minimumWarmups: 1,
        excluded: ignored, equivalent: model.equivalent)
    let initial = try OpenStreamCalibration.groups([sets[0]], model: model, plan: closed)
    #expect(initial.isEmpty)
    let groups = try OpenStreamCalibration.groups(sets, model: model, plan: closed)
    let group = try #require(groups.first)
    #expect(groups.count == 1 && group.allowed == routes)
    #expect(group.mix.bins.map(\.source.expectedSteps) == [1, 4])
    #expect(closed.matched[group.key] == nil)
    let examples = try group.samples(model)
    let row = try examples.examples[1].tokens[2].tensor("x")
    #expect(row.shape == [1, 2, 1])
    #expect(try row.values(Float.self) == [4, 8])
    let probe = OpenStreamCalibration(model: model, key: group.key, allowed: group.allowed)
    let separatelyTimed = try await Calibrator.fit(
        probe, sets: [examples], minimumMS: 0.01, warmupMS: 0, minimumWarmups: 1, equivalent: probe.equivalent)
    // An isolated table with the right phase string is insufficient.
    let unpaired = try Adaptive.load(model: model, calibration: separatelyTimed)
    let unmatched = try unpaired.session()
    _ = try await unmatched.prefill(examples.examples[0].prompt)
    let fallback = try #require(await unmatched.status)
    #expect(fallback.decision.measuredGoal == nil && fallback.decision.route == model.baseline)
    try await unmatched.reset()
    let combined = try Calibration(
        identity: model.identity, observations: closed.observations + separatelyTimed.observations,
        rounds: closed.rounds, baseline: model.baseline, continuationMixes: [group.mix])
    let directory = try folder()
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appending(path: "mixed.json")
    try combined.save(at: file)
    let table = try Calibration.load(from: file, identity: model.identity)
    let handle = ModelHandle.editable(try Adaptive.load(model: model, goal: .energy, calibration: table))
    let x = try NDArray([Float(1), 2, 3, 4], [1, 2, 2])
    // A cap of three permits only one continuation row. It must not
    // use or evict the 1+4 mix installed for unconstrained sessions.
    let limited = try handle.session(capacity: 3)
    _ = try await limited.prefill(x)
    let capped = try #require(await limited.status)
    #expect(capped.decision.continuationMix == nil && capped.decision.measuredGoal == nil)
    #expect(capped.decision.reason.contains("exceeds session capacity"))
    try await limited.reset()
    let stream = try handle.stream()
    _ = try await stream.prefill(["x": x])
    let status = try #require(await stream.graphStatus)
    #expect(status.decision.continuationMix == group.mix)
    #expect(status.decision.measuredGoal == .performance && status.decision.requested == .energy)
    #expect(status.request == group.key && status.request.expectedSteps == 0)
    try await stream.reset()

    let deny = Calibration.Rejection(
        request: group.mix.bins[0].source, route: "sequence/metal", reason: "rejected on shorter class")
    let partial = try Calibration(
        identity: model.identity, observations: closed.observations, rounds: 3, baseline: model.baseline,
        rejections: [deny])
    #expect(try OpenStreamCalibration.groups(sets, model: model, plan: partial).isEmpty)
    #expect(throws: AdaptiveError.self) {
        try Calibration(
            identity: model.identity, observations: combined.observations, rounds: 3, baseline: model.baseline,
            rejections: [deny], continuationMixes: [group.mix])
    }
}
