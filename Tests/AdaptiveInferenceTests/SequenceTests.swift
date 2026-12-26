import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

@Test(.enabled(if: hasFixtures)) func reservationAcrossRealSessions() async throws {
    let program = try await Program(asset: fixtures.appending(path: "classifier.aimodel"), preference: .cpu)
    let contract = SequenceSession.Contract(
        prefill: "residual", decode: "residual", limit: 2, links: ["x": "twice"])
    let bytes = try SequenceSession(program: program, contract: contract).stateBytes
    #expect(bytes >= 56 * 4)
    let budget = try MemoryBudget(bytes: bytes)
    let owner = try SequenceSession(program: program, contract: contract, stateBudget: budget)
    let other = try SequenceSession(program: program, contract: contract, stateBudget: budget)
    let input = try ["x": NDArray([Float](repeating: 1, count: 56), [1, 8, 7])]
    await #expect(throws: AdaptiveError.self) { try await owner.prefill([:]) }
    #expect(budget.reserved == 0)
    try await owner.prefill(input)
    #expect(budget.remaining == 0)
    await #expect(throws: AdmissionFailure.self) { try await other.prefill(input) }
    // A replacement needs its own space until the previous prompt can retire.
    await #expect(throws: AdmissionFailure.self) { try await owner.prefill(input) }
    _ = try await owner.decode([:])
    #expect(try await owner.explicitState.tensor("x").values(Float.self) == [Float](repeating: 4, count: 56))
    try await owner.reset()
    try await other.prefill(input)
    #expect(try await other.explicitState.tensor("x").values(Float.self) == [Float](repeating: 2, count: 56))
    try await other.reset()
    #expect(budget.reserved == 0)
}

/// A recurrence unrelated to language models. Feed each previous result into
/// the same public function and stop early on the application's own signal.
@Test(.enabled(if: hasFixtures)) func automaticRecurrentProgram() async throws {
    struct Input: Sendable {
        let start: Float
        let steps: Int
        var stop: Int? = nil
    }
    typealias Sequence = SequenceWorkload<Input, [Float]>
    let asset = try Artifact.open(fixtures.appending(path: "classifier.aimodel"))
    let pool = try ProgramStore()
    func variant(_ id: String, _ unit: Preference, _ capacity: Int, entry: String = "residual")
        -> Sequence.Variant
    {
        Sequence.Variant(
            id: id, artifact: asset, unit: unit,
            contract: .init(prefill: "residual", decode: entry, limit: capacity),
            begin: { input in
                try ["x": NDArray([Float](repeating: input.start, count: 56), [1, 8, 7])]
            },
            next: { input, index, out in
                if index == input.stop { return nil }
                return try ["x": out.tensor("twice")]
            }, finish: { _, _, out in try out.tensor("twice").values(Float.self) })
    }
    let base = variant("base", .cpu, 6)
    let short = variant("short", .gpu, 2)
    let missing = variant("unknown", .cpu, 6, entry: "not-a-function")
    func sequence(_ items: [Sequence.Variant], revision: String = "v1") async throws -> Sequence {
        try await Sequence(revision: revision, baseline: "base", variants: items, store: pool) {
            RequestClass("iterative", shape: [1, 8, 7], expectedSteps: $0.steps)
        }
    }
    let model = try await sequence([base, short, missing])
    #expect(model.failures.keys.sorted() == ["unknown"])
    let reversed = try await sequence([missing, short, base])
    #expect(model.identity == reversed.identity)
    let changed = try await sequence([base, variant("short", .gpu, 3), missing])
    #expect(model.identity != changed.identity)
    let sets = try [1, 4].map { n in
        try CalibrationSet(
            examples: [Input(start: 1, steps: n)], qualification: [Input(start: 2, steps: n)],
            sequenceDigest: "steps-\(n)")
    }
    let plan = try await Calibrator.fit(
        model, sets: sets, minimumMS: 2, warmupMS: 1, minimumWarmups: 1,
        excluded: model.failures
    ) { $0.value == $1.value }
    #expect(plan.observations.count == 9)
    #expect(plan.observations.allSatisfy { $0.route != "short" || $0.request.expectedSteps == 1 })
    let engine = try Adaptive.load(model: reversed, calibration: plan)
    let long = try await engine.run(Input(start: 3, steps: 4))
    #expect(long.output.decodeMS.count == 4 && long.output.prefillMS > 0)
    #expect(long.output.value == [Float](repeating: 96, count: 56))
    #expect(long.receipt.decision.route == "base" && long.receipt.decision.calibrated)
    let early = try await engine.run(Input(start: 4, steps: 4, stop: 1))
    #expect(early.output.decodeMS.count == 1 && early.output.value.first == 16)
    let zero = try await engine.run(Input(start: 5, steps: 0))
    #expect(zero.output.decodeMS.isEmpty && zero.output.value.first == 10 && !zero.receipt.decision.calibrated)
    let forced = try Adaptive.load(model: model, mode: .fixed("short"))
    await #expect(throws: AdaptiveError.self) { try await forced.run(Input(start: 2, steps: 3)) }
    await #expect(throws: AdaptiveError.self) { try await engine.run(Input(start: 1, steps: -1)) }
    await #expect(throws: AdaptiveError.self) { try await engine.run(Input(start: 1, steps: 7)) }
}
