import CoreAI
import Foundation
import Synchronization
import Testing
@testable import AdaptiveInference

@Test func phaseProposalRequiresComplementaryProgramsAndAnIntactControl() {
    func sample(_ prompt: Double, _ decode: Double) -> [ProgramPhase.Sample] {
        Array(repeating: .init(promptMS: prompt, decodeMS: decode), count: 4)
    }
    let a = sample(1, 10), b = sample(8, 1)
    let pair = ProgramPhase.Pair.propose([.ane: a, .gpu: b, .cpu: sample(5, 5)])
    #expect(pair?.prompt == .ane && pair?.decode == .gpu && pair?.control == .gpu)
    let reversed = ProgramPhase.Pair.propose([.gpu: a, .ane: b])
    #expect(reversed?.prompt == .gpu && reversed?.decode == .ane)
    #expect(ProgramPhase.Pair.propose([.gpu: a]) == nil)
    #expect(ProgramPhase.Pair.propose([.ane: a, .gpu: b, .cpu: sample(1, 1)]) == nil)
    #expect(ProgramPhase.Pair.propose([.cpu: sample(1, 1), .gpu: sample(0.95, 1.1)]) == nil)
    #expect(ProgramPhase.Pair.propose([.cpu: sample(.nan, 2), .gpu: b]) == nil)
    #expect(ProgramPhase.Pair.propose([.cpu: Array(a.prefix(3)), .gpu: b]) == nil)
}

@Test func phaseReuseIncludesMeasuredFenceAndPreparation() {
    typealias Comparison = ProgramTrial.PhaseComparison
    #expect(Comparison.uses(control: 8, split: 7, handoff: 2, preparation: 1) == nil)
    #expect(Comparison.uses(control: 8, split: 9, handoff: 1, preparation: 1) == nil)
    #expect(Comparison.uses(control: 8, split: 5, handoff: 2, preparation: 8) == 7)
    #expect(Comparison.uses(control: 8, split: 5, handoff: 2, preparation: .infinity) == nil)
}

@Test(.enabled(if: hasFixtures)) func firstDecodeCanChangeOwnerWithoutPriorStepTimings() async throws {
    let asset = try Artifact.open(fixtures.appending(path: "feedback.aimodel"))
    let contract = try #require(try asset.resolvedSequence())
    let store = try ProgramStore()
    let a = try await store.open(asset, preference: .cpu).program
    let b = try await store.open(asset, preference: .system).program
    let budget = try MemoryBudget(bytes: 1 << 20)
    let bridge = try ProgramTransfer(reference: a, candidate: b, contract: contract, budget: budget)
    let x = try NDArray([Float](repeating: 3, count: 4), [1, 4])
    let response = try #require(ProgramResponse(["y": x]))
    let shape = try #require(ProgramStepShape.dimensions(["x": x]))
    let input = FunctionInput.recurrent(prefill: ["x": x], decode: [["x": x], ["x": x]])
    let frames = Array(repeating: ProgramStepShape(input: shape, output: response), count: 3)
    let probe = try SequenceProbe(input, contract: contract, program: a, frames: frames)
    let checked = try await probe.verify(
        reference: a, startingOn: a, budget: budget, phase: bridge,
        current: { .current() }, check: {})
    let traffic = try #require(checked.outbound)
    #expect(traffic.logical == 16 && traffic.copied + traffic.forwarded == 16)
    let required = try ProgramPhase.minimumPeak(bridge, traffic: traffic, frames: frames)
    let phase = ProgramPhaseProbe.Result(
        pair: .init(prompt: .cpu, decode: .system, control: .cpu), bridge: bridge, traffic: traffic,
        totalMS: 5, controlMS: 8, handoffMS: 2, rounds: 4, requiredBytes: required
    ).phase(steps: 2, preparation: 8)
    #expect(phase.requiredBytes >= bridge.original.bytes + traffic.additional)
    #expect(phase.requiredBytes <= budget.remaining)
    #expect(phase.offer(steps: 1, uses: 100, preparation: 8, observedMS: nil) == nil)
    #expect(phase.offer(steps: 2, uses: 6, preparation: 8, observedMS: nil) == nil)
    #expect(phase.offer(steps: 2, uses: 100, preparation: 8, observedMS: 6) == nil)
    let offer = try #require(phase.offer(steps: 2, uses: 7, preparation: 8, observedMS: nil))
    var progress = OpenProgress()
    progress.moved(offer, ms: 1, after: 0)
    #expect(progress.priorMS == nil && progress.moves == 1 && progress.transfers[0].afterSteps == 0)
    #expect(budget.reserved == 0)
}

private final class PhaseResources: Sendable {
    let value: Mutex<Resources>
    init(_ initial: Resources) { value = Mutex(initial) }
}

@Test(.enabled(if: configuration["ADAPTIVE_GROWING_MODEL"] != nil))
func publicSequenceEntrySwitchesOnlyOnAQualifiedFirstDecode() async throws {
    let path = try #require(configuration["ADAPTIVE_GROWING_MODEL"])
    let asset = try Artifact.open(URL(fileURLWithPath: path))
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let store = try ProgramStore()
    let handle = try await Adaptive.load(
        model: asset.url, goal: .energy, options: .init(programStore: store, plans: PlanDirectory(dir)))
    guard case .graph(let original) = handle else { Issue.record("expected one asset"); return }
    let model = original.model, hardware = original.model.identity.hardware
    guard !hardware.lowPower else { return }
    let resources = PhaseResources(simulated(hardware, free: 128 << 20))
    let engine = try Engine(model, goal: .energy, resources: { resources.value.withLock { $0 } })
    let automatic = ModelHandle.graph(engine)
    let history = try #require(engine.programRouting?.history)
    let contract = try #require(automatic.sequenceContract)
    #expect(contract.prefill != contract.decode)
    let base = try model.stateOwner()
    let target: Preference = base.preference == .cpu ? .system : .cpu
    let other = try await store.open(asset, preference: target).program
    let bridge = try ProgramTransfer(
        reference: base, candidate: other, contract: contract, budget: model.stateBudget)
    let prompt = try ["x": NDArray([Float](repeating: 1, count: 16), [1, 4, 4])]
    let row = try ["x": NDArray([Float](repeating: 2, count: 4), [1, 1, 4])]
    let session = try automatic.sequenceSession()
    for _ in 0..<3 {
        _ = try await session.prefill(prompt)
        _ = try await session.decode(row)
        _ = try await session.decode(row)
        try await session.reset()
    }
    let key = ProgramStreamKey(contract: contract, prompt: try #require(ProgramStepShape.dimensions(prompt)))
    let frames = try #require(history.read(key)?.probeFrames)
    let probe = try SequenceProbe(
        .recurrent(prefill: prompt, decode: [row, row]), contract: contract, program: base, frames: frames)
    let checked = try await probe.verify(
        reference: base, startingOn: base, budget: model.stateBudget, phase: bridge,
        current: { resources.value.withLock { $0 } }, check: {})
    let traffic = try #require(checked.outbound)
    // Synthetic policy fixture only. No timing comparison depends on the
    // machine running this test. All tensor inputs and outputs are real.
    let phase = ProgramPhaseProbe.Result(
        pair: .init(prompt: base.preference, decode: target, control: base.preference),
        bridge: bridge, traffic: traffic, totalMS: 5, controlMS: 10, handoffMS: 1, rounds: 4,
        requiredBytes: try ProgramPhase.minimumPeak(bridge, traffic: traffic, frames: frames)
    ).phase(steps: 2, preparation: 1)
    let trial = ProgramTrial(
        reference: base.preference.rawValue, selected: nil, mediansMS: [:], rejected: [:],
        preparationAndChecksMS: 1, minimumUses: nil, rounds: 4, phases: phase.comparison)
    history.publish(
        ProgramStreamPlan(
            trial: trial, frames: frames, fresh: nil, bridge: nil, rates: nil,
            growth: ProgramGrowth(trace: frames), phase: phase), for: key)
    let reference = try SequenceSession(program: base, contract: contract)
    _ = try await reference.prefill(prompt)
    _ = try await session.prefill(prompt)
    #expect(session.preference == base.preference)
    for _ in 0..<2 {
        let expected = try await reference.decode(row)
        let actual = try await session.decode(row)
        #expect(try ProgramResponse.matches(actual, expected))
        #expect(session.preference == target)
    }
    let status = try #require(await session.status)
    #expect(status.decision.transfers?.count == 1 && status.continuation?.afterSteps == 0)
    #expect(status.decision.requested == .energy && status.decision.objective == .performance)
    #expect(status.decision.estimatedMJ == nil)
    try await session.reset()

    _ = try await session.prefill(prompt)
    resources.value.withLock { $0 = simulated(hardware, free: 128 << 20, pressure: 2) }
    _ = try await session.decode(row)
    #expect(session.preference == base.preference)
    #expect(await session.status?.decision.switched == false)
    try await session.reset()
    #expect(model.stateBudget.reserved == 0)
}
