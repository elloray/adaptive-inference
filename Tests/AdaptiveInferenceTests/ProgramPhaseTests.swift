import CoreAI
import Foundation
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
    let phase = ProgramPhaseProbe.Result(
        pair: .init(prompt: .cpu, decode: .system, control: .cpu), bridge: bridge, traffic: traffic,
        totalMS: 5, controlMS: 8, handoffMS: 2, rounds: 4
    ).phase(steps: 2, preparation: 8)
    #expect(!phase.fits(frames, room: 0))
    #expect(phase.fits(frames, room: budget.remaining))
    #expect(phase.offer(steps: 1, uses: 100, preparation: 8, observedMS: nil) == nil)
    #expect(phase.offer(steps: 2, uses: 6, preparation: 8, observedMS: nil) == nil)
    #expect(phase.offer(steps: 2, uses: 100, preparation: 8, observedMS: 6) == nil)
    let offer = try #require(phase.offer(steps: 2, uses: 7, preparation: 8, observedMS: nil))
    var progress = OpenProgress()
    progress.moved(offer, ms: 1, after: 0)
    #expect(progress.priorMS == nil && progress.moves == 1 && progress.transfers[0].afterSteps == 0)
    #expect(budget.reserved == 0)
}
