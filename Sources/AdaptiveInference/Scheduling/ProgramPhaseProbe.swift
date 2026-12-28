import CoreAI
import Foundation

/// Resolve a single nominated boundary, compare private state with a separate
/// uninterrupted program and remeasure the complete candidate and control.
/// Pass numbers are disjoint from the initial ranking and round-trip checks.
struct ProgramPhaseProbe: Sendable {
    let pair: ProgramPhase.Pair
    let bridge: ProgramTransfer
    let control, reference: Program
    let frames: [ProgramStepShape]
    let probe: ProgramProbe

    struct Result: Sendable {
        let pair: ProgramPhase.Pair
        let bridge: ProgramTransfer
        let traffic: ProgramTransport
        let totalMS, controlMS, handoffMS: Double
        let rounds, requiredBytes: Int

        func phase(steps: Int, preparation: Double) -> ProgramPhase {
            let minimum = ProgramTrial.PhaseComparison.uses(
                control: controlMS, split: totalMS, handoff: handoffMS, preparation: preparation)
            return ProgramPhase(
                bridge: bridge, traffic: traffic,
                comparison: .init(
                    first: pair.prompt, continuation: pair.decode, control: pair.control,
                    steps: steps, rounds: rounds, totalMS: totalMS,
                    controlMS: controlMS, handoffMS: handoffMS, forwardedBytes: traffic.forwarded,
                    copiedBytes: traffic.copied, additionalStateBytes: traffic.additional, minimumUses: minimum),
                requiredBytes: requiredBytes)
        }
    }

    /// The prefill owner is also the fallback if admission for the
    /// continuation is lost. Verify its entire stream independently.
    func compare(
        start: Int, rounds: Int, current: @Sendable () -> Resources,
        check: @Sendable () throws -> Void
    ) async throws -> Result {
        let budget = bridge.budget
        func sequence(_ pass: Int) throws -> SequenceProbe {
            try SequenceProbe(
                probe.input(pass: pass), contract: bridge.contract, program: reference, frames: frames)
        }
        try check()
        if bridge.reference !== reference {
            _ = try await sequence(start).verify(
                reference: reference, startingOn: bridge.reference, budget: budget,
                current: current, check: check)
        }
        let verified = try await sequence(start + 1).verify(
            reference: reference, startingOn: bridge.reference, budget: budget,
            phase: bridge, current: current, check: check)
        let second = try await sequence(start + 2).verify(
            reference: reference, startingOn: bridge.reference, budget: budget,
            phase: bridge, current: current, check: check)
        guard let transport = verified.outbound, second.outbound == transport else {
            throw AdmissionFailure.unavailable
        }
        let required = try ProgramPhase.minimumPeak(bridge, traffic: transport, frames: frames)
        var whole = [Double](), split = [Double](), fence = 0.0
        for round in 0..<rounds {
            try check()
            let sample = try sequence(start + 3 + round)
            // Alternate order. Do not retain both measured executions'
            // state or reuse either measurement as the numerical oracle.
            let (_, truth) = try await sample.measure(reference, budget: budget, current: current, check: check)
            for mixed in [round.isMultiple(of: 2), !round.isMultiple(of: 2)] {
                let (time, result) = try await sample.measure(
                    mixed ? bridge.reference : control, budget: budget, phase: mixed ? bridge : nil,
                    current: current, check: check)
                guard try ProgramResponse.matches(result, truth) else { throw AdmissionFailure.unavailable }
                if mixed {
                    guard time.transport == transport, time.moveMS.isFinite, time.moveMS > 0 else {
                        throw AdmissionFailure.unavailable
                    }
                    split.append(time.total)
                    fence = max(fence, time.moveMS)
                } else { whole.append(time.total) }
            }
        }
        guard ProgramTrial.beats(split, whole), median(split) < median(whole) else {
            throw PhaseRejection.noGain
        }
        return Result(
            pair: pair, bridge: bridge, traffic: transport, totalMS: median(split),
            controlMS: median(whole), handoffMS: fence, rounds: rounds, requiredBytes: required)
    }

    enum PhaseRejection: Error { case noGain }
}
