import Foundation

/// A split is nominated from complementary phase times, then timed again as
/// one complete stream. Only the latter timings can enter a routing decision.
extension ProgramTrial {
    public struct PhaseComparison: Codable, Sendable {
        public let first, continuation, control: Preference
        public let steps, rounds: Int
        public let totalMS, controlMS, handoffMS: Double
        public let forwardedBytes, copiedBytes, additionalStateBytes: Int
        public let minimumUses: Int?

        /// The paired totals already include the transition. Add headroom
        /// for a slow fence and require the comparison itself to amortize.
        static func uses(control: Double, split: Double, handoff: Double, preparation: Double) -> Int? {
            guard [control, split, handoff, preparation].allSatisfy({ $0.isFinite && $0 > 0 }),
                handoff <= split else { return nil }
            let margin = control - split - 0.5 * handoff
            guard margin > 0 else { return nil }
            let needed = 1.5 * preparation / margin
            guard needed.isFinite && needed < 4096 else { return nil }
            return max(3, Int(needed) + 1)
        }
    }
}

/// A program may expose an encoder and decoder or simply two connected
/// entry points. Do not infer a phase split from a model or port name.
struct ProgramPhase: Sendable {
    struct Sample: Sendable {
        let promptMS, decodeMS: Double
        var moveMS = 0.0
        var transport: ProgramTransport?
        var total: Double { promptMS + decodeMS + moveMS }
    }

    struct Pair: Equatable, Sendable {
        let prompt, decode, control: Preference
        var label: String { "phase/" + prompt.rawValue + "/" + decode.rawValue }

        static func propose(_ samples: [Preference: [Sample]]) -> Pair? {
            let units = samples.keys.sorted { $0.rawValue < $1.rawValue }
            guard units.count > 1, let rounds = samples.values.first?.count, rounds >= 4,
                samples.values.allSatisfy({ rows in
                    rows.count == rounds && rows.allSatisfy {
                        $0.promptMS > 0 && $0.decodeMS > 0 && $0.total.isFinite && $0.moveMS == 0
                    }
                }) else { return nil }
            let whole = samples.mapValues { $0.map(\.total) }
            guard let control = units.min(by: { median(whole[$0]!) < median(whole[$1]!) }) else { return nil }
            var best: Pair?
            var fastest = median(whole[control]!)
            for a in units {
                for b in units where a != b {
                    let optimistic = zip(samples[a]!, samples[b]!).map { $0.promptMS + $1.decodeMS }
                    let cost = median(optimistic)
                    guard cost < fastest, ProgramTrial.beats(optimistic, whole[control]!) else { continue }
                    best = Pair(prompt: a, decode: b, control: control)
                    fastest = cost
                }
            }
            return best
        }
    }

    let bridge: ProgramTransfer
    let traffic: ProgramTransport
    let comparison: ProgramTrial.PhaseComparison

    /// Compute the descriptor lower bound once during qualification. Live
    /// preparation checks actual padding and atomically acquires each lease.
    let requiredBytes: Int

    static func minimumPeak(
        _ bridge: ProgramTransfer, traffic: ProgramTransport, frames: [ProgramStepShape]
    ) throws -> Int {
        guard frames.count >= 2 else { throw AdmissionFailure.unavailable }
        let a = try bridge.original.statePeak(frames), b = try bridge.alternate.statePeak(frames)
        let prompt = try bridge.original.resolving(frames[0].state, decoding: false)
        let target = try bridge.alternate.resolving(frames[0].state, decoding: false)
        let next = try bridge.alternate.resolving(frames[1].state, decoding: true, previous: target.live)
        let write = max(next.live.feedback, target.live.feedback)
        guard traffic.additional >= 0, traffic.additional <= Int.max - prompt.bytes,
            write <= Int.max - prompt.bytes - traffic.additional else { throw AdmissionFailure.insufficientMemory }
        return max(a, b, prompt.bytes + traffic.additional + write)
    }

    /// Take the lower continuation quantile. Short or infrequently repeated
    /// runs cannot pay for an unobserved tail.
    func offer(steps: Int?, uses: Int, preparation: Double, observedMS: Double?) -> ContinuationDecision? {
        let rate = comparison
        guard let minimum = rate.minimumUses, uses >= minimum, let steps, steps >= rate.steps else { return nil }
        let setup = preparation / Double(uses)
        let decision = ContinuationDecision(
            target: rate.continuation.rawValue, remaining: rate.steps, logicalBytes: traffic.logical,
            forwardedBytes: traffic.forwarded, copiedBytes: traffic.copied, additionalStateBytes: traffic.additional,
            estimatedMoveMS: max(observedMS ?? 0, rate.handoffMS) + setup,
            estimatedSavingMS: rate.controlMS - rate.totalMS + rate.handoffMS,
            amortizedCheckMS: setup, afterSteps: 0,
            reason: "independently timed two-phase stream beat the intact control including handoff")
        return decision.profitable ? decision : nil
    }
}

extension ProgramRouting {
    /// The caller still owns the original frame. Commit the tentative one
    /// only after the actual decode succeeds. There is no replay or second
    /// mid-stream transfer on a one-way phase qualification.
    func beginContinuation(
        _ frame: ProgramFrame, trace: inout ProgramTrace, shape: [Int]?
    ) throws -> ProgramFrame {
        let start = ContinuousClock.now
        trace.phasePending = false
        trace.progress.stopped = true
        trace.reason = "phase boundary changed, retaining the first owner"
        guard trace.compatible, let plan = trace.plan, let phase = plan.phase,
            frame.owner === phase.bridge.reference, let shape, plan.input(after: 1) == shape,
            plan.state(after: 0) == frame.placement.live.shapes,
            let record = history.read(trace.key), record.declined == nil, record.phaseLosses < 2,
            record.plan?.qualification == plan.qualification,
            let offer = phase.offer(
                steps: record.lengths.remaining(after: 0, nextRequested: true),
                uses: record.lengths.projectedUses(after: 0), preparation: plan.trial.preparationAndChecksMS,
                observedMS: record.phaseMoveMS)
        else { return frame }
        trace.progress.last = offer
        let live = resources()
        let budget = phase.bridge.budget
        let room = budget.limit - max(0, budget.reserved - frame.placement.bytes)
        guard live.permitsExploration(on: model.identity.hardware),
            phase.requiredBytes <= min(room, live.available / 4) else {
            trace.reason = "insufficient headroom at the phase boundary"
            trace.progress.last?.reason = trace.reason
            return frame
        }
        do {
            let prepared = try phase.bridge.prepare(frame)
            guard prepared.traffic == phase.traffic, let next = plan.state(after: 1) else {
                trace.reason = "live phase transport differs from the verified boundary"
                trace.progress.last?.reason = trace.reason
                return frame
            }
            let bytes = try phase.bridge.projectedBytes(next)
            guard bytes >= prepared.traffic.logical else { throw AdmissionFailure.unavailable }
            let provision = bytes - (prepared.traffic.logical - frame.placement.live.updateBytes)
            let result = try prepared.move(resources: live, nextUpdateBytes: provision)
            try Task.checkCancellation()
            trace.progress.moved(offer, ms: milliseconds(.now - start), after: 0)
            trace.reason = offer.reason
            return result
        } catch is CancellationError { throw CancellationError() }
        catch {
            try Task.checkCancellation()
            trace.reason = "phase transfer unavailable before submission, keeping the verified initial owner"
            trace.progress.last?.reason = trace.reason
            return frame
        }
    }
}
