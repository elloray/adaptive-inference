import CoreAI
import Foundation

/// Shared policy and bounded feedback. Actual state never enters the
/// history, the comparison actor or a model-wide cache.
struct ProgramRouting: Sendable {
    let model: CoreWorkload
    let search: ProgramSearch
    let goal: Goal
    let resources: @Sendable () -> Resources
    let history = ProgramHistory()

    func start(
        reference: ProgramPlacement, contract: SequenceSession.Contract, input: [String: NDArray],
        rawNative: Bool = false
    ) async throws -> (placement: ProgramPlacement, trace: ProgramTrace?) {
        guard let shape = ProgramStepShape.dimensions(input) else { return (reference, nil) }
        var active = contract
        if rawNative, let entry = history.successor(
            first: contract.prefill, prompt: shape, native: contract.native, stateShapes: contract.stateShapes)
        {
            active = .init(
                prefill: contract.prefill, decode: entry, limit: contract.limit,
                native: contract.native, stateShapes: contract.stateShapes)
        }
        let key = ProgramStreamKey(contract: active, prompt: shape)
        var record = history.read(key)
        func opening(_ status: ColdStartStatus, _ reason: String, on owner: ProgramPlacement? = nil)
            -> (ProgramPlacement, ProgramTrace?)
        {
            let chosen = owner ?? reference
            return (chosen, ProgramTrace(
                key: key, plan: record?.plan, initial: chosen.preference, goal: goal,
                reason: reason, status: status))
        }
        if let message = record?.declined { return opening(.declined, message) }
        guard resources().permitsExploration(on: model.identity.hardware) else {
            return opening(.constrained, "power or pressure prevents a preference change")
        }
        if let frames = record?.probeFrames {
            do {
                let plan = try await search.compareStream(
                    model, key: key, frames: frames, current: resources)
                try Task.checkCancellation()
                history.publish(plan, for: key)
                record = history.read(key)
            } catch is CancellationError { throw CancellationError() }
            catch ProbeFailure.unavailable, AdmissionFailure.insufficientMemory {
                return opening(.constrained, "comparison busy or temporarily constrained")
            } catch {
                try Task.checkCancellation()
                let reason = (error as? ProbeFailure)?.rawValue ?? "no safe program comparison for this stream"
                history.decline(key, reason: reason)
                return opening(.declined, reason)
            }
        }
        guard let entry = record, entry.declined == nil, let plan = entry.plan else {
            return opening(.awaitingReuse, "reference until three comparable continuations complete")
        }
        if entry.forecastLimit != nil && !reference.deferred.isEmpty {
            return opening(.reference, "observed growth diverged, price only a qualified prefix")
        }
        if let phase = plan.phase, entry.phaseLosses < 2,
            phase.offer(
                steps: entry.lengths.remaining(after: 0), uses: entry.lengths.projectedUses(after: 0),
                preparation: plan.trial.preparationAndChecksMS, observedMS: entry.phaseMoveMS) != nil {
            let live = resources()
            if live.permitsExploration(on: model.identity.hardware),
                phase.requiredBytes <= min(model.stateBudget.remaining, live.available / 4) {
                var ready = opening(
                    .admitted, "verified first entry, waiting for a matching decode", on: phase.bridge.original)
                ready.1?.phasePending = true
                return ready
            }
        }
        guard let candidate = plan.fresh, let minimum = plan.trial.minimumUses else {
            return opening(.reference, "no stable whole-stream advantage")
        }
        guard entry.lengths.projectedUses(after: 0) >= minimum,
            let steps = entry.lengths.remaining(after: 0), steps >= plan.steps else {
            return opening(.awaitingReuse, "completed work does not yet cover comparison and startup")
        }
        let live = resources()
        guard live.permitsExploration(on: model.identity.hardware),
            let peak = try? candidate.statePeak(plan.frames),
            peak <= model.stateBudget.remaining, peak <= live.available / 4 else {
            return opening(.constrained, "insufficient headroom for alternate program")
        }
        return opening(.admitted, "whole stream passed generated comparisons and reuse gate", on: candidate)
    }

    /// The budget is shared across actors. A competing prefill can use the
    /// available space between selection and reservation. Retry only the
    /// allocation, before any application input has been submitted.
    static func allocate(
        _ selected: ProgramPlacement?, reference: ProgramPlacement, first: String,
        budget: MemoryBudget?, trace: inout ProgramTrace?
    ) throws -> ProgramFrame {
        if let selected, selected.owner !== reference.owner {
            do {
                return try ProgramFrame(selected, first: first, budget: budget)
            } catch AdmissionFailure.insufficientMemory {
                try Task.checkCancellation()
                trace?.initial = reference.preference
                trace?.phasePending = false
                trace?.status = .constrained
                trace?.reason = "alternate reservation lost headroom before submission"
            }
        }
        return try ProgramFrame(reference, first: first, budget: budget)
    }

    /// Called only between completed operations, before binding the next
    /// user's tensors. Failed copies leave the source authoritative.
    func reconsider(
        _ frame: ProgramFrame, trace: inout ProgramTrace, entry: String, shape: [Int]?,
        rawNative: Bool = false
    ) throws -> ProgramFrame {
        if entry != trace.key.contract.decode {
            if rawNative && trace.steps == 0 && trace.plan == nil {
                let c = trace.key.contract
                let actual = SequenceSession.Contract(
                    prefill: c.prefill, decode: entry, limit: c.limit, native: c.native, stateShapes: c.stateShapes)
                trace.key = ProgramStreamKey(contract: actual, prompt: trace.key.prompt)
            } else { trace.compatible = false }
        }
        let done = trace.steps
        if done == 0 && trace.phasePending {
            return try beginContinuation(frame, trace: &trace, shape: shape)
        }
        guard trace.compatible, let plan = trace.plan, let link = plan.bridge, let rates = plan.rates,
            trace.status != .constrained, trace.status != .declined,
            !trace.progress.stopped, done >= trace.progress.nextCheck, trace.progress.moves < 2 else { return frame }
        trace.progress.nextCheck = done + min(32, max(3, done / 2))
        guard let shape, plan.input(after: done + 1) == shape else {
            if done < plan.steps { trace.compatible = false }
            trace.progress.stopped = true
            return frame
        }
        let analysis = ContinuousClock.now
        let outbound = frame.owner === link.reference
        guard outbound || frame.owner === link.candidate,
            let evidence = history.read(trace.key), evidence.plan?.qualification == plan.qualification,
            !outbound || evidence.declined == nil,
            let likely = evidence.lengths.remaining(after: done, nextRequested: true),
            let bytes = try? link.liveBytes(frame.placement),
            plan.state(after: done) == frame.placement.live.shapes else { return frame }
        let checked = plan.growth == nil ? plan.steps : trace.key.contract.limit
        let last = min(checked, evidence.forecastLimit ?? checked)
        let remaining = min(likely, last - done)
        guard remaining > 0, let shapes = plan.state(after: done + remaining),
            let projected = try? link.projectedBytes(shapes),
            let nextShapes = plan.state(after: done + 1), let next = try? link.projectedBytes(nextShapes),
            next >= bytes, projected >= next,
            let prepared = try? link.prepare(frame),
            var offer = rates.offer(
                toDevice: outbound, host: link.reference.preference.rawValue, recent: trace.progress.recent,
                remaining: remaining, bytes: bytes,
                uses: evidence.lengths.projectedUses(after: done),
                observedMS: outbound ? evidence.uploadMS : evidence.downloadMS, projectedBytes: projected,
                transport: prepared.traffic)
        else { return frame }
        offer.afterSteps = done
        trace.progress.last = offer
        let live = resources()
        guard offer.profitable else { return frame }
        guard live.permitsExploration(on: model.identity.hardware) else {
            trace.reason = "power or pressure changed before transfer"
            trace.progress.last?.reason = trace.reason
            return frame
        }
        // Reject even a profitable proposal if the projected live data
        // alone cannot fit. Actual padded reservations remain authoritative.
        let unchanged = bytes - frame.placement.live.updateBytes
        let inUse = link.budget.reserved
        let headroom = link.budget.limit - max(0, inUse - frame.placement.bytes)
        guard projected <= headroom, projected - unchanged <= headroom - projected,
            projected <= live.available / 2 else {
            trace.reason = "projected feedback exceeds current headroom"
            trace.progress.last?.reason = trace.reason
            return frame
        }
        do {
            let moved = try prepared.move(resources: live, nextUpdateBytes: next - unchanged)
            try Task.checkCancellation()
            trace.progress.moved(offer, ms: milliseconds(.now - analysis), after: done)
            trace.progress.stopped = !outbound
            trace.reason = offer.reason
            trace.status = outbound ? .admitted : .reference
            return moved
        } catch is CancellationError { throw CancellationError() }
        catch {
            try Task.checkCancellation()
            if case AdmissionFailure.insufficientMemory = error {
                trace.reason = "insufficient headroom for state transfer, retaining current preference"
                trace.progress.last?.reason = trace.reason
                return frame
            }
            trace.progress.stopped = true
            trace.reason = "state transfer declined before submission"
            trace.progress.last?.reason = trace.reason
            if !(error is AdmissionFailure) { history.decline(trace.key, reason: trace.reason) }
            return frame
        }
    }

    func failed(_ trace: ProgramTrace?, error: any Error) {
        guard let trace, !(error is CancellationError),
            trace.initial.rawValue != model.baseline || trace.progress.moves > 0 else { return }
        if case AdmissionFailure.insufficientMemory = error { return }
        history.decline(trace.key, reason: "alternate program failed during execution")
    }
}
