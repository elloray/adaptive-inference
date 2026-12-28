import CoreAI
import Foundation
import Synchronization

/// The route on a live session is its current state owner. A trial records
/// qualified preferences, including alternatives that did not repay setup.
public struct ProgramSessionStatus: Sendable {
    public let decision: Decision
    public let continuation: ContinuationDecision?
    public let comparedSteps: Int?
    public let transferPreference: Preference?
    public let transferableBytes: Int?
    public let measuredOutboundMS, measuredReturnMS: Double?
    public let steps: Int
}

struct ProgramStreamKey: Hashable, Sendable {
    let contract: SequenceSession.Contract
    let prompt: [Int]
}

struct ProgramStepShape: Sendable, Equatable {
    let input: [Int]
    let output: ProgramResponse
    var state: [String: [Int]] = [:]

    static func dimensions(_ inputs: [String: NDArray]) -> [Int]? {
        guard inputs.count <= 256 else { return nil }
        var shape = [Int]()
        for key in inputs.keys.sorted() {
            guard let tensor = inputs[key], tensor.shape.count <= 64,
                tensor.shape.allSatisfy({ $0 > 0 }), shape.count + tensor.shape.count < 4096 else { return nil }
            shape.append(tensor.shape.count + 1)
            shape += tensor.shape
        }
        return shape
    }

    /// The caller already validated names and scalar types against the
    /// program. Construct exactly the same shape key as a closed request.
    static func request(_ frames: [Self]) throws -> (RequestClass, ProgramResponse) {
        guard let first = frames.first, frames.count <= ProgramTrace.maxSteps + 1 else {
            throw AdmissionFailure.unavailable
        }
        var shape = first.input
        var ports = [String: ProgramTensor]()
        for (i, frame) in frames.enumerated() {
            let prefix = i == 0 ? "prefill/" : "decode/\(i - 1)/"
            if i > 0 { shape += frame.input }
            for (name, spec) in frame.output.ports { ports[prefix + name] = spec }
            guard shape.count <= 4096, ports.count <= 512 else { throw AdmissionFailure.unavailable }
        }
        return (RequestClass(NativeSequence.phase, shape: shape, expectedSteps: frames.count - 1),
            ProgramResponse(ports: ports))
    }
}

struct ProgramStreamPlan: Sendable {
    let qualification = UUID()
    let trial: ProgramTrial
    let frames: [ProgramStepShape]
    let fresh: ProgramPlacement?
    let bridge: ProgramTransfer?
    let rates: TransitionRates?
    let growth: ProgramGrowth?
    var phase: ProgramPhase?
    var steps: Int { frames.count - 1 }
}

/// Request-local progress. No history entry retains these arrays' contents
/// beyond dimensions, timings and counts. Session tensors stay in ProgramFrame.
struct ProgramTrace: Sendable {
    static let maxSteps = 8
    var key: ProgramStreamKey
    let plan: ProgramStreamPlan?
    var initial: Preference
    let goal: Goal
    var reason: String
    var status: ColdStartStatus
    var frames = [ProgramStepShape]()
    var steps = 0
    var prefillMS: Double?
    var decodeMS = 0.0
    var progress = OpenProgress()
    var phasePending = false
    var compatible = true
    var recorded = false
    // At most eight signatures survive a request. One scalar also
    // records the last step before a longer tail contradicted the fit.
    var forecastLimit: Int?
    var observedGrowth: ProgramGrowth?

    mutating func record(
        input: [Int]?, output: [String: NDArray], ms: Double, state: [String: [Int]] = [:]
    ) {
        if prefillMS == nil { prefillMS = ms }
        else {
            steps += 1
            decodeMS += ms
            progress.completed(ms: ms)
        }
        guard compatible, let input, let response = ProgramResponse(output), state.count <= 512,
            state.allSatisfy({ $0.key.utf8.count <= 1024 && $0.value.count <= 64 }),
            state.values.reduce(0, { $0 + $1.count }) <= 4096 else {
            compatible = false
            return
        }
        let row = ProgramStepShape(input: input, output: response, state: state)
        if steps <= Self.maxSteps {
            frames.append(row)
            if steps == Self.maxSteps && plan == nil && !state.isEmpty {
                observedGrowth = ProgramGrowth(trace: frames)
            }
        }
        guard forecastLimit == nil else { return }
        if let plan {
            guard !plan.matches(row, at: steps) else { return }
            if steps <= plan.steps {
                compatible = false
                return
            }
            // Too few samples to fit a trend is not evidence against a
            // longer prefix when this request class is qualified again.
            guard plan.growth != nil else {
                progress.stopped = true
                return
            }
        } else {
            guard steps > Self.maxSteps, !state.isEmpty, let last = frames.last,
                observedGrowth?.matches(row, at: steps, extending: last, after: Self.maxSteps) != true
            else { return }
        }
        forecastLimit = steps - 1
        progress.stopped = true
        reason = "unqualified public shape or feedback growth, keeping current preference"
    }

    func report(owner: Preference, placement: ProgramPlacement? = nil) -> ProgramSessionStatus {
        let prefix = goal == .performance ? "" : "power uncalibrated, using latency policy. "
        var decision = Decision(
            route: owner.rawValue, requested: goal, objective: .performance, calibrated: false,
            reason: prefix + (compatible ? reason : "stream shape changed, no further speculative moves"),
            switched: progress.moves > 0, estimatedMS: nil, estimatedMJ: nil)
        decision.coldStatus = status
        decision.programTrial = plan?.trial
        decision.transfers = progress.transfers.isEmpty ? nil : progress.transfers
        let phased = phasePending || progress.transfers.first?.afterSteps == 0
        let bridge = phased ? plan?.phase?.bridge : plan?.bridge
        let liveBytes: Int?
        if let bridge, let placement {
            liveBytes = try? bridge.liveBytes(placement)
        } else { liveBytes = bridge?.logicalBytes }
        return ProgramSessionStatus(
            decision: decision, continuation: progress.last, comparedSteps: plan?.steps,
            transferPreference: bridge?.candidate.preference, transferableBytes: liveBytes,
            measuredOutboundMS: phased ? plan?.phase?.comparison.handoffMS : plan?.rates?.uploadMS,
            measuredReturnMS: phased ? nil : plan?.rates?.downloadMS, steps: steps)
    }
}

/// A bounded, per-engine ledger. Locking covers only value updates, never a
/// specialization, device call or state copy. A dropped session can publish
/// a final length synchronously without handing out its mutable state.
final class ProgramHistory: Sendable {
    struct Entry: Sendable {
        var lengths = ContinuationHistory()
        var frames = [ProgramStepShape]()
        var plan: ProgramStreamPlan?
        var declined: String?
        var reference = [(prefill: Double, step: Double)]()
        var uploadMS: Double?
        var downloadMS: Double?
        var losses = 0
        var phaseLosses = 0
        var phaseMoveMS: Double?
        var forecastLimit: Int?

        var probeFrames: [ProgramStepShape]? {
            guard declined == nil, plan == nil, frames.count >= 2,
                let likely = lengths.remaining(after: 0, nextRequested: true) else { return nil }
            return Array(frames.prefix(1 + min(likely, ProgramTrace.maxSteps)))
        }
    }

    private struct Book: Sendable {
        var entries = [ProgramStreamKey: Entry]()
        var order = [ProgramStreamKey]()
    }
    private let book = Mutex(Book())

    func read(_ key: ProgramStreamKey) -> Entry? { book.withLock { $0.entries[key] } }

    /// The caller of a raw native session chooses the first entry. Learn
    /// its successor only from completed, unambiguous entry sequences.
    func successor(
        first: String, prompt: [Int], native: Set<String>, stateShapes: [String: [Int]] = [:]
    ) -> String? {
        book.withLock { book in
            var names = Set<String>()
            for (key, entry) in book.entries where key.prompt == prompt && key.contract.prefill == first
                && key.contract.native == native && key.contract.stateShapes == stateShapes
                && key.contract.links.isEmpty
                && key.contract.retained.isEmpty && entry.frames.count >= 2 {
                names.insert(key.contract.decode)
            }
            return names.count == 1 ? names.first : nil
        }
    }

    func publish(_ plan: ProgramStreamPlan, for key: ProgramStreamKey) {
        book.withLock { book in
            guard var entry = book.entries[key], entry.declined == nil, entry.plan == nil,
                entry.probeFrames == plan.frames else { return }
            entry.plan = plan
            entry.phaseMoveMS = nil
            entry.phaseLosses = 0
            entry.uploadMS = nil
            entry.downloadMS = nil
            book.entries[key] = entry
        }
    }

    func decline(_ key: ProgramStreamKey, reason: String) {
        book.withLock { $0.entries[key]?.declined = reason }
    }

    func finish(_ trace: ProgramTrace, reference: Preference) {
        guard !trace.recorded, let prefillMS = trace.prefillMS, prefillMS > 0,
            prefillMS.isFinite, trace.decodeMS.isFinite, trace.status != .constrained else { return }
        let key = trace.key
        book.withLock { book in
            if book.entries[key] == nil {
                if book.order.count == 8 { book.entries.removeValue(forKey: book.order.removeFirst()) }
                book.order.append(key)
            }
            var entry = book.entries[key] ?? Entry()
            defer { book.entries[key] = entry }
            guard trace.compatible, !trace.frames.isEmpty,
                zip(entry.frames, trace.frames).allSatisfy({ $0 == $1 })
            else {
                entry.declined = "varying stream interface at a shared prompt shape"
                return
            }
            if trace.frames.count > entry.frames.count { entry.frames = trace.frames }
            entry.lengths.record(trace.steps)
            if let limit = trace.forecastLimit {
                entry.forecastLimit = min(entry.forecastLimit ?? limit, limit)
            }
            if let plan = entry.plan, plan.steps < ProgramTrace.maxSteps,
                let likely = entry.lengths.remaining(after: 0, nextRequested: true),
                min(likely, ProgramTrace.maxSteps) >= max(3, 2 * plan.steps) {
                // A short-only comparison missed mature decode behavior.
                // Requalify a longer prefix under the same engine-wide cap.
                entry.plan = nil
            }
            let progress = trace.progress
            // A prompt alone informs the length distribution. It says
            // nothing about the latency of a continuation never requested.
            if trace.phasePending && trace.steps == 0 { return }
            if let plan = trace.plan, plan.qualification != entry.plan?.qualification { return }
            if trace.initial == reference && progress.moves == 0 {
                if trace.steps > 0 {
                    entry.reference.append((prefillMS, trace.decodeMS / Double(trace.steps)))
                    if entry.reference.count > 5 { entry.reference.removeFirst() }
                }
                return
            }
            if progress.transfers.first?.afterSteps == 0, let phase = trace.plan?.phase {
                // Charge the actual one-time handoff and compare a matching
                // length with the fastest intact control when available.
                entry.phaseMoveMS = progress.elapsed
                guard entry.reference.count >= 3 else { return }
                var projected = median(entry.reference.map { $0.prefill + Double(trace.steps) * $0.step })
                if trace.steps == phase.comparison.steps {
                    projected = min(projected, phase.comparison.controlMS)
                }
                let spent = prefillMS + progress.elapsed + trace.decodeMS
                entry.phaseLosses = spent >= 0.97 * projected ? entry.phaseLosses + 1 : 0
                return
            }
            let projected: Double
            let spent: Double
            if progress.moves > 0, let prior = progress.priorMS {
                if trace.initial != reference || progress.moves == 2 {
                    entry.downloadMS = progress.transfers.last?.movedMS
                    entry.declined = "returned to reference after a live slowdown"
                    return
                }
                entry.uploadMS = progress.elapsed
                projected = Double(progress.afterSteps) * prior
                spent = progress.elapsed + progress.afterMS
            } else {
                guard entry.reference.count >= 3 else { return }
                projected = median(entry.reference.map { $0.prefill + Double(trace.steps) * $0.step })
                spent = prefillMS + trace.decodeMS
            }
            entry.losses = spent >= 0.97 * projected ? entry.losses + 1 : 0
            if entry.losses >= 2 { entry.declined = "recent service did not repay the new owner" }
        }
    }
}
