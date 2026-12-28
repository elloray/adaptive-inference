import CoreAI
import Foundation

/// Mutable, unshared state for one active prompt. Only immutable compiled
/// blocks and the admission budget are shared with other sessions.
public actor GraphSession {
    public struct Status: Sendable {
        public let request: RequestClass
        public let position, capacity, reservedBytes: Int
        /// Completed capacity increases and logical bytes moved within Metal.
        public let growths, stateCopyBytes: Int
        public let storage: GraphStateSchema.Storage
        public let continuation: ContinuationDecision?
        public let migrations, migratedBytes: Int
        public let migrationMS: Double
        public let decision: Decision
        public let declined: [String: String]
        public let residency: TensorResidency
    }

    public nonisolated let schema: GraphStateSchema
    public nonisolated let limit: Int
    public private(set) var status: Status?
    public var position: Int { status?.position ?? 0 }
    private let engine: Engine<EditableModel>
    private let goal: Goal?
    private let requestedCapacity: Int?
    private var active: StreamState?
    private var busy = false
    private var serviceMS = 0.0
    private var tracked: OpenRouting.Key?
    private var progress = OpenProgress()

    init(engine: Engine<EditableModel>, capacity: Int?, goal: Goal?) throws {
        guard let compiler = engine.model.streaming else { throw AdaptiveError("graph is not streamable") }
        let limit = capacity ?? compiler.maxRows
        try require((1...compiler.maxRows).contains(limit), "invalid session capacity")
        self.engine = engine
        self.requestedCapacity = capacity
        self.goal = goal
        self.limit = limit
        schema = compiler.schema
    }

    private func publish(_ state: StreamState, _ decision: Decision, for key: RequestClass, declined: [String: String]) {
        active = state
        status = Status(
            request: key, position: state.position, capacity: state.capacity, reservedBytes: state.reservedBytes,
            growths: state.growths, stateCopyBytes: state.stateCopyBytes,
            storage: state.binding.placement.storage, continuation: progress.last,
            migrations: progress.moves, migratedBytes: progress.bytes, migrationMS: progress.elapsed,
            decision: decision, declined: declined,
            residency: state.traffic)
    }

    /// Build a replacement independently. Bad inputs, admission failures and
    /// failed replacements leave the old prompt available for decode.
    /// A declared horizon caps this request, even inside a larger session.
    /// Omit it for an open stream with no prefill-only plan reuse.
    public func prefill(_ input: NDArray, expectedSteps: Int? = nil) async throws -> NDArray {
        try await prefill([engine.model.program.input: input], expectedSteps: expectedSteps)
    }

    public func prefill(_ input: [String: NDArray], expectedSteps: Int? = nil) async throws -> NDArray {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        if engine.tracksPower {
            return try await engine.duringInteractiveStep {
                try await self.start(input, expectedSteps: expectedSteps)
            }
        }
        return try await start(input, expectedSteps: expectedSteps)
    }

    private func start(_ input: [String: NDArray], expectedSteps: Int?) async throws -> NDArray {
        let program = engine.model.program
        let prompt = try program.matrix(input, limit: limit)
        let steps = expectedSteps ?? 0
        try require(steps >= 0 && steps <= limit - prompt.rows, "generation exceeds session capacity")
        let open = expectedSteps == nil && prompt.rows < limit
        let capacity = open ? requestedCapacity : prompt.rows + steps
        let key = RequestClass(
            open ? StreamCompiler.openPhase : StreamCompiler.phase,
            shape: [prompt.rows, prompt.columns], expectedSteps: steps)
        try Task.checkCancellation()
        let (decision, candidate, declined) = try await engine.beginSequence(key, capacity: capacity, goal: goal)
        var state = candidate
        let start = ContinuousClock.now
        let output: NDArray
        do {
            let y = try await state.append(prompt)
            output = try program.array(y)
            try Task.checkCancellation()
        } catch {
            await engine.executionFailed(error, decision: decision, for: key, scope: .session(capacity: capacity))
            throw error
        }
        let prefillMS = milliseconds(.now - start)
        // Failed replacements must not contribute a spurious completion.
        await finishOpen()
        progress = OpenProgress()
        if open, engine.openRouting != nil, decision.route == engine.model.baseline,
            decision.coldStatus == .reference, KVTransfer.supports(schema)
        {
            tracked = OpenRouting.Key(request: key, limit: limit)
        }
        serviceMS = prefillMS
        publish(state, decision, for: key, declined: declined)
        if state.capacity == prompt.rows {
            await engine.completedSequence(key, decision: decision, elapsedMS: serviceMS)
        }
        return output
    }

    /// One row per call. Validate before mutation. After a partial multi-layer
    /// write the entire session must be re-prefilled, never retried in place.
    public func decode(_ token: NDArray) async throws -> NDArray {
        try await decode([engine.model.program.input: token])
    }

    public func decode(_ token: [String: NDArray]) async throws -> NDArray {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        if engine.tracksPower {
            return try await engine.duringInteractiveStep { try await self.advance(token) }
        }
        return try await advance(token)
    }

    private func advance(_ token: [String: NDArray]) async throws -> NDArray {
        guard var state = active, let status else {
            throw AdaptiveError("prefill required before decode")
        }
        let key = status.request
        try require(state.position < state.binding.growthLimit, "session capacity exhausted")
        let program = engine.model.program
        let input = try program.matrix(token, limit: 1)
        try Task.checkCancellation()
        // At a full boundary, give a qualified owner a chance to take
        // over and grow in one copy. Otherwise grow on the current owner.
        var decision = status.decision
        let completed = state.position - key.shape[0]
        if let tracked, let policy = engine.openRouting,
            progress.due(after: completed, atCapacity: state.position == state.capacity) {
            let previous = progress.moves
            (state, progress) = try await policy.reconsider(tracked, model: engine.model, state: state, progress: progress)
            if progress.moves > previous, let offer = progress.last {
                decision = Decision(
                    route: offer.target, requested: decision.requested, objective: .performance,
                    calibrated: false, reason: (decision.requested == .performance ? "" :
                        "power uncalibrated, using latency policy. ") + offer.reason,
                    switched: true, estimatedMS: nil, estimatedMJ: nil)
                decision.transfers = progress.transfers
                publish(state, decision, for: key, declined: status.declined)
            }
        }
        if state.position == state.capacity {
            // Reserve and copy before the first state write. A budget denial
            // leaves the previous prefix intact and can be retried later.
            let live = await engine.streamResources()
            let overlap = try state.grow(resources: live)
            publish(state, decision, for: key, declined: status.declined)
            withExtendedLifetime(overlap) {}
        }
        try Task.checkCancellation()
        do {
            let start = ContinuousClock.now
            let y = try await state.append(input)
            if tracked != nil { progress.completed(ms: milliseconds(.now - start)) }
            let output = try program.array(y)
            try Task.checkCancellation()
            serviceMS += milliseconds(.now - start)
            publish(state, decision, for: key, declined: status.declined)
            if state.position == limit { await finishOpen() }
            if key.expectedSteps > 0 && state.position == key.shape[0] + key.expectedSteps {
                // A sum of completed service intervals excludes user think time.
                // There is no contiguous power window for an interactive call.
                await engine.completedSequence(key, decision: status.decision, elapsedMS: serviceMS)
            }
            return output
        } catch {
            if !state.valid || state.position != status.position {
                let failed = progress.moves > 0 ? tracked : nil
                clear()
                if let failed, !(error is CancellationError) { await engine.openRouting?.decline(failed) }
            }
            await engine.executionFailed(
                error, decision: decision, for: key, scope: .session(capacity: state.capacity))
            throw error
        }
    }

    private func finishOpen() async {
        guard let key = tracked, let status else { return }
        tracked = nil
        await engine.openRouting?.finish(key, steps: status.position - key.request.shape[0], progress: progress)
    }

    private func clear() {
        tracked = nil
        progress = OpenProgress()
        active = nil
        status = nil
        serviceMS = 0
    }

    public func reset() async throws {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        await finishOpen()
        clear()
    }
}

public extension Engine where Model == EditableModel {
    nonisolated func session(capacity: Int? = nil, goal: Goal? = nil) throws -> GraphSession {
        try GraphSession(engine: self, capacity: capacity, goal: goal)
    }
}

public extension ModelHandle {
    /// Query the inferred state contract without allocating state or executing.
    var graphState: GraphStateSchema? {
        switch self {
        case .editable(let engine): return engine.model.summary.state
        case .encoderDecoder(let engine): return engine.model.decoder.summary.state
        case .text(let engine): return engine.model.model.body.stateSchema
        default: return nil
        }
    }

    func session(capacity: Int? = nil, goal: Goal? = nil) throws -> GraphSession {
        guard case .editable(let engine) = self else {
            throw AdaptiveError("expected an editable sequence graph")
        }
        return try engine.session(capacity: capacity, goal: goal)
    }
}
