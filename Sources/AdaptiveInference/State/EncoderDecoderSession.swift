import CoreAI
import Foundation

/// A session owns one immutable source and one mutable decoder state. A
/// replacement has to fit alongside the old session until it succeeds.
public actor EncoderDecoderSession {
    public private(set) var status: GraphSession.Status?
    private let engine: Engine<EncoderDecoder>
    private let goal: Goal?
    private var active: EncoderDecoderState?
    private var busy = false
    private var serviceMS = 0.0

    init(engine: Engine<EncoderDecoder>, goal: Goal?) {
        self.engine = engine
        self.goal = goal
    }

    private func publish(
        _ state: EncoderDecoderState, key: RequestClass, decision: Decision, declined: [String: String]
    ) {
        let decoder = state.decoder
        active = state
        status = GraphSession.Status(
            request: key, position: decoder.position, capacity: decoder.capacity,
            reservedBytes: decoder.reservedBytes + state.activity.retainedBytes, growths: decoder.growths,
            stateCopyBytes: decoder.stateCopyBytes, storage: decoder.binding.placement.storage,
            continuation: nil, migrations: 0, migratedBytes: 0, migrationMS: 0, decision: decision,
            declined: declined, residency: state.residency)
    }

    public var stateCost: ColdStartEstimate.StateCost? {
        guard let status, let state = active, let footprint = try? engine.model.stream.schema.footprint(
            capacity: status.capacity, storage: status.storage) else { return nil }
        return .init(
            owner: state.activity.stateOwner, capacity: status.capacity, stateBytes: status.reservedBytes,
            kvBytes: footprint.kv, kvReadBytes: nil, kvWriteBytes: nil, nativeBytes: nil, feedbackBytes: nil,
            retainedBytes: state.activity.retainedBytes, decodeSteps: state.activity.steps)
    }

    /// Input has source and optional prompt ports only. A declared step
    /// count is a hard limit. Omit it for an independently priced open stream.
    public func prefill(_ input: FunctionInput, expectedSteps: Int? = nil) async throws -> NDArray {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        if engine.tracksPower {
            return try await engine.duringInteractiveStep {
                try await self.start(input, steps: expectedSteps)
            }
        }
        return try await start(input, steps: expectedSteps)
    }

    private func start(_ input: FunctionInput, steps: Int?) async throws -> NDArray {
        let model = engine.model
        let prefix = try model.classify(input)
        try require(prefix.expectedSteps == 0, "prefill does not accept a continuation")
        let begin = ContinuousClock.now
        let values = try model.inputs(input, key: prefix)
        let bindingMS = milliseconds(.now - begin)
        let (key, decision, bound, declined) = try await engine.beginPair(prefix, expectedSteps: steps, goal: goal)
        let scope = ColdScope.session(capacity: key.phase == EncoderDecoder.openEntry ? nil : bound.shape.capacity)
        let start = ContinuousClock.now
        do {
            let first = try await bound.start(values)
            let output = try model.decoder.program.array(first.prefill)
            try Task.checkCancellation()
            serviceMS = bindingMS + milliseconds(.now - start)
            await finish()
            publish(first.state, key: key, decision: decision, declined: declined)
            if key.expectedSteps == 0 && key.phase == EncoderDecoder.entry {
                await engine.completedPair(key, decision: decision, elapsedMS: serviceMS, scope: scope)
            }
            return output
        } catch {
            await engine.executionFailed(error, decision: decision, for: key, scope: scope)
            throw error
        }
    }

    public func decode(_ token: NDArray) async throws -> NDArray {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        if engine.tracksPower {
            return try await engine.duringInteractiveStep { try await self.advance(token) }
        }
        return try await advance(token)
    }

    private func advance(_ token: NDArray) async throws -> NDArray {
        guard let status, var state = active else { throw AdaptiveError("encoder prefill required") }
        let start = ContinuousClock.now
        let program = engine.model.decoder.program
        let row = try program.matrix(token, limit: 1)
        let key = status.request
        let open = key.phase == EncoderDecoder.openEntry
        let scope = ColdScope.session(capacity: open ? nil : state.decoder.capacity)
        try require(state.decoder.position < state.decoder.binding.growthLimit, "decoder limit reached")
        try Task.checkCancellation()
        if state.decoder.position == state.decoder.capacity {
            let resources = await engine.pairResources()
            let overlap = try state.decoder.grow(resources: resources)
            state.activity.stateBytes = state.decoder.reservedBytes
            publish(state, key: key, decision: status.decision, declined: status.declined)
            withExtendedLifetime(overlap) {}
        }
        do {
            let y = try await state.append(row)
            let output = try program.array(y)
            try Task.checkCancellation()
            serviceMS += milliseconds(.now - start)
            publish(state, key: key, decision: status.decision, declined: status.declined)
            if state.activity.steps == key.expectedSteps {
                await engine.completedPair(key, decision: status.decision, elapsedMS: serviceMS, scope: scope)
            }
            return output
        } catch {
            if !state.decoder.valid || state.decoder.position != status.position {
                active = nil
                self.status = nil
            }
            await engine.executionFailed(error, decision: status.decision, for: key, scope: scope)
            throw error
        }
    }

    private func finish() async {
        if let status, let active {
            await engine.finishPair(status.request, decision: status.decision, steps: active.activity.steps)
        }
    }

    public func reset() async throws {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        await finish()
        active = nil
        status = nil
        serviceMS = 0
    }
}

public extension Engine where Model == EncoderDecoder {
    nonisolated func session(goal: Goal? = nil) -> EncoderDecoderSession {
        EncoderDecoderSession(engine: self, goal: goal)
    }
}

public extension ModelHandle {
    func encoderDecoderSession(goal: Goal? = nil) throws -> EncoderDecoderSession {
        guard case .encoderDecoder(let engine) = self else { throw AdaptiveError("expected an encoder-decoder model") }
        return engine.session(goal: goal)
    }
}
