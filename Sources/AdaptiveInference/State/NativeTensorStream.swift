import CoreAI
import Synchronization

/// Defer session creation until public tensors identify the first entry
/// or supply a model-labelled extent. The committed owner survives a failed
/// prompt replacement, including a failed change of batch size.
actor NativeTensorStream {
    private enum Active: Sendable {
        case raw(NativeGraphSession)
        case sequence(SequenceSession)
    }

    private let engine: Engine<CoreWorkload>
    private nonisolated let reference: Program
    private nonisolated let active = Mutex<Active?>(nil)
    private var busy = false
    private nonisolated var current: Active? { active.withLock { $0 } }

    nonisolated var preference: Preference {
        switch current {
        case .raw(let session)?: session.preference
        case .sequence(let session)?: session.preference
        case nil: reference.preference
        }
    }

    nonisolated var stateCost: ColdStartEstimate.StateCost? {
        switch current {
        case .raw(let session)?: session.stateCost
        case .sequence(let session)?: session.stateCost
        case nil: nil
        }
    }

    nonisolated var dynamicStateShapes: [String: [Int]] {
        guard case .sequence(let session)? = current else { return [:] }
        return session.dynamicStateShapes
    }

    var status: ProgramSessionStatus? {
        get async {
            switch current {
            case .raw(let session)?: return await session.status
            case .sequence(let session)?: return await session.status
            case nil: return nil
            }
        }
    }

    init(_ engine: Engine<CoreWorkload>) throws {
        let program = try engine.model.stateOwner()
        guard program.descriptors.values.contains(where: { !$0.stateNames.isEmpty }) else {
            throw AdaptiveError("no loaded native stateful function")
        }
        self.engine = engine
        reference = program
    }

    private func identify(_ inputs: [String: NDArray], after owner: NativeGraphSession?) throws -> String {
        let matches = reference.descriptors.filter { name, descriptor in
            guard !descriptor.stateNames.isEmpty,
                (try? reference.validateInputs(name, inputs: inputs)) != nil else { return false }
            return owner?.acceptsState(of: descriptor) ?? true
        }
        guard matches.count == 1, let name = matches.keys.first else {
            throw AdaptiveError("ambiguous or unmatched stateful inputs, use nativeSession(startingAt:) and call(_:)")
        }
        return name
    }

    func submit(_ inputs: [String: NDArray], replacing: Bool) async throws -> [String: NDArray] {
        guard !busy else { throw AdmissionFailure.busy }
        try Task.checkCancellation()
        busy = true
        defer { busy = false }
        if !replacing {
            switch current {
            case .sequence(let session)?: return try await session.decode(inputs)
            case .raw(let session)?:
                let entry = try identify(inputs, after: session)
                return try await session.call(FunctionInput(entry, inputs))
            case nil: throw AdaptiveError("prompt required")
            }
        }

        let model = ModelHandle.graph(engine)
        if let sequence = engine.model.declared, let binding = sequence.binding {
            let c = sequence.contract
            try reference.validateInputs(c.prefill, inputs: inputs, suppliedBySession: c.zeroed)
            let pinned = try binding.bind(c, shapes: inputs.mapValues(\.shape))
            let session = try model.sequenceSession(pinned)
            let result = try await session.prefill(inputs)
            active.withLock { $0 = .sequence(session) }
            return result
        }

        let entry = try identify(inputs, after: nil)
        var shapes = [String: [Int]]()
        if engine.model.programInference.unresolvedStarts.contains(entry),
            let interface = reference.interface, let fn = interface.functions[entry] {
            let c = SequenceSession.Contract(prefill: entry, decode: entry, limit: 1, native: Set(fn.states.keys))
            if let binding = ProgramPromptBinding(c, in: interface, facts: reference.facts) {
                shapes = try binding.bind(c, shapes: inputs.mapValues(\.shape)).stateShapes
            }
        }
        let session = try model.nativeSession(startingAt: entry, stateShapes: shapes)
        let result = try await session.call(FunctionInput(entry, inputs))
        active.withLock { $0 = .raw(session) }
        return result
    }

    func reset() async throws {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        switch current {
        case .raw(let session)?: try await session.reset()
        case .sequence(let session)?: try await session.reset()
        case nil: break
        }
        active.withLock { $0 = nil }
    }
}
