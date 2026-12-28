import CoreAI
import Synchronization

/// A native model may expose several stateful functions without declaring
/// which one starts a stream. The caller supplies the phase. Resolve only
/// uniquely identifiable tensor interfaces, never names or semantic roles.
actor NativeTensorStream {
    private let engine: Engine<CoreWorkload>
    private nonisolated let reference: Program
    private nonisolated let active = Mutex<NativeGraphSession?>(nil)
    private var busy = false
    private nonisolated var current: NativeGraphSession? { active.withLock { $0 } }

    nonisolated var preference: Preference { current?.preference ?? reference.preference }
    nonisolated var stateCost: ColdStartEstimate.StateCost? { current?.stateCost }
    var status: ProgramSessionStatus? { get async { await current?.status } }

    init(_ engine: Engine<CoreWorkload>) throws {
        let program = try engine.model.stateOwner()
        guard program.descriptors.values.contains(where: { !$0.stateNames.isEmpty }) else {
            throw AdaptiveError("no loaded native stateful function")
        }
        self.engine = engine
        reference = program
    }

    private func identify(_ inputs: [String: NDArray], after first: String?) throws -> String {
        let matches = reference.descriptors.filter { name, descriptor in
            guard !descriptor.stateNames.isEmpty,
                (try? reference.validateInputs(name, inputs: inputs)) != nil else { return false }
            guard let first else { return true }
            guard let prior = reference.descriptors[first],
                Set(prior.stateNames) == Set(descriptor.stateNames) else { return false }
            for state in prior.stateNames {
                guard case .ndArray(let a) = prior.stateDescriptor(of: state),
                    case .ndArray(let b) = descriptor.stateDescriptor(of: state), a == b else { return false }
            }
            return true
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
        let owner: NativeGraphSession
        let entry: String
        if replacing {
            entry = try identify(inputs, after: nil)
            owner = try ModelHandle.graph(engine).nativeSession(startingAt: entry)
        } else {
            guard let existing = current else { throw AdaptiveError("prompt required") }
            owner = existing
            entry = try identify(inputs, after: owner.firstEntry)
        }
        let result = try await owner.call(FunctionInput(entry, inputs))
        if replacing {
            // Keep the previous state usable until the new prefill completes.
            active.withLock { $0 = owner }
        }
        return result
    }

    func reset() async throws {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try await current?.reset()
        active.withLock { $0 = nil }
    }
}
