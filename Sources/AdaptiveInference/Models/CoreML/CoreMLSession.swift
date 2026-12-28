import CoreAI
import Foundation

/// Interactive predictions on one model instance. The caller supplies
/// whatever non-state inputs the model declares, including positions or
/// masks. Only the system's MLState persists across predictions.
public actor CoreMLSession {
    public nonisolated let preference: Preference
    public nonisolated let interface: CoreMLInterface
    private let engine: Engine<CoreMLWorkload>
    private let executor: CoreMLExecutor
    private let id = UUID()
    private var busy = false

    init(_ engine: Engine<CoreMLWorkload>) throws {
        let executor = try engine.model.stateOwner()
        self.engine = engine
        self.executor = executor
        preference = executor.preference
        interface = executor.interface
    }

    deinit {
        let executor = self.executor, id = self.id
        Task { await executor.reset(id) }
    }

    /// Count of successful invocations, including the initial prefill.
    /// Input lengths are model-defined, so this is not a token counter.
    public var calls: Int { get async { await executor.calls(id) } }

    private func predict(_ inputs: [String: NDArray], replacing: Bool) async throws -> [String: NDArray] {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        let executor = self.executor, key = id, budget = engine.model.stateBudget
        let step: @Sendable () async throws -> [String: NDArray] = {
            try await executor.step(inputs, session: key, replacing: replacing, budget: budget)
        }
        if engine.tracksPower { return try await engine.duringInteractiveStep(step) }
        return try await step()
    }

    /// Build and run an independent state. A failed replacement leaves the
    /// previous state usable and requires no replay of prior inputs.
    public func prefill(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        try await predict(inputs, replacing: true)
    }

    public func decode(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        try await predict(inputs, replacing: false)
    }

    /// Await reset for deterministic release of the state reservation.
    public func reset() async throws {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        await executor.reset(id)
    }
}

public extension ModelHandle {
    var coreMLInterface: CoreMLInterface? {
        guard case .coreML(let engine) = self else { return nil }
        return engine.model.interface
    }

    func coreMLSession() throws -> CoreMLSession {
        guard case .coreML(let engine) = self else { throw AdaptiveError("expected a Core ML model") }
        return try CoreMLSession(engine)
    }
}
