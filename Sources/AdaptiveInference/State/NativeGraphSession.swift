import CoreAI
import Foundation

/// Mutable, descriptor-defined Core AI state. No attempt is made to infer a
/// KV layout, mask, token position or explicit input/output feedback link from
/// names. The model remains responsible for the meaning of its native state.
public actor NativeGraphSession {
    public nonisolated let firstEntry: String
    public nonisolated let preference: Preference
    public nonisolated let stateNames: [String]
    /// Descriptor minimum, and the live reservation after lazy allocation.
    public nonisolated let stateBytes: Int
    public nonisolated var stateCost: ColdStartEstimate.StateCost {
        .init(
            owner: .coreAI(preference), capacity: nil, stateBytes: stateBytes, kvBytes: nil,
            kvReadBytes: nil, kvWriteBytes: nil, nativeBytes: stateBytes, feedbackBytes: 0,
            retainedBytes: 0, decodeSteps: nil)
    }
    public var reservedBytes: Int { state == nil ? 0 : stateBytes }
    public private(set) var calls = 0
    public private(set) var valid = true
    private let program: Program
    private let budget: MemoryBudget
    private let meteredOwner: Engine<CoreWorkload>?
    private var state: ProgramState?
    private var busy = false

    init(
        program: Program, startingAt first: String?, budget: MemoryBudget,
        meteredOwner: Engine<CoreWorkload>? = nil
    ) throws {
        self.meteredOwner = meteredOwner
        let mutable = program.descriptors.filter { !$0.value.stateNames.isEmpty }
        let name = first ?? (mutable.count == 1 ? mutable.keys.first : nil)
        guard let name, let descriptor = mutable[name] else {
            throw AdaptiveError("select a native stateful start entry")
        }
        self.program = program
        self.budget = budget
        firstEntry = name
        preference = program.preference
        stateNames = descriptor.stateNames.sorted()
        stateBytes = try program.stateBytes(for: name)
    }

    /// Forecast a fresh start at the pinned entry. Do not assume a
    /// continuation shape or treat every native buffer as an attention cache.
    public nonisolated func estimatePlacement(
        for input: FunctionInput, resources: Resources = .current()
    ) throws -> ColdStartEstimate {
        guard input.entry == firstEntry, let descriptor = program.descriptors[firstEntry] else {
            throw AdmissionFailure.unavailable
        }
        guard stateBytes <= budget.remaining else { throw AdmissionFailure.insufficientMemory }
        try program.validateInputs(firstEntry, inputs: input.tensors)
        let names = descriptor.inputNames.sorted()
        let key = try input.request(ordered: names)
        let bill = try ProgramCosts.function(
            program, entry: firstEntry, route: preference.rawValue,
            shape: key.shape, names: names, native: stateCost)
        return try ProgramCosts.snapshot(bill, hardware: .current(), resources: resources)
            .rank(resources: resources, uses: 1)
    }

    /// The first call creates zero-initialized NDArrays. Subsequent entries
    /// must have identical state descriptors. Program.run enforces both the
    /// identity of the owner and every tensor ABI before dispatch.
    public func call(_ input: FunctionInput) async throws -> [String: NDArray] {
        guard !busy else { throw AdmissionFailure.busy }
        try require(valid && (state != nil || input.entry == firstEntry), "reset or initial entry required")
        try Task.checkCancellation()
        try program.validateInputs(input.entry, inputs: input.tensors)
        busy = true
        defer { busy = false }
        if let meteredOwner {
            return try await meteredOwner.duringInteractiveStep { try await self.submit(input) }
        }
        return try await submit(input)
    }

    private func submit(_ input: FunctionInput) async throws -> [String: NDArray] {
        let current = try state ?? program.makeState(for: firstEntry, budget: budget)
        do {
            let result = try await program.run(input.entry, inputs: input.tensors, state: current)
            state = current
            calls += 1
            return result
        } catch {
            if !current.isValid {
                valid = false
                state = nil
            }
            throw error
        }
    }

    public func reset() throws {
        guard !busy else { throw AdmissionFailure.busy }
        state = nil
        calls = 0
        valid = true
    }
}

public extension ModelHandle {
    func nativeSession(startingAt first: String? = nil) throws -> NativeGraphSession {
        guard case .graph(let engine) = self else { throw AdaptiveError("expected a Core AI asset") }
        let workload = engine.model
        return try NativeGraphSession(
            program: workload.stateOwner(), startingAt: first, budget: workload.stateBudget,
            meteredOwner: engine.tracksPower ? engine : nil)
    }

    /// A prebuilt model may supply its own portable feedback declaration.
    var sequenceContract: SequenceSession.Contract? {
        guard case .graph(let engine) = self else { return nil }
        return engine.model.sequenceContract
    }

    func sequenceSession() throws -> SequenceSession {
        guard let contract = sequenceContract else {
            throw AdaptiveError("expected adaptive.sequence metadata or an explicit sequence contract")
        }
        return try sequenceSession(contract)
    }

    /// The handle supplies the already-loaded program and common state budget.
    func sequenceSession(_ contract: SequenceSession.Contract) throws -> SequenceSession {
        guard case .graph(let engine) = self else { throw AdaptiveError("expected a Core AI asset") }
        let workload = engine.model
        return try SequenceSession(
            program: workload.stateOwner(), contract: contract, stateBudget: workload.stateBudget,
            meteredOwner: engine.tracksPower ? engine : nil)
    }
}
