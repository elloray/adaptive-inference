import CoreAI
import Foundation

/// Mutable, descriptor-defined Core AI state. No attempt is made to infer a
/// KV layout, mask, token position or explicit input/output feedback link from
/// names. The model remains responsible for the meaning of its native state.
public actor NativeGraphSession {
    public nonisolated let firstEntry: String
    private nonisolated let base: ProgramPlacement
    private nonisolated let published: PublishedProgram
    public nonisolated var preference: Preference { published.current.preference }
    public nonisolated let stateNames: [String]
    /// Descriptor minimum, and the live reservation after lazy allocation.
    public nonisolated var stateBytes: Int { stateCost.stateBytes }
    public nonisolated var stateCost: ColdStartEstimate.StateCost { published.current.cost }
    public var reservedBytes: Int { state?.placement.bytes ?? 0 }
    public private(set) var calls = 0
    public private(set) var valid = true
    private let program: Program
    private let contract: SequenceSession.Contract
    private let budget: MemoryBudget
    private let meteredOwner: Engine<CoreWorkload>?
    private let routing: ProgramRouting?
    private var trace: ProgramTrace?
    private var state: ProgramFrame?
    public var status: ProgramSessionStatus? { trace?.report(owner: preference) }
    private var busy = false

    init(
        program: Program, startingAt first: String?, budget: MemoryBudget,
        meteredOwner: Engine<CoreWorkload>? = nil, routing: ProgramRouting? = nil,
        declaration: SequenceSession.Contract? = nil, stateShapes: [String: [Int]] = [:]
    ) throws {
        self.meteredOwner = meteredOwner
        self.routing = routing
        let mutable = program.descriptors.filter { !$0.value.stateNames.isEmpty }
        let name = first ?? (mutable.count == 1 ? mutable.keys.first : nil)
        guard let name, let descriptor = mutable[name] else {
            throw AdaptiveError("select a native stateful start entry")
        }
        self.program = program
        self.budget = budget
        firstEntry = name
        stateNames = descriptor.stateNames.sorted()
        let states = Set(descriptor.stateNames)
        let declared = declaration?.prefill == name ? declaration : nil
        var shapes = declared?.stateShapes.filter { states.contains($0.key) } ?? [:]
        for (key, shape) in stateShapes {
            guard states.contains(key), shapes[key] == nil || shapes[key] == shape else {
                throw AdaptiveError("unknown or conflicting native state shape")
            }
            shapes[key] = shape
        }
        let pair = SequenceSession.Contract(
            prefill: name, decode: declared?.decode ?? name, limit: SequenceBindings.maximumSteps,
            native: states, stateShapes: shapes)
        let placement = try ProgramPlacement(owner: program, contract: pair)
        // Preserve inferred bounds when a raw call selects a different
        // successor. The session itself still accepts arbitrary named calls.
        for (key, d) in placement.native {
            if case .ndArray(let port) = descriptor.stateDescriptor(of: key), port.hasDynamicShape {
                shapes[key] = d.shape
            }
        }
        contract = .init(
            prefill: name, decode: name, limit: pair.limit, native: states, stateShapes: shapes)
        base = placement
        published = PublishedProgram(placement)
    }

    /// Forecast a fresh start on the reference program. Do not assume a
    /// continuation shape or treat every native buffer as an attention cache.
    public nonisolated func estimatePlacement(
        for input: FunctionInput, resources: Resources = .current()
    ) throws -> ColdStartEstimate {
        guard input.entry == firstEntry, let descriptor = program.descriptors[firstEntry] else {
            throw AdmissionFailure.unavailable
        }
        guard base.bytes <= budget.remaining else { throw AdmissionFailure.insufficientMemory }
        try program.validateInputs(firstEntry, inputs: input.tensors)
        try base.inputExtents.validate { input.tensors[$0]?.shape }
        let names = descriptor.inputNames.sorted()
        let key = try input.request(ordered: names)
        let bill = try ProgramCosts.function(
            program, entry: firstEntry, route: program.preference.rawValue,
            shape: key.shape, names: names, native: base.cost)
        return try ProgramCosts.snapshot(bill, hardware: .current(), resources: resources)
            .rank(resources: resources, uses: 1)
    }

    /// Compare the resolved owner ABI, including padding. Two wildcard
    /// descriptors can agree syntactically but disagree on a concrete shape.
    nonisolated func acceptsState(of fn: InferenceFunctionDescriptor) -> Bool {
        guard Set(fn.stateNames) == Set(base.native.keys) else { return false }
        return base.native.allSatisfy { name, bound in
            (try? ProgramState.validate(bound, against: fn.stateDescriptor(of: name))) != nil
        }
    }

    /// The first call creates zero-initialized NDArrays. Subsequent entries
    /// must accept the same concretely bound state. Program.run enforces both the
    /// identity of the owner and every tensor ABI before dispatch.
    public func call(_ input: FunctionInput) async throws -> [String: NDArray] {
        guard !busy else { throw AdmissionFailure.busy }
        try require(valid && (state != nil || input.entry == firstEntry), "reset or initial entry required")
        try Task.checkCancellation()
        if let state {
            try state.owner.validate(input.entry, inputs: input.tensors, state: state.native)
        } else {
            try program.validateInputs(input.entry, inputs: input.tensors)
            try base.inputExtents.validate { input.tensors[$0]?.shape }
        }
        busy = true
        defer { busy = false }
        if let meteredOwner {
            return try await meteredOwner.duringInteractiveStep { try await self.submit(input) }
        }
        return try await submit(input)
    }

    private func submit(_ input: FunctionInput) async throws -> [String: NDArray] {
        let start: ContinuousClock.Instant
        let current: ProgramFrame
        var nextTrace = trace
        let shape = routing == nil ? nil : ProgramStepShape.dimensions(input.tensors)
        if let state {
            if let routing, var active = trace {
                current = try routing.reconsider(
                    state, trace: &active, entry: input.entry, shape: shape, rawNative: true)
                nextTrace = active
            } else {
                current = state
            }
            start = .now
        } else {
            let opening = try await routing?.start(
                reference: base, contract: contract, input: input.tensors, rawNative: true)
            nextTrace = opening?.trace
            try Task.checkCancellation()
            start = .now
            current = try ProgramRouting.allocate(
                opening?.placement, reference: base, first: firstEntry, budget: budget, trace: &nextTrace)
        }
        try Task.checkCancellation()
        do {
            let result = try await current.owner.run(input.entry, inputs: input.tensors, state: current.native)
            nextTrace?.record(input: shape, output: result, ms: milliseconds(.now - start))
            state = current
            trace = nextTrace
            if preference != current.owner.preference { published.publish(current.placement) }
            calls += 1
            return result
        } catch {
            if current.native?.isValid != true {
                routing?.failed(nextTrace, error: error)
                valid = false
                state = nil
                trace = nil
                published.publish(base)
            }
            throw error
        }
    }

    deinit {
        if let trace { routing?.history.finish(trace, reference: program.preference) }
    }

    public func reset() throws {
        guard !busy else { throw AdmissionFailure.busy }
        if let trace { routing?.history.finish(trace, reference: program.preference) }
        state = nil
        trace = nil
        published.publish(base)
        calls = 0
        valid = true
    }
}

public extension ModelHandle {
    func nativeSession(
        startingAt first: String? = nil, stateShapes: [String: [Int]] = [:]
    ) throws -> NativeGraphSession {
        guard case .graph(let engine) = self else { throw AdaptiveError("expected a Core AI asset") }
        let workload = engine.model
        let declared = workload.sequenceContract.flatMap { c in
            !c.native.isEmpty && c.links.isEmpty && c.retained.isEmpty ? c.prefill : nil
        }
        // A caller may override inferred extents. A conflicting pin in an
        // explicit adaptive.sequence declaration remains an error.
        let initial = workload.sequenceContract.map { c in
            c.pinning(c.stateShapes.filter { name, _ in
                stateShapes[name] == nil || workload.programInference.shapeSources[name] == .declaration
                    || workload.programInference.shapeSources[name] == nil
            })
        }
        return try NativeGraphSession(
            program: workload.stateOwner(), startingAt: first ?? declared, budget: workload.stateBudget,
            meteredOwner: engine.tracksPower ? engine : nil, routing: engine.programRouting,
            declaration: initial, stateShapes: stateShapes)
    }

    /// A prebuilt model may supply its own portable feedback declaration.
    var sequenceContract: SequenceSession.Contract? {
        guard case .graph(let engine) = self else { return nil }
        return engine.model.sequenceContract
    }

    func sequenceSession() throws -> SequenceSession {
        guard let contract = sequenceContract else {
            throw AdaptiveError("no resolved sequence, supply a sequence contract or select a native entry")
        }
        if programInference?.stateInputAxes.isEmpty == false {
            throw AdaptiveError("use stream() to bind model-labelled dimensions from the prompt")
        }
        return try sequenceSession(contract)
    }

    /// The handle supplies the already-loaded program and common state budget.
    func sequenceSession(_ contract: SequenceSession.Contract) throws -> SequenceSession {
        guard case .graph(let engine) = self else { throw AdaptiveError("expected a Core AI asset") }
        let workload = engine.model
        return try SequenceSession(
            program: workload.stateOwner(), contract: contract, stateBudget: workload.stateBudget,
            meteredOwner: engine.tracksPower ? engine : nil, routing: engine.programRouting)
    }
}
