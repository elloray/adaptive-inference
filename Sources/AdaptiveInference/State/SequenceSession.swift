import CoreAI
import Foundation

/// A session-scoped, bounded pair of model entry points. Output-to-input
/// links carry explicit state directly as NDArrays. Native state is private
/// to the program and is never exported as part of the returned outputs.
public actor SequenceSession {
    public struct Contract: Sendable, Encodable, Hashable {
        public let prefill: String
        public let decode: String
        public let limit: Int
        /// Explicit recurrent input name -> updated output name.
        public let links: [String: String]
        /// Overrides for feedback produced under a different name at prefill.
        /// Keys use the decode input namespace, just like links.
        public let promptLinks: [String: String]
        var initialLinks: [String: String] { links.merging(promptLinks) { _, initial in initial } }
        var hiddenPrompt: Set<String> { Set(initialLinks.values).union(retained.values) }
        /// Decode input name -> immutable prefill output. Carried without a per-step write.
        public let retained: [String: String]
        public let native: Set<String>
        /// Explicit feedback inputs initialized to zero by the session.
        public let zeroed: Set<String>
        /// Concrete per-session shapes keyed by native buffer name or
        /// feedback/retained decode input. Omit for resolvable descriptors
        /// or output-backed state whose live extent comes from prefill.
        /// Declaring a shape pins that slot for the entire session.
        public let stateShapes: [String: [Int]]

        public init(
            prefill: String = "prefill", decode: String = "decode", limit: Int,
            links: [String: String] = [:], retained: [String: String] = [:], native: Set<String> = [],
            zeroed: Set<String> = [], stateShapes: [String: [Int]] = [:],
            promptLinks: [String: String] = [:]
        ) {
            self.prefill = prefill
            self.decode = decode
            self.limit = limit
            self.links = links
            self.promptLinks = promptLinks.filter { links[$0.key] != $0.value }
            self.retained = retained
            self.native = native
            self.zeroed = zeroed
            self.stateShapes = stateShapes
        }
    }

    private let program: Program
    private let meteredOwner: Engine<CoreWorkload>?
    private let stateBudget: MemoryBudget?
    nonisolated let base: ProgramPlacement
    nonisolated var baseCost: ColdStartEstimate.StateCost { base.cost }
    private nonisolated let published: PublishedProgram
    public nonisolated var preference: Preference { published.current.preference }
    public nonisolated var stateCost: ColdStartEstimate.StateCost { published.current.cost }
    /// Includes concrete output-backed storage after a successful call.
    /// Before prefill only the fixed portion is known.
    public nonisolated var stateBytes: Int { stateCost.stateBytes }
    public nonisolated var dynamicStateShapes: [String: [Int]] { published.current.live.shapes }
    public nonisolated let contract: Contract
    private let routing: ProgramRouting?
    private var trace: ProgramTrace?
    private var frame: ProgramFrame?
    // Synthetic transitions retain the source until the first resumed step,
    // just as a live call does while its replacement is still tentative.
    private var probeSource: ProgramFrame?
    public var status: ProgramSessionStatus? { trace?.report(owner: preference, placement: frame?.placement) }
    private var busy = false
    public private(set) var steps: Int?

    public init(program: Program, contract: Contract, stateBudget: MemoryBudget? = nil) throws {
        try self.init(program: program, contract: contract, stateBudget: stateBudget, meteredOwner: nil)
    }

    init(
        program: Program, contract: Contract, stateBudget: MemoryBudget?, meteredOwner: Engine<CoreWorkload>?,
        routing: ProgramRouting? = nil
    ) throws {
        self.meteredOwner = meteredOwner
        self.routing = routing
        let placement = try ProgramPlacement(owner: program, contract: contract)
        self.program = program
        base = placement
        published = PublishedProgram(placement)
        self.stateBudget = stateBudget
        self.contract = contract
    }

    deinit {
        if let trace { routing?.history.finish(trace, reference: program.preference) }
    }

    private func finish() {
        guard let trace, !trace.recorded else { return }
        routing?.history.finish(trace, reference: program.preference)
        self.trace?.recorded = true
    }

    public func reset() throws {
        guard !busy else { throw AdmissionFailure.busy }
        finish()
        clear()
    }

    private func clear() {
        frame = nil
        probeSource = nil
        trace = nil
        steps = nil
        published.publish(base)
    }

    @discardableResult
    public func prefill(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        guard !busy else { throw AdmissionFailure.busy }
        try require(contract.zeroed.isDisjoint(with: inputs.keys), "initial feedback is owned by the session")
        try Task.checkCancellation()
        try program.validateInputs(contract.prefill, inputs: inputs, suppliedBySession: contract.zeroed)
        try base.inputExtents.validate { inputs[$0]?.shape ?? base.zeroed[$0]?.shape }
        busy = true
        defer { busy = false }
        if let meteredOwner {
            return try await meteredOwner.duringInteractiveStep { try await self.replace(inputs) }
        }
        return try await replace(inputs)
    }

    private func replace(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        // Keep the old owner and its reservation until every new output
        // and state port has been bound successfully.
        let opening = try await routing?.start(
            reference: base, contract: contract, input: inputs)
        var nextTrace = opening?.trace
        try Task.checkCancellation()
        let start = ContinuousClock.now
        var replacement = try ProgramRouting.allocate(
            opening?.placement, reference: base, first: contract.prefill, budget: stateBudget, trace: &nextTrace)
        let owner = replacement.owner
        let seedBytes = try replacement.placement.deferredSeedBytes
        let seedLease = seedBytes > 0 ? try stateBudget?.reserve(seedBytes) : nil
        defer { withExtendedLifetime(seedLease) {} }
        var prompt = inputs
        for (name, spec) in replacement.placement.zeroed {
            prompt[name] = try ProgramState.zeroed(spec)
        }
        let output: [String: NDArray]
        do {
            let result = try await owner.run(contract.prefill, inputs: prompt, state: replacement.native)
            var (visible, next) = try split(result, using: contract.initialLinks)
            for (input, name) in contract.retained {
                guard let value = visible.removeValue(forKey: name) else {
                    throw AdaptiveError("missing retained output")
                }
                next[input] = value
            }
            try replacement.install(next, decoding: false)
            output = visible
            try Task.checkCancellation()
        } catch {
            routing?.failed(nextTrace, error: error)
            throw error
        }
        nextTrace?.record(
            input: ProgramStepShape.dimensions(inputs), output: output, ms: milliseconds(.now - start),
            state: replacement.placement.live.shapes)
        finish()
        frame = replacement
        probeSource = nil
        trace = nextTrace
        published.publish(replacement.placement)
        steps = 0
        return output
    }

    public func decode(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        guard !busy else { throw AdmissionFailure.busy }
        guard let n = steps, n < contract.limit, let frame else {
            throw AdaptiveError("prompt required or generation limit reached")
        }
        try Task.checkCancellation()
        try frame.owner.validateInputs(
            contract.decode, inputs: inputs, suppliedBySession: Set(frame.carry.keys))
        try frame.placement.inputExtents.validate { inputs[$0]?.shape ?? frame.carry[$0]?.shape }
        busy = true
        defer { busy = false }
        if let meteredOwner {
            return try await meteredOwner.duringInteractiveStep { try await self.advance(inputs, after: n) }
        }
        return try await advance(inputs, after: n)
    }

    private func advance(_ inputs: [String: NDArray], after n: Int) async throws -> [String: NDArray] {
        guard var current = frame else { throw AdmissionFailure.unavailable }
        var nextTrace = trace
        let shape = nextTrace == nil ? nil : ProgramStepShape.dimensions(inputs)
        if let routing, var active = nextTrace {
            current = try routing.reconsider(current, trace: &active, entry: contract.decode, shape: shape)
            nextTrace = active
        }
        let provision = try current.prepareUpdate()
        let token = inputs.merging(current.carry) { _, value in value }
        try current.owner.validate(contract.decode, inputs: token, state: current.native)
        try Task.checkCancellation()
        let start = ContinuousClock.now
        do {
            let result = try await current.owner.run(contract.decode, inputs: token, state: current.native)
            let (output, next) = try split(result, using: contract.links)
            let values = current.carry.merging(next) { _, updated in updated }
            try current.install(values, decoding: true, provision: provision)
            try Task.checkCancellation()
            nextTrace?.record(
                input: shape, output: output, ms: milliseconds(.now - start), state: current.placement.live.shapes)
            trace = nextTrace
            frame = current
            probeSource = nil
            if !base.deferred.isEmpty || preference != current.owner.preference {
                published.publish(current.placement)
            }
            steps = n + 1
            if n + 1 == contract.limit { finish() }
            return output
        } catch {
            // Once submitted, a failure may have modified any state port.
            // Never replay it, even if an old owner is still retained.
            routing?.failed(nextTrace, error: error)
            clear()
            throw error
        }
    }

    private func split(
        _ values: [String: NDArray], using links: [String: String]
    ) throws -> ([String: NDArray], [String: NDArray]) {
        var output = values
        var next = [String: NDArray]()
        for (input, name) in links {
            guard let value = output.removeValue(forKey: name) else {
                throw AdaptiveError("missing recurrent output")
            }
            next[input] = value
        }
        return (output, next)
    }

    var explicitState: [String: NDArray] { frame?.carry ?? [:] }

    // Only private synthetic sessions can be driven by the comparison harness.
    @discardableResult
    func transferForProbe(
        _ transfer: ProgramTransfer, resources: Resources, nextState: [String: [Int]]? = nil
    ) throws -> Int {
        try handoffForProbe(transfer, resources: resources, nextState: nextState).logical
    }

    func handoffForProbe(
        _ transfer: ProgramTransfer, resources: Resources, nextState: [String: [Int]]? = nil
    ) throws -> ProgramTransport {
        guard routing == nil, !busy, transfer.contract == contract, let frame else {
            throw AdmissionFailure.unavailable
        }
        let prepared = try transfer.prepare(frame)
        let size = prepared.traffic.logical
        let provision = try nextState.map { shapes -> Int in
            let bytes = try transfer.projectedBytes(shapes)
            guard bytes >= size else { throw AdmissionFailure.unavailable }
            return bytes - (size - frame.placement.live.updateBytes)
        }
        let next = try prepared.move(resources: resources, nextUpdateBytes: provision)
        probeSource = nextState == nil ? nil : frame
        self.frame = next
        published.publish(next.placement)
        return prepared.traffic
    }

    private func snapshotForProbe() throws -> ProgramFrame {
        guard routing == nil, !busy, let frame else { throw AdmissionFailure.unavailable }
        return frame
    }

    func verifyState(against other: SequenceSession) async throws {
        let local = try snapshotForProbe()
        let control = try await other.snapshotForProbe()
        guard try local.agrees(with: control) else { throw AdaptiveError("state comparison failed") }
    }
}

public extension SequenceSession {
    /// Forecast a fresh interactive sequence with the same contract. This
    /// does not include any old prompt being retained during replacement.
    nonisolated func estimatePlacement(
        expectedSteps: Int, resources: Resources = .current()
    ) throws -> ColdStartEstimate {
        if let stateBudget, base.bytes > stateBudget.remaining { throw AdmissionFailure.insufficientMemory }
        let bill = try ProgramCosts.sequence(
            program, session: self, route: program.preference.rawValue, steps: expectedSteps, collect: false)
        return try ProgramCosts.snapshot(bill, hardware: .current(), resources: resources)
            .rank(resources: resources, uses: 1)
    }
}
