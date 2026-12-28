import CoreAI
import Foundation

/// A session-scoped, bounded pair of model entry points. Output-to-input
/// links carry explicit state directly as NDArrays. Native state is private
/// to the program and is never exported as part of the returned outputs.
public actor SequenceSession {
    public struct Contract: Sendable, Encodable, Equatable {
        public let prefill: String
        public let decode: String
        public let limit: Int
        /// Explicit recurrent input name -> updated output name.
        public let links: [String: String]
        /// Decode input name -> immutable prefill output. Carried without a per-step write.
        public let retained: [String: String]
        public let native: Set<String>
        /// Explicit feedback inputs initialized to zero by the session.
        public let zeroed: Set<String>

        public init(
            prefill: String = "prefill", decode: String = "decode", limit: Int,
            links: [String: String] = [:], retained: [String: String] = [:], native: Set<String> = [],
            zeroed: Set<String> = []
        ) {
            self.prefill = prefill
            self.decode = decode
            self.limit = limit
            self.links = links
            self.retained = retained
            self.native = native
            self.zeroed = zeroed
        }
    }

    private let program: Program
    private let meteredOwner: Engine<CoreWorkload>?
    private let stateBudget: MemoryBudget?
    private let zeroInputs: [String: NDArrayDescriptor]
    public nonisolated let stateBytes: Int
    public nonisolated let stateCost: ColdStartEstimate.StateCost
    public nonisolated let preference: Preference
    private var reservation: MemoryBudget.Reservation?
    public nonisolated let contract: Contract
    private var native: ProgramState?
    private var carry = [String: NDArray]()
    private var busy = false
    public private(set) var steps: Int?

    public init(program: Program, contract: Contract, stateBudget: MemoryBudget? = nil) throws {
        try self.init(program: program, contract: contract, stateBudget: stateBudget, meteredOwner: nil)
    }

    init(
        program: Program, contract: Contract, stateBudget: MemoryBudget?, meteredOwner: Engine<CoreWorkload>?
    ) throws {
        self.meteredOwner = meteredOwner
        guard let a = program.descriptors[contract.prefill], let b = program.descriptors[contract.decode],
            contract.limit > 0, Set(a.stateNames) == contract.native,
            Set(b.stateNames) == contract.native,
            Set(contract.links.values).union(contract.retained.values).count == contract.links.count
                + contract.retained.count,
            contract.zeroed.isSubset(of: contract.links.keys),
            Set(contract.links.keys).isDisjoint(with: contract.retained.keys),
            contract.native.isDisjoint(with: contract.links.keys),
            contract.native.isDisjoint(with: contract.retained.keys)
        else {
            throw AdaptiveError("incompatible session contract")
        }
        let nativeBytes = try program.stateBytes(for: contract.prefill)
        var extent = nativeBytes
        func account(_ ports: [NDArrayDescriptor]) throws {
            let maximum = ports.map(\.minimumByteCount).max() ?? 0
            try require(
                ports.allSatisfy { !$0.hasDynamicShape && $0.minimumByteCount > 0 }
                    && extent <= Int.max - maximum, "expected bounded recurrent buffers")
            extent += maximum
        }
        for state in contract.native {
            guard case .ndArray(let x) = a.stateDescriptor(of: state),
                case .ndArray(let y) = b.stateDescriptor(of: state), x == y
            else {
                throw AdaptiveError("incompatible native state")
            }
        }
        var zeroInputs = [String: NDArrayDescriptor]()
        for (input, output) in contract.links {
            guard b.inputNames.contains(input), a.outputNames.contains(output),
                b.outputNames.contains(output), case .ndArray(let target) = b.inputDescriptor(of: input)
            else {
                throw AdaptiveError("invalid recurrent port")
            }
            var ports = [target]
            if contract.zeroed.contains(input) {
                guard a.inputNames.contains(input), case .ndArray(let seed) = a.inputDescriptor(of: input),
                    seed.shape == target.shape, seed.scalarType == target.scalarType
                else { throw AdaptiveError("invalid initial feedback descriptor") }
                zeroInputs[input] = seed
                ports.append(seed)
            }
            for d in [a, b] {
                guard case .ndArray(let source) = d.outputDescriptor(of: output),
                    source.shape == target.shape, source.scalarType == target.scalarType
                else {
                    throw AdaptiveError("incompatible recurrent port")
                }
                ports.append(source)
            }
            try account(ports)
        }
        let feedback = extent - nativeBytes
        for (input, output) in contract.retained {
            guard b.inputNames.contains(input), a.outputNames.contains(output),
                case .ndArray(let target) = b.inputDescriptor(of: input),
                case .ndArray(let source) = a.outputDescriptor(of: output),
                source.shape == target.shape, source.scalarType == target.scalarType
            else {
                throw AdaptiveError("incompatible retained port")
            }
            try account([source, target])
        }
        self.zeroInputs = zeroInputs
        self.stateBytes = extent
        stateCost = .init(
            owner: .coreAI(program.preference), capacity: nil, stateBytes: extent, kvBytes: nil,
            kvReadBytes: nil, kvWriteBytes: nil, nativeBytes: nativeBytes,
            feedbackBytes: feedback, retainedBytes: extent - nativeBytes - feedback, decodeSteps: nil)
        self.program = program
        self.preference = program.preference
        self.stateBudget = stateBudget
        self.contract = contract
    }

    public func reset() throws {
        guard !busy else { throw AdmissionFailure.busy }
        clear()
    }

    private func clear() {
        native = nil
        carry = [:]
        reservation = nil
        steps = nil
    }

    @discardableResult
    public func prefill(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        guard !busy else { throw AdmissionFailure.busy }
        try require(contract.zeroed.isDisjoint(with: inputs.keys), "initial feedback is owned by the session")
        try Task.checkCancellation()
        try program.validateInputs(contract.prefill, inputs: inputs, suppliedBySession: contract.zeroed)
        busy = true
        defer { busy = false }
        if let meteredOwner {
            return try await meteredOwner.duringInteractiveStep { try await self.replace(inputs) }
        }
        return try await replace(inputs)
    }

    private func replace(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        // A replacement prompt does not invalidate a working session if it
        // fails before publishing its own new state.
        let space = try stateBudget?.reserve(stateBytes)
        let state = contract.native.isEmpty ? nil : try program.makeState(for: contract.prefill)
        var prompt = inputs
        for (name, spec) in zeroInputs { prompt[name] = try ProgramState.zeroed(spec) }
        let result = try await program.run(contract.prefill, inputs: prompt, state: state)
        var (output, next) = try split(result)
        for (input, name) in contract.retained {
            guard let value = output.removeValue(forKey: name) else {
                throw AdaptiveError("missing retained output")
            }
            next[input] = value
        }
        carry = next
        native = state
        reservation = space
        steps = 0
        return output
    }

    public func decode(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        guard !busy else { throw AdmissionFailure.busy }
        guard let n = steps, n < contract.limit else {
            throw AdaptiveError("prompt required or generation limit reached")
        }
        try require(Set(carry.keys).isDisjoint(with: inputs.keys), "explicit state owned by the session")
        let token = inputs.merging(carry) { _, v in v }
        try Task.checkCancellation()
        try program.validate(contract.decode, inputs: token, state: native)
        busy = true
        defer { busy = false }
        if let meteredOwner {
            return try await meteredOwner.duringInteractiveStep { try await self.advance(token, after: n) }
        }
        return try await advance(token, after: n)
    }

    private func advance(_ token: [String: NDArray], after n: Int) async throws -> [String: NDArray] {
        try Task.checkCancellation()
        do {
            let result = try await program.run(contract.decode, inputs: token, state: native)
            let (output, next) = try split(result)
            for (key, value) in next { carry[key] = value }
            steps = n + 1
            return output
        } catch {
            // An error after submission can leave a partially updated state.
            // Never replay, replace or migrate it automatically.
            clear()
            throw error
        }
    }

    private func split(_ values: [String: NDArray]) throws -> ([String: NDArray], [String: NDArray]) {
        var output = values
        var next = [String: NDArray]()
        for (input, name) in contract.links {
            guard let value = output.removeValue(forKey: name) else {
                throw AdaptiveError("missing recurrent output")
            }
            next[input] = value
        }
        return (output, next)
    }

    // Only the test target inspects explicit state to check hidden tails.
    var explicitState: [String: NDArray] { carry }
}

public extension SequenceSession {
    /// Forecast a fresh interactive sequence with the same contract. This
    /// does not include any old prompt being retained during replacement.
    nonisolated func estimatePlacement(
        expectedSteps: Int, resources: Resources = .current()
    ) throws -> ColdStartEstimate {
        if let stateBudget, stateBytes > stateBudget.remaining { throw AdmissionFailure.insufficientMemory }
        let bill = try ProgramCosts.sequence(
            program, session: self, route: preference.rawValue, steps: expectedSteps, collect: false)
        return try ProgramCosts.snapshot(bill, hardware: .current(), resources: resources)
            .rank(resources: resources, uses: 1)
    }
}
