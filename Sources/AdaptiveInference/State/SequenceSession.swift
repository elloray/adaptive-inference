import CoreAI
import Foundation

/// A session-scoped, bounded pair of model entry points. Output-to-input
/// links carry explicit state directly as NDArrays. Native state is private
/// to the program and is never exported as part of the returned outputs.
public actor SequenceSession {
    public struct Contract: Sendable {
        public let prefill: String
        public let decode: String
        public let limit: Int
        /// Explicit recurrent input name -> updated output name.
        public let links: [String: String]
        /// Decode input name -> immutable prefill output. Carried without a per-step write.
        public let retained: [String: String]
        public let native: Set<String>

        public init(
            prefill: String = "prefill", decode: String = "decode", limit: Int,
            links: [String: String] = [:], retained: [String: String] = [:], native: Set<String> = []
        ) {
            self.prefill = prefill
            self.decode = decode
            self.limit = limit
            self.links = links
            self.retained = retained
            self.native = native
        }
    }

    private let program: Program
    private let stateBudget: MemoryBudget?
    public nonisolated let stateBytes: Int
    private var reservation: MemoryBudget.Reservation?
    public nonisolated let contract: Contract
    private var native: ProgramState?
    private var carry = [String: NDArray]()
    private var busy = false
    public private(set) var steps: Int?

    public init(program: Program, contract: Contract, stateBudget: MemoryBudget? = nil) throws {
        guard let a = program.descriptors[contract.prefill], let b = program.descriptors[contract.decode],
            contract.limit > 0, Set(a.stateNames) == contract.native,
            Set(b.stateNames) == contract.native,
            Set(contract.links.values).union(contract.retained.values).count == contract.links.count
                + contract.retained.count,
            Set(contract.links.keys).isDisjoint(with: contract.retained.keys),
            contract.native.isDisjoint(with: contract.links.keys),
            contract.native.isDisjoint(with: contract.retained.keys)
        else {
            throw AdaptiveError("incompatible session contract")
        }
        var extent = try program.stateBytes(for: contract.prefill)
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
        for (input, output) in contract.links {
            guard a.inputNames.contains(input), b.inputNames.contains(input), a.outputNames.contains(output),
                b.outputNames.contains(output), case .ndArray(let target) = b.inputDescriptor(of: input)
            else {
                throw AdaptiveError("invalid recurrent port")
            }
            var ports = [target]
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
        self.stateBytes = extent
        self.program = program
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
        let space = try stateBudget?.reserve(stateBytes)
        let state = contract.native.isEmpty ? nil : try program.makeState(for: contract.prefill)
        // A replacement prompt does not invalidate a working session if it
        // fails before publishing its own new state.
        busy = true
        defer { busy = false }
        let result = try await program.run(contract.prefill, inputs: inputs, state: state)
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
        busy = true
        defer { busy = false }
        do {
            let result = try await program.run(
                contract.decode, inputs: inputs.merging(carry) { _, v in v }, state: native)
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
