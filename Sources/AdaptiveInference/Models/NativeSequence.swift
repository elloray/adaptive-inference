import CoreAI
import Foundation

public extension FunctionInput {
    /// A closed request for an asset with declared Core AI feedback or a
    /// stateful Core ML function. Only caller-supplied tensors belong here.
    /// Empty dictionaries are valid for steps driven entirely by feedback.
    static func recurrent(
        prefill: [String: NDArray], decode: [[String: NDArray]]
    ) -> FunctionInput {
        var tensors = [String: NDArray]()
        for (name, x) in prefill { tensors["prefill/" + name] = x }
        for (i, token) in decode.enumerated() {
            for (name, x) in token { tensors["decode/\(i)/" + name] = x }
        }
        return FunctionInput(SequenceBindings.prefix + String(decode.count), tensors)
    }
}

/// The count is explicit because a step driven by feedback can have no
/// external inputs. Both system runtimes use the same JSON and key ordering.
enum SequenceBindings {
    static let phase = "adaptive.sequence"
    static let prefix = phase + "/"
    static let maximumSteps = 65_536

    static func classify(
        _ input: FunctionInput, prompt: [String], token: [String], allowed: (Int) -> Bool
    ) throws -> RequestClass {
        let suffix = input.entry.dropFirst(Self.prefix.count)
        guard input.entry.hasPrefix(Self.prefix), let count = Int(suffix),
            count >= 0, count <= maximumSteps, allowed(count), String(count) == String(suffix),
            input.tensors.count == prompt.count + count * token.count
        else { throw AdaptiveError("invalid native sequence length or bindings") }
        var shape = [Int]()
        func append(_ name: String) throws {
            let value = try input.tensors.tensor(name)
            try require(value.shape.allSatisfy { $0 > 0 }, "invalid native sequence tensor")
            shape.append(value.shape.count + 1)
            shape += value.shape
        }
        for name in prompt { try append("prefill/" + name) }
        if !token.isEmpty {
            for i in 0..<count {
                for name in token { try append("decode/\(i)/" + name) }
            }
        }
        return RequestClass(Self.phase, shape: shape, expectedSteps: count)
    }

    static func read(_ input: FunctionInput, _ names: [String], _ prefix: String) throws -> [String: NDArray] {
        var result = [String: NDArray]()
        for name in names { result[name] = try input.tensors.tensor(prefix + name) }
        return result
    }
}

/// A closed, independently measurable sequence over a single program.
/// No preference changes within the request. Each step's public tensors
/// are returned separately so qualification cannot hide a bad decode step
/// in a large prompt or in a final decision.
struct NativeSequence: Sendable {
    static let phase = SequenceBindings.phase
    static let prefix = SequenceBindings.prefix
    let contract: SequenceSession.Contract
    private let prompt, token: [String]
    private let carry: Set<String>
    private let visiblePrefill, visibleDecode: Bool

    init(_ contract: SequenceSession.Contract, entries: [ProgramSummary.Entry]) throws {
        guard let a = entries.first(where: { $0.name == contract.prefill }),
            let b = entries.first(where: { $0.name == contract.decode }),
            !entries.contains(where: { $0.name.hasPrefix(Self.prefix) })
        else { throw AdaptiveError("unresolved or conflicting adaptive.sequence entry") }
        self.contract = contract
        let owned = Set(contract.links.keys).union(contract.retained.keys)
        carry = owned
        let updated = Set(contract.links.values)
        let hidden = updated.union(contract.retained.values)
        visiblePrefill = a.outputs.contains { !hidden.contains($0) }
        visibleDecode = b.outputs.contains { !updated.contains($0) }
        prompt = a.inputs.filter { !contract.zeroed.contains($0) }.sorted()
        token = b.inputs.filter { !owned.contains($0) }.sorted()
    }

    private func accepts(_ steps: Int) -> Bool {
        // This transport retains every visible response. Larger open-ended
        // sessions should consume outputs one at a time with sequenceSession.
        steps >= 0 && steps <= min(SequenceBindings.maximumSteps, contract.limit) && (steps == 0 ? visiblePrefill : visibleDecode)
    }

    func classify(_ input: FunctionInput) throws -> RequestClass {
        try SequenceBindings.classify(input, prompt: prompt, token: token, allowed: accepts)
    }

    func accepts(_ key: RequestClass, program: Program) -> Bool {
        key.phase == Self.phase && accepts(key.expectedSteps)
            && program.descriptors[contract.prefill] != nil && program.descriptors[contract.decode] != nil
    }

    func admit(_ key: RequestClass, program: Program, budget: MemoryBudget, resources: Resources) throws {
        guard accepts(key, program: program) else { throw AdmissionFailure.unavailable }
        let validation: SequenceSession
        do {
            validation = try SequenceSession(program: program, contract: contract)
        } catch { throw AdmissionFailure.unavailable }
        guard validation.stateBytes <= budget.remaining, validation.stateBytes <= resources.available else {
            throw AdmissionFailure.insufficientMemory
        }

        // Include all fixed, externally visible outputs. The driver may
        // allocate more scratch and choose dynamic output extents.
        var remaining = resources.available - validation.stateBytes
        func charge(_ name: String, hidden: Set<String>, uses: Int) throws {
            guard uses > 0, let entry = program.descriptors[name] else { return }
            for port in entry.outputNames where !hidden.contains(port) {
                guard case .ndArray(let d) = entry.outputDescriptor(of: port) else {
                    throw AdmissionFailure.unavailable
                }
                if d.hasDynamicShape { continue }
                guard d.minimumByteCount > 0, d.minimumByteCount <= remaining / uses else {
                    throw AdmissionFailure.insufficientMemory
                }
                remaining -= uses * d.minimumByteCount
            }
        }
        let updated = Set(contract.links.values)
        try charge(contract.prefill, hidden: updated.union(contract.retained.values), uses: 1)
        try charge(contract.decode, hidden: updated, uses: key.expectedSteps)
    }

    func execute(
        _ input: FunctionInput, on program: Program, budget: MemoryBudget, expected key: RequestClass
    ) async throws -> [String: NDArray] {
        guard try classify(input) == key else { throw AdaptiveError("wrong native sequence request class") }
        let session = try SequenceSession(program: program, contract: contract, stateBudget: budget)
        let initial = try SequenceBindings.read(input, prompt, "prefill/")
        try program.validateInputs(contract.prefill, inputs: initial, suppliedBySession: contract.zeroed)
        // Reject malformed continuation shapes and dtypes before prefill.
        for i in 0..<key.expectedSteps {
            try Task.checkCancellation()
            try program.validateInputs(
                contract.decode, inputs: SequenceBindings.read(input, token, "decode/\(i)/"), suppliedBySession: carry)
        }
        var outputs = [String: NDArray]()
        let first = try await session.prefill(initial)
        for (name, tensor) in first { outputs["prefill/" + name] = tensor }
        for i in 0..<key.expectedSteps {
            try Task.checkCancellation()
            let prefix = "decode/\(i)/"
            let next = try await session.decode(SequenceBindings.read(input, token, prefix))
            for (name, tensor) in next { outputs[prefix + name] = tensor }
        }
        try require(!outputs.isEmpty, "closed sequence needs a visible result")
        return outputs
    }
}
