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
    let binding: ProgramPromptBinding?
    private let prompt, token: [String]
    private let carry: Set<String>
    private let visiblePrefill, visibleDecode: Bool

    init(
        _ contract: SequenceSession.Contract, entries: [ProgramSummary.Entry],
        binding: ProgramPromptBinding? = nil
    ) throws {
        guard let a = entries.first(where: { $0.name == contract.prefill }),
            let b = entries.first(where: { $0.name == contract.decode }),
            !entries.contains(where: { $0.name.hasPrefix(Self.prefix) })
        else { throw AdaptiveError("unresolved or conflicting adaptive.sequence entry") }
        self.contract = contract
        self.binding = binding
        let owned = Set(contract.links.keys).union(contract.retained.keys)
        carry = owned
        let updated = Set(contract.links.values)
        let hidden = contract.hiddenPrompt
        visiblePrefill = a.outputs.contains { !hidden.contains($0) }
        visibleDecode = b.outputs.contains { !updated.contains($0) }
        prompt = a.inputs.filter { !contract.zeroed.contains($0) }.sorted()
        token = b.inputs.filter { !owned.contains($0) }.sorted()
    }

    /// Decode the canonical prefill prefix only. Admission, pricing and
    /// dispatch must agree on logical shapes across all preferences.
    func boundContract(for request: RequestClass) throws -> SequenceSession.Contract {
        guard let binding else { return contract }
        guard request.phase == Self.phase else { throw AdmissionFailure.unavailable }
        let dimensions = request.shape
        var offset = 0, shapes = [String: [Int]]()
        for name in prompt {
            guard offset < dimensions.count, (1...65).contains(dimensions[offset]),
                dimensions[offset] <= dimensions.count - offset else { throw AdmissionFailure.unavailable }
            let end = offset + dimensions[offset]
            shapes[name] = Array(dimensions[(offset + 1)..<end])
            offset = end
        }
        return try binding.bind(contract, shapes: shapes)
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
            validation = try SequenceSession(program: program, contract: boundContract(for: key))
        } catch { throw AdmissionFailure.unavailable }
        guard validation.stateBytes <= budget.remaining, validation.stateBytes <= resources.available else {
            throw AdmissionFailure.insufficientMemory
        }

        let forecast = try ProgramCosts.sequence(
            program, session: validation, route: program.preference.rawValue,
            steps: key.expectedSteps, collect: true)
        guard forecast.peak <= resources.available else { throw AdmissionFailure.insufficientMemory }
    }

    func execute(
        _ input: FunctionInput, on program: Program, budget: MemoryBudget, expected key: RequestClass
    ) async throws -> [String: NDArray] {
        guard try classify(input) == key else { throw AdaptiveError("wrong native sequence request class") }
        let session = try SequenceSession(program: program, contract: boundContract(for: key), stateBudget: budget)
        let initial = try SequenceBindings.read(input, prompt, "prefill/")
        try program.validateInputs(contract.prefill, inputs: initial, suppliedBySession: contract.zeroed)
        let extents = session.base.inputExtents
        try extents.validate { initial[$0]?.shape }
        // Reject malformed continuation shapes and dtypes before prefill.
        for i in 0..<key.expectedSteps {
            try Task.checkCancellation()
            let step = try SequenceBindings.read(input, token, "decode/\(i)/")
            try program.validateInputs(contract.decode, inputs: step, suppliedBySession: carry)
            try extents.validate { step[$0]?.shape }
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
