/// A model can equate a dynamic public axis and a native state axis by
/// giving both the same symbol. Only the reference program decides the
/// logical shape. All preferences still have to resolve their own layouts.
struct ProgramPromptBinding: Sendable {
    private let interface: ProgramInterface
    private let facts: ProgramFacts
    let axes: [String: [Int]]

    init?(_ c: SequenceSession.Contract, in model: ProgramInterface, facts: ProgramFacts) {
        guard !c.native.isEmpty, let first = model.functions[c.prefill],
            let unresolved = ProgramStateBinding.pendingSymbols(c, in: model, facts: facts) else { return nil }
        var provided = Set<String>()
        var required = [String: [Int]]()
        for (key, labels) in facts.linkedInputs where !c.zeroed.contains(key) {
            guard let input = first.inputs[key], input.shape.count == labels.count else { continue }
            for i in labels.indices where input.shape[i] < 0 {
                if case .symbol(let name) = labels[i], unresolved.contains(name) {
                    required[key, default: []].append(i)
                    provided.insert(name)
                }
            }
        }
        guard provided == unresolved else { return nil }
        axes = required
        interface = model
        self.facts = facts
    }

    /// Refine only labelled axes. Neither data values nor anonymous prompt
    /// lengths are evidence for the cache capacity. Fail before allocation
    /// if any other native dimension remains unresolved.
    func bind(_ c: SequenceSession.Contract, shapes: [String: [Int]]) throws -> SequenceSession.Contract {
        var functions = interface.functions
        guard let first = functions[c.prefill] else { throw AdmissionFailure.unavailable }
        var inputs = first.inputs
        for (name, indices) in axes {
            guard let spec = inputs[name], let actual = shapes[name], actual.count == spec.shape.count,
                indices.allSatisfy({ actual.indices.contains($0) }),
                zip(spec.shape, actual).allSatisfy({ $1 > 0 && $1 <= Int(Int32.max) && ($0 < 0 || $0 == $1) })
            else { throw AdaptiveError("invalid input shape for native state binding") }
            var shape = spec.shape
            for i in indices { shape[i] = actual[i] }
            inputs[name] = ProgramTensor(shape: shape, type: spec.type)
        }
        functions[c.prefill] = .init(inputs: inputs, outputs: first.outputs, states: first.states)
        let result = try ProgramStateBinding(c, in: .init(functions: functions), facts: facts)
        let constraints = try ProgramInputExtents(states: result.shapes, facts: facts)
        try constraints.validate { shapes[$0] }
        return c.pinning(c.stateShapes.merging(result.shapes) { explicit, _ in explicit })
    }
}

/// Compile model-owned axis equalities once for each bound state. A bad
/// request is rejected before the runtime can mutate the previous history.
struct ProgramInputExtents: Sendable {
    private var expected = [String: [Int: Int]]()

    init(states: [String: [Int]], facts: ProgramFacts) throws {
        guard !states.isEmpty else { return }
        let inputs = facts.linkedInputs
        guard !inputs.isEmpty else { return }
        let shared = Set(inputs.values.flatMap { $0 }.compactMap { axis -> String? in
            if case .symbol(let label) = axis { return label }
            return nil
        })
        var values = [String: Int]()
        for (key, shape) in states where !facts.invalidShapes.contains(key) {
            guard let labels = facts.shapes[key], labels.count == shape.count else { continue }
            for (extent, axis) in zip(shape, labels) {
                guard case .symbol(let label) = axis, shared.contains(label) else { continue }
                guard extent > 0, values[label] == nil || values[label] == extent else {
                    throw ProgramInference.Issue.incompatibleState
                }
                values[label] = extent
            }
        }
        for (name, labels) in inputs {
            for i in labels.indices {
                if case .symbol(let label) = labels[i], let n = values[label] {
                    expected[name, default: [:]][i] = n
                }
            }
        }
    }

    func validate(_ shape: (String) -> [Int]?) throws {
        for (name, axes) in expected {
            guard let actual = shape(name) else { continue }
            for (axis, extent) in axes {
                guard actual.indices.contains(axis), actual[axis] == extent else {
                    throw AdaptiveError("input \(name) axis \(axis) conflicts with the active native state")
                }
            }
        }
    }
}
