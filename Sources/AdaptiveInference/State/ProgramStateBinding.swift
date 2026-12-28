/// A native buffer is allocated before the first call. Its size must not
/// depend on observing outputs, replaying an input, or guessing batch size.
struct ProgramStateBinding: Sendable {
    typealias Source = ProgramInference.ShapeSource
    private typealias Issue = ProgramInference.Issue
    private(set) var shapes = [String: [Int]]()
    private(set) var sources = [String: Source]()

    init() {}

    init(_ c: SequenceSession.Contract, in model: ProgramInterface, facts: ProgramFacts) throws {
        try self.init(c, in: model, facts: facts, requireConcrete: true)
    }

    /// Keep a partial template private. A deferred stream needs a source
    /// for every remaining axis.
    static func pendingSymbols(
        _ c: SequenceSession.Contract, in model: ProgramInterface, facts: ProgramFacts
    ) -> Set<String>? {
        guard let partial = try? Self(c, in: model, facts: facts, requireConcrete: false) else { return nil }
        var result = Set<String>()
        for (port, shape) in partial.shapes {
            for i in shape.indices where shape[i] < 0 {
                guard let labels = facts.shapes[port], labels.indices.contains(i),
                    case .symbol(let name) = labels[i] else { return nil }
                result.insert(name)
            }
        }
        return result.isEmpty ? nil : result
    }

    private init(
        _ c: SequenceSession.Contract, in model: ProgramInterface, facts: ProgramFacts, requireConcrete: Bool
    ) throws {
        guard !c.native.isEmpty else { return }
        guard let start = model.functions[c.prefill], let step = model.functions[c.decode],
            Set(start.states.keys) == c.native, start.states.keys == step.states.keys
        else { throw Issue.incompatibleState }
        let a = start.states, b = step.states
        var unresolved = Set<String>()
        for key in c.native {
            guard let first = a[key], let next = b[key], first.type == next.type else {
                throw Issue.incompatibleState
            }
            let pin = c.stateShapes[key]
            let initial = try ProgramDimensions.template([first.shape, next.shape], with: pin)
            shapes[key] = initial
            sources[key] = pin == nil ? .endpoints : .declaration
            if initial.contains(where: { $0 < 0 }) { unresolved.insert(key) }
        }
        guard !unresolved.isEmpty else { return }

        // A common state namespace is necessary across functions. An
        // incompatible sibling must not silently win by dictionary order.
        let siblings = model.functions.filter { name, item in
            name != c.prefill && name != c.decode && item.states.keys == a.keys
        }
        for item in siblings.values {
            guard a.allSatisfy({ name, state in
                guard let other = item.states[name] else { return false }
                return state.type == other.type && state.shape.count == other.shape.count
            }) else { throw Issue.incompatibleState }
            for key in c.native {
                guard let shape = shapes[key], let sibling = item.states[key] else { throw Issue.incompatibleState }
                let unified = try ProgramDimensions.template([shape, sibling.shape], with: nil)
                if shape != unified { sources[key] = .siblingFunctions }
                shapes[key] = unified
            }
        }
        guard !facts.invalidMetadata, facts.invalidShapes.isDisjoint(with: c.native) else {
            if unresolved.allSatisfy({ shapes[$0]?.allSatisfy({ $0 > 0 }) == true }) { return }
            throw Issue.missingInitialShape
        }
        let witnesses = try Self.inputSymbols(facts, states: c.native, inputs: [start.inputs, step.inputs])
        let pairs = Self.cachePairs(a).filter { k, v in
            guard let x = shapes[k], let y = shapes[v], x.count == y.count, [4, 5].contains(x.count)
            else { return false }
            let axis = x.count - 2
            return x[axis] < 0 || y[axis] < 0
        }
        try bindLabels(facts, slots: unresolved, witnesses: witnesses)
        // A fixed V may bind K, which can resolve a symbol shared by a
        // second pair. Exhaust these constraints before using a context
        // limit. Each successful pass fills at least one unknown axis.
        for allowContext in [false, true] {
            while try bindCapacities(pairs, facts: facts, allowContext: allowContext) {
                try bindLabels(facts, slots: unresolved, witnesses: witnesses)
            }
        }
        for key in unresolved {
            guard let shape = shapes[key] else { throw Issue.incompatibleState }
            if shape.allSatisfy({ $0 > 0 }) { _ = try product(shape) }
            else if requireConcrete { throw Issue.missingInitialShape }
        }
    }

    /// Use only concrete descriptor axes with an identical model-owned
    /// label. A different input's sequence length conveys no such evidence.
    private static func inputSymbols(
        _ facts: ProgramFacts, states: Set<String>, inputs: [ProgramInterface.Ports]
    ) throws -> [String: Int] {
        let needed = Set(states.flatMap { facts.shapes[$0] ?? [] }.compactMap { axis -> String? in
            if case .symbol(let name) = axis { return name }
            return nil
        })
        guard !needed.isEmpty else { return [:] }
        var values = [String: Int]()
        for ports in inputs {
            for (name, port) in ports {
                guard let axes = facts.inputAxes(name), axes.contains(where: {
                    if case .symbol(let label) = $0 { return needed.contains(label) }
                    return false
                }) else { continue }
                guard axes.count == port.shape.count else { throw Issue.incompatibleState }
                for (n, axis) in zip(port.shape, axes) where n > 0 {
                    if case .fixed(let expected) = axis, n != expected { throw Issue.incompatibleState }
                    guard case .symbol(let label) = axis, needed.contains(label) else { continue }
                    guard values[label] == nil || values[label] == n else { throw Issue.incompatibleState }
                    values[label] = n
                }
            }
        }
        return values
    }

    private mutating func bindLabels(
        _ facts: ProgramFacts, slots: Set<String>, witnesses: [String: Int]
    ) throws {
        // Anonymous -1 dimensions stay independent, even within one shape.
        var symbols = witnesses
        for (port, axes) in facts.shapes {
            guard let shape = shapes[port] else { continue }
            guard shape.count == axes.count else { throw Issue.incompatibleState }
            for (n, axis) in zip(shape, axes) {
                if case .fixed(let expected) = axis, n > 0, expected != n { throw Issue.incompatibleState }
                guard case .symbol(let name) = axis else { continue }
                let key = ProgramFacts.key(name)
                guard !facts.conflicts(key) else { throw Issue.incompatibleState }
                for value in [n > 0 ? n : nil, facts.size(key)].compactMap({ $0 }) {
                    guard symbols[name] == nil || symbols[name] == value else { throw Issue.incompatibleState }
                    symbols[name] = value
                }
            }
        }
        for key in slots {
            guard let axes = facts.shapes[key] else { continue }
            let shape = axes.map { axis -> Int in
                switch axis {
                case .fixed(let n): n
                case .symbol(let name): symbols[name] ?? -1
                case .unknown: -1
                }
            }
            try constrain(key, using: shape)
        }
    }

    private mutating func constrain(
        _ key: String, using shape: [Int], source: Source = .modelMetadata
    ) throws {
        guard let old = shapes[key] else { throw Issue.incompatibleState }
        let unified = try ProgramDimensions.template([old, shape], with: nil)
        if old != unified {
            sources[key] = sources[key] == .endpoints ? source : .combined
            shapes[key] = unified
        }
    }

    private static func cachePairs(_ ports: ProgramInterface.Ports) -> [(String, String)] {
        var groups = [[String]: [String: [String]]]()
        for name in ports.keys {
            var words = ProgramSymbols.tokens(name)
            guard words.contains("cache") else { continue }
            // In key_values.3.key_cache the namespace is common to both
            // slots. A second independent role would be ambiguous.
            let roles = words.indices.filter { i in
                if words[i] == "key", i + 1 < words.count, words[i + 1] == "values" { return false }
                return ["k", "v", "key", "value"].contains(words[i])
            }
            guard roles.count == 1, let index = roles.first else { continue }
            let role = ["k", "key"].contains(words[index]) ? "k" : "v"
            words[index] = "#"
            groups[words, default: [:]][role, default: []].append(name)
        }
        return groups.values.compactMap { group in
            guard let keys = group["k"], keys.count == 1, let k = keys.first,
                let values = group["v"], values.count == 1, let v = values.first,
                let key = ports[k], let value = ports[v], key.type == value.type, key.type.isProbeFloat
            else { return nil }
            return (k, v)
        }
    }

    /// The exporter must identify its layout by geometry or bundle ABI.
    /// Never use max_position_embeddings as a cache capacity.
    private mutating func bindCapacities(
        _ pairs: [(String, String)], facts: ProgramFacts, allowContext: Bool
    ) throws -> Bool {
        guard !facts.conflicts("cache_capacity") else { return false }
        let context = allowContext && !facts.hasSlidingWindow ? facts.size("max_context_length") : nil
        let configured = facts.size("cache_capacity") ?? context
        var changed = false
        for (k, v) in pairs {
            guard let x = shapes[k], let y = shapes[v], x.count == y.count, [4, 5].contains(x.count)
            else { continue }
            let axis = x.count - 2
            let batch = x.count - 4
            guard x.indices.allSatisfy({ i in
                if i == axis { return true }
                if x[i] > 0 { return x[i] == y[i] }
                // A named, still dynamic batch can prove agreement of the
                // two layouts without supplying a numeric batch size.
                guard i == batch, y[i] < 0, let left = facts.shapes[k], let right = facts.shapes[v],
                    left.indices.contains(i), right.indices.contains(i), case .symbol = left[i]
                else { return false }
                return left[i] == right[i]
            }) else { continue }
            let heads = x[axis - 1], width = x[axis + 1]
            let packed = x.count == 5 && x[1] == 1 && facts.packedLanguageCache
            guard packed || (facts.size("num_key_value_heads") == heads && facts.size("head_dim") == width),
                !facts.conflicts("num_key_value_heads"), !facts.conflicts("head_dim"),
                facts.size("num_key_value_heads").map({ $0 == heads }) ?? true,
                facts.size("head_dim").map({ $0 == width }) ?? true,
                x.count == 4 || (!facts.conflicts("num_hidden_layers")
                    && (facts.size("num_hidden_layers").map({ $0 == x[0] }) ?? true))
            else { continue }
            let counterpart = max(x[axis], y[axis])
            if counterpart > 0, let explicit = facts.size("cache_capacity"), counterpart != explicit,
                sources[k] != .declaration && sources[v] != .declaration {
                throw Issue.incompatibleState
            }
            if x[axis] > 0 && y[axis] > 0 {
                guard x[axis] == y[axis] else { throw Issue.incompatibleState }
                continue
            }
            guard let capacity = counterpart > 0 ? counterpart : configured else { continue }
            let source: Source = counterpart > 0 ? .pairedBuffer : .modelMetadata
            var bound = x
            bound[axis] = capacity
            try constrain(k, using: bound, source: source)
            try constrain(v, using: bound, source: source)
            changed = true
        }
        return changed
    }
}
