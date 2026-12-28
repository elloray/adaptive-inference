/// A native buffer is allocated before the first call. Its size must not
/// depend on observing outputs, replaying an input, or guessing batch size.
struct ProgramStateBinding: Sendable {
    typealias Source = ProgramInference.ShapeSource
    private typealias Issue = ProgramInference.Issue
    private(set) var shapes = [String: [Int]]()
    private(set) var sources = [String: Source]()

    init() {}

    init(_ c: SequenceSession.Contract, in model: ProgramInterface, facts: ProgramFacts) throws {
        guard !c.native.isEmpty else { return }
        guard let a = model.functions[c.prefill]?.states, let b = model.functions[c.decode]?.states,
            Set(a.keys) == c.native, a.keys == b.keys else { throw Issue.incompatibleState }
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
        try bindLabels(facts, slots: unresolved)
        try inferCacheCapacity(a, facts: facts)
        // Capacity can fix a symbol shared with a non-cache state or
        // contradict a previously unbound symbol on another cache.
        if !facts.shapes.isEmpty { try bindLabels(facts, slots: unresolved) }
        for key in unresolved {
            guard let shape = shapes[key], shape.allSatisfy({ $0 > 0 }) else {
                throw Issue.missingInitialShape
            }
            _ = try product(shape)
        }
    }

    private mutating func bindLabels(_ facts: ProgramFacts, slots: Set<String>) throws {
        // Only a label explicitly shared by state-shape metadata equates
        // two dynamic axes. Anonymous -1 dimensions stay independent.
        var symbols = [String: Int]()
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

    /// Only fill the missing capacity axis of a corroborated, equal K/V
    /// pair. The exporter must identify its layout by geometry or by its
    /// bundle ABI. Never use max_position_embeddings or the prompt length.
    private mutating func inferCacheCapacity(_ ports: ProgramInterface.Ports, facts: ProgramFacts) throws {
        guard !facts.conflicts("cache_capacity"), !facts.conflicts("max_context_length") else { return }
        let configured = facts.size("cache_capacity") ?? (facts.hasSlidingWindow ? nil : facts.size("max_context_length"))
        var groups = [[String]: [String: [String]]]()
        for name in ports.keys {
            var words = ProgramSymbols.tokens(name)
            guard words.contains("cache"),
                let index = words.firstIndex(where: { ["k", "v", "key", "value"].contains($0) }) else { continue }
            let role = ["k", "key"].contains(words[index]) ? "k" : "v"
            words[index] = "#"
            groups[words, default: [:]][role, default: []].append(name)
        }
        for group in groups.values {
            guard let keys = group["k"], keys.count == 1, let k = keys.first,
                let values = group["v"], values.count == 1, let v = values.first,
                let key = ports[k], let value = ports[v], key.type == value.type, key.type.isProbeFloat,
                let x = shapes[k], let y = shapes[v], x.count == y.count, [4, 5].contains(x.count)
            else { continue }
            let axis = x.count - 2
            guard x[axis] < 0 || y[axis] < 0,
                x.indices.allSatisfy({ $0 == axis || (x[$0] > 0 && x[$0] == y[$0]) }) else { continue }
            let heads = x[axis - 1], width = x[axis + 1]
            let packed = x.count == 5 && x[1] == 1 && facts.packedLanguageCache
            guard packed || (facts.size("num_key_value_heads") == heads && facts.size("head_dim") == width),
                !facts.conflicts("num_key_value_heads"), !facts.conflicts("head_dim"),
                facts.size("num_key_value_heads").map({ $0 == heads }) ?? true,
                facts.size("head_dim").map({ $0 == width }) ?? true,
                x.count == 4 || (facts.size("num_hidden_layers").map({ $0 == x[0] }) ?? true)
            else { continue }
            let counterpart = max(x[axis], y[axis])
            if counterpart > 0, let explicit = facts.size("cache_capacity"), counterpart != explicit,
                sources[k] != .declaration && sources[v] != .declaration {
                throw Issue.incompatibleState
            }
            guard let capacity = counterpart > 0 ? counterpart : configured else { continue }
            let source: Source = counterpart > 0 ? .pairedBuffer : .modelMetadata
            var bound = x
            bound[axis] = capacity
            try constrain(k, using: bound, source: source)
            try constrain(v, using: bound, source: source)
        }
    }
}
