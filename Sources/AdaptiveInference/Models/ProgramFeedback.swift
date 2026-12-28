/// Infer a bounded stream from a complete, specialized public interface.
/// Every connection must identify a producer in each participating phase.
/// If any state-like edge is ambiguous we reject the whole proposal.
struct ProgramFeedback {
    typealias Issue = ProgramInference.Issue
    typealias Function = ProgramInterface.Function
    let contract: SequenceSession.Contract
    let sources: [String: ProgramInference.LinkSource]

    private struct Name {
        enum Direction { case before, after, plain }
        let raw: String
        let stem: [String]
        let direction: Direction
        let recurrent: Bool
        let stateRole: Bool
        let control: Bool
        let context: Bool

        init(_ value: String) {
            raw = value
            var words = ProgramSymbols.tokens(value)
            let previous: Set<String> = ["past", "previous", "prev", "prior", "old"]
            let updated: Set<String> = ["present", "next", "updated", "new", "initial", "seed"]
            let state: Set<String> = ["state", "cache", "kv", "key", "value", "keys", "values", "k", "v", "memory"]
            let controls: Set<String> = [
                "token", "tokens", "ids", "indices", "position", "positions", "mask", "masks", "logits",
                "slot", "offset", "length", "lengths", "step", "count", "index", "id", "timestamp",
            ]
            control = !controls.isDisjoint(with: words)
            context = !Set(["prefix", "context", "encoder", "memory", "retained"]).isDisjoint(with: words)
            let named = !state.isDisjoint(with: words)
            var role = Direction.plain
            if let first = words.first {
                if previous.contains(first) || (named && ["in", "input"].contains(first)) {
                    role = .before
                } else if updated.contains(first) || (named && ["out", "output"].contains(first)) {
                    role = .after
                }
                if role != .plain { words.removeFirst() }
            }
            // Exporters can put a phase marker after a namespace, as
            // in layer3.past_key_values.7.key. Keep the namespace intact.
            var start = 0
            if role == .plain, named {
                let markers = words.indices.filter { previous.contains(words[$0]) || updated.contains(words[$0]) }
                if markers.count == 1, let index = markers.first, index + 1 < words.count {
                    start = index
                    role = previous.contains(words.remove(at: index)) ? .before : .after
                }
            }
            if role == .plain, named, let last = words.last {
                if ["in", "input"].contains(last) { role = .before }
                if ["out", "output"].contains(last) { role = .after }
                if role != .plain { words.removeLast() }
            }
            // past_key_values.7.key and present.7.key refer to the same
            // indexed slot. Never drop the layer number or K/V distinction.
            if words.count > start + 2, words.dropFirst(start).starts(with: ["key", "values"]),
                let tail = words.last, ["key", "value", "k", "v"].contains(tail) {
                words.removeSubrange(start..<(start + 2))
            }
            direction = role
            if role != .plain || named {
                words = words.map { $0 == "k" ? "key" : $0 == "v" ? "value" : $0 }
            }
            stem = words
            recurrent = named || (role != .plain && !words.isEmpty)
            stateRole = named
        }

        func accepts(_ producer: Name) -> Bool {
            if raw == producer.raw { return true }
            guard !stem.isEmpty, stem == producer.stem, direction != .after, producer.direction != .before
            else { return false }
            return direction == .before || producer.direction == .after
        }
    }

    static func infer(_ model: ProgramInterface) throws -> Self {
        let functions = model.functions
        guard !functions.isEmpty, !functions.keys.contains(where: { $0.hasPrefix(SequenceBindings.prefix) })
        else { throw Issue.unknownPhases }
        if functions.count == 1, let name = functions.keys.first {
            return try connect(name, name, in: model, conventional: false)
        }
        let symbols = functions.keys.map { ($0, ProgramSymbols.tokens($0)) }
        var pairs = [(String, String)]()
        for (start, a) in symbols {
            for (step, b) in symbols where start != step && a.dropLast() == b.dropLast() {
                switch (a.last ?? "", b.last ?? "") {
                case ("prefill", "decode"), ("prefill", "step"), ("start", "step"), ("encode", "decode"):
                    pairs.append((start, step))
                default: continue
                }
            }
        }
        guard pairs.count <= 1 else { throw Issue.ambiguousPhases }
        if let pair = pairs.first {
            return try connect(pair.0, pair.1, in: model, conventional: true)
        }

        // Without phase labels require a directional, repeated state edge.
        // Never order two native functions by enumeration or tensor length.
        guard functions.count == 2, let a = functions.keys.min(), let b = functions.keys.max() else {
            throw Issue.unknownPhases
        }
        let candidates = [(a, b), (b, a)].compactMap { pair in
            try? connect(pair.0, pair.1, in: model, conventional: false)
        }
        guard let only = candidates.first else { throw Issue.unknownPhases }
        guard candidates.count == 1 else { throw Issue.ambiguousPhases }
        return only
    }

    private static func connect(
        _ start: String, _ step: String, in model: ProgramInterface, conventional: Bool
    ) throws -> Self {
        guard let a = model.functions[start], let b = model.functions[step],
            a.states.keys == b.states.keys, !b.outputs.isEmpty else { throw Issue.incompatibleState }
        let native = Set(a.states.keys)
        var extra = Set(b.inputs.keys).subtracting(a.inputs.keys)
        let first = a.outputs.keys.sorted().map(Name.init)
        let later = b.outputs.keys.sorted().map(Name.init)
        // When the prompt also consumes prior state, it remains a caller
        // input on that first invocation. Never synthesize a zero seed.
        for key in b.inputs.keys where a.inputs[key] != nil {
            let input = Name(key)
            if !input.control, input.direction == .before && input.stateRole {
                extra.insert(key)
            }
        }
        var links = [String: String](), prompt = [String: String](), retained = [String: String]()
        var sources = [String: ProgramInference.LinkSource]()
        var unmatched = Set<String>()
        for key in extra.sorted() {
            let input = Name(key)
            // Token, mask, index and position ports can have the same
            // producer name but require a new application value every step.
            if input.control { continue }
            let initial = first.filter { input.accepts($0) }
            let updates = later.filter { input.accepts($0) }
            guard initial.count <= 1, updates.count <= 1 else { throw Issue.ambiguousFeedback }
            guard let seed = initial.first else {
                if !updates.isEmpty || input.recurrent {
                    throw Issue.incompatibleFeedback
                }
                unmatched.insert(key)
                continue
            }
            guard let spec = b.inputs[key], let value = a.outputs[seed.raw], value.type == spec.type,
                !native.contains(key) else { throw Issue.incompatibleFeedback }
            if let seedInput = a.inputs[key] {
                guard seedInput.type == spec.type, seedInput.shape.count == spec.shape.count else {
                    throw Issue.incompatibleFeedback
                }
            }
            var shapes = [spec.shape, value.shape]
            if let update = updates.first {
                guard let next = b.outputs[update.raw], next.type == spec.type else {
                    throw Issue.incompatibleFeedback
                }
                shapes.append(next.shape)
                links[key] = update.raw
                if seed.raw != update.raw { prompt[key] = seed.raw }
            } else {
                // A missing recurrent update cannot turn a previous cache
                // into a permanently retained copy of the prompt.
                guard conventional, seed.raw == key, input.direction == .plain else {
                    throw Issue.incompatibleFeedback
                }
                guard input.context else {
                    if input.recurrent { throw Issue.incompatibleFeedback }
                    continue
                }
                retained[key] = seed.raw
            }
            guard (try? ProgramDimensions.template(shapes, with: nil)) != nil else {
                throw Issue.incompatibleFeedback
            }
            sources[key] = seed.raw == key && (updates.first?.raw ?? key) == key ? .sharedName : .pairedNames
        }
        if conventional, !unmatched.isEmpty {
            let initial = links.merging(prompt) { _, seed in seed }
            let inferred = try structural(
                a, b, slots: unmatched, prompt: Set(initial.values).union(retained.values),
                updates: Set(links.values))
            for (key, output) in inferred {
                links[key] = output
                sources[key] = .uniqueSignature
            }
        }
        let c = SequenceSession.Contract(
            prefill: start, decode: step, limit: SequenceBindings.maximumSteps,
            links: links, retained: retained, native: native, promptLinks: prompt)
        guard !sources.isEmpty || !native.isEmpty else { throw Issue.unknownPhases }
        if !conventional {
            guard links.keys.contains(where: { sources[$0] == .pairedNames && Name($0).direction == .before })
            else { throw Issue.unknownPhases }
        }
        guard Set(links.values).count == links.count, c.hiddenPrompt.count == sources.count,
            native.isDisjoint(with: sources.keys), !Set(b.outputs.keys).isSubset(of: links.values) else {
            throw Issue.ambiguousFeedback
        }
        return Self(contract: c, sources: sources)
    }

    /// Exclude independently named prompt/update producers before comparing
    /// the remaining public signatures. A changing public signal witnesses the
    /// phase change. It must not be consumed as an anonymous state edge.
    private static func structural(
        _ a: Function, _ b: Function, slots: Set<String>, prompt: Set<String>, updates: Set<String>
    ) throws -> [String: String] {
        let names = Set(a.outputs.keys).subtracting(prompt)
        guard a.inputs.keys.allSatisfy({ b.inputs[$0] != nil }),
            names == Set(b.outputs.keys).subtracting(updates) else { return [:] }
        let signals = names.filter { name in
            a.inputs.contains { key, x in
                guard let y = b.inputs[key], x != y, x.type == y.type, x.shape.count == y.shape.count else {
                    return false
                }
                return a.outputs[name] == x && b.outputs[name] == y
            }
        }
        guard !signals.isEmpty else { return [:] }
        let candidates = names.subtracting(signals).filter { name in
            let role = Name(name)
            guard !role.control, !role.recurrent, let output = b.outputs[name] else { return false }
            return output.type.isProbeFloat && output.shape.count >= 2 && output.shape.contains(where: { $0 < 0 })
        }
        guard !candidates.isEmpty else { return [:] }
        var options = [String: Set<String>]()
        for key in slots {
            guard let input = b.inputs[key], input.type.isProbeFloat,
                input.shape.contains(where: { $0 < 0 }), !Name(key).recurrent else { continue }
            options[key] = Set(candidates.filter { name in
                guard let seed = a.outputs[name], let update = b.outputs[name],
                    seed.type == input.type, update.type == input.type,
                    seed.shape.count == input.shape.count, update.shape.count == input.shape.count
                else { return false }
                // A fixed consumer axis cannot accept a producer wildcard.
                // A dynamic input may admit a more specific producer.
                return input.shape.indices.allSatisfy { i in
                    let x = input.shape[i], y = seed.shape[i], z = update.shape[i]
                    if x > 0 { return x == y && x == z }
                    return y < 0 || z < 0 || y == z
                }
            })
        }
        guard options.values.contains(where: { !$0.isEmpty }) else { return [:] }
        guard options.count == slots.count, options.count == candidates.count else {
            throw Issue.ambiguousFeedback
        }
        // Every unique perfect matching has a forced edge. With no
        // singleton left, there is either no solution or an alternating
        // cycle. Both require an explicit contract, never a port-order tie.
        var result = [String: String]()
        while !options.isEmpty {
            guard let forced = options.first(where: { $0.value.count == 1 }),
                let output = forced.value.first else { throw Issue.ambiguousFeedback }
            result[forced.key] = output
            options.removeValue(forKey: forced.key)
            for key in Array(options.keys) { options[key]?.remove(output) }
        }
        return result
    }
}
