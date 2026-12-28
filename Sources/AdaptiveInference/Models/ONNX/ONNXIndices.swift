extension ONNX {
    struct IndexGraph {
        let nodes: [Node]
        let weights: [String: Weight]
        let hints: [Port]
        let translations: [String: IndexTranslation]
    }

    /// Follow the indices operand backwards, never the spelling of an input.
    /// Keep a typed proof through aliases and scalar arithmetic. Record
    /// it per reader, since one input may reach several different rows.
    static func resolveIndices(
        _ nodes: [Node], inputs: [Port], outputs: [Port], hints: [Port],
        weights: [String: Weight], opset: Int
    ) throws -> IndexGraph {
        guard nodes.contains(where: { $0.op == "Gather" }) else {
            return IndexGraph(nodes: nodes, weights: weights, hints: hints, translations: [:])
        }
        struct Source {
            let input: Port
            let type: Int
            let mapping: IndexTranslation
        }
        var names = Set(weights.keys)
        var definitions = [String: Node](), sources = [String: Source]()
        for port in inputs {
            try require(names.insert(port.name).inserted, "duplicate ONNX input or initializer")
            if port.dtype == 6 || port.dtype == 7 {
                let mapping = try IndexTranslation(type: port.dtype == 6 ? .int32 : .int64)
                sources[port.name] = Source(input: port, type: port.dtype, mapping: mapping)
            }
        }
        for node in nodes {
            for name in node.outputs {
                try require(name != "input" && names.insert(name).inserted, "duplicate or reserved ONNX result")
                definitions[name] = node
            }
        }
        var visiting = Set<String>(), folded = Set<String>(), constants = Set<String>()
        func source(_ name: String) throws -> Source {
            if let value = sources[name] { return value }
            guard let node = definitions[name], node.outputs.count == 1, visiting.insert(name).inserted else {
                throw AdaptiveError("unresolved or cyclic ONNX index expression")
            }
            defer { visiting.remove(name) }
            let args = node.inputs, attrs = node.attributes
            let result: Source
            switch node.op {
            case "Identity" where args.count == 1 && attrs.isEmpty:
                result = try source(args[0])
            case "Cast" where args.count == 1:
                let prior = try source(args[0])
                guard case .integer(let type)? = attrs["to"],
                    type == 6 || type == 7,
                    attrs.keys.allSatisfy({ $0 == "to" || (opset >= 19 && $0 == "saturate") }),
                    (attrs["saturate"] ?? .integer(1)) == .integer(1)
                else { throw AdaptiveError("expected a signed integer ONNX index cast") }
                // A narrowing conversion is accepted only on the subset
                // where the intermediate value is exactly representable.
                let mapped = try prior.mapping.applying(type: type == 6 ? .int32 : .int64)
                result = Source(input: prior.input, type: type, mapping: mapped)
            case "Add", "Sub", "Mul":
                guard args.count == 2, attrs.isEmpty else { throw AdaptiveError("invalid index arithmetic") }
                let index = weights[args[0]] == nil ? 0 : 1
                let prior = try source(args[index])
                let key = args[1 - index]
                guard let constant = weights[key], constant.rank <= 1, constant.dtype == prior.type,
                    let values = constant.indices, values.count == 1, let value = Int64(exactly: values[0]) else {
                    throw AdaptiveError("expected one integer index and a same-type scalar constant")
                }
                constants.insert(key)
                let type: TensorProgram.Input.IndexType = prior.type == 6 ? .int32 : .int64
                let mapped: IndexTranslation
                switch node.op {
                case "Mul": mapped = try prior.mapping.applying(multiplier: value, type: type)
                case "Sub" where index == 1:
                    mapped = try prior.mapping.applying(multiplier: -1, adding: Int128(value), type: type)
                case "Sub": mapped = try prior.mapping.applying(adding: -Int128(value), type: type)
                default: mapped = try prior.mapping.applying(adding: Int128(value), type: type)
                }
                result = Source(input: prior.input, type: prior.type, mapping: mapped)
            default: throw AdaptiveError("unsupported ONNX index producer")
            }
            folded.insert(name)
            sources[name] = result
            return result
        }

        var translations = [String: IndexTranslation]()
        var rewritten = [Node]()
        for node in nodes {
            guard node.op == "Gather", node.inputs.count == 2 else {
                rewritten.append(node)
                continue
            }
            let path = try source(node.inputs[1])
            let port = path.input.name
            translations[node.output] = path.mapping
            rewritten.append(Node(index: port, on: node))
        }
        rewritten.removeAll { folded.contains($0.output) }
        let readers = Set(rewritten.flatMap(\.inputs))
        guard folded.isDisjoint(with: readers), outputs.allSatisfy({ !folded.contains($0.name) }) else {
            throw AdaptiveError("ONNX index expression escapes a lookup")
        }
        let discarded = constants.subtracting(readers)
        var preserved = [Port](), checked = Set<String>()
        for info in hints {
            try require(checked.insert(info.name).inserted, "duplicate ONNX value declaration")
            if folded.contains(info.name), let known = sources[info.name] {
                try require(
                    info.dtype == known.type && info.rank == known.input.rank
                        && zip(info.dimensions, known.input.dimensions).allSatisfy { $0 == nil || $0 == $1 },
                    "index declaration disagrees with integer producer")
            } else if discarded.contains(info.name) {
                try require(weights[info.name]?.matches(info) == true, "index constant declaration mismatch")
            } else { preserved.append(info) }
        }
        return IndexGraph(
            nodes: rewritten, weights: weights.filter { !discarded.contains($0.key) },
            hints: preserved, translations: translations)
    }
}
