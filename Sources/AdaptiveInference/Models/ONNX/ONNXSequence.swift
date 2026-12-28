extension ONNX {
    struct ManagedCache {
        let names: TensorProgram.CachePorts
        let heads, width: Int
    }

    struct SequenceInterface {
        let nodes: [Node]
        let inputs: [Port]
        let output: Port
        let position: String?
        let caches: [String: ManagedCache]
        let recurrences: [String: TensorProgram.RecurrentPorts]
    }

    /// Fold only typed feedback edges with private readers and writers.
    /// Port roles come from the standard operator schema, never from names.
    static func sequenceInterface(
        _ nodes: [Node], inputs: [Port], outputs: [Port], weights: [String: Weight],
        hints: [Port], opset: Int
    ) throws -> SequenceInterface {
        let ports = inputs + outputs
        // A position input and a user index input can both be Int64.
        // The operator's formal operand decides who supplies it.
        let positionNames = Set(nodes.compactMap { node -> String? in
            node.op == "RotaryEmbedding" && node.inputs.count == 4 ? node.inputs[3] : nil
        })
        let positionInputs = inputs.filter { positionNames.contains($0.name) }
        let position = positionInputs.first
        try require(
            positionInputs.count <= 1 && positionNames.count == positionInputs.count
                && Set(ports.map(\.name)).count == ports.count
                && inputs.allSatisfy { [1, 6, 7].contains($0.dtype) } && outputs.allSatisfy { $0.dtype == 1 }
                && ports.allSatisfy { weights[$0.name] == nil },
            "duplicate, defaulted or unsupported ONNX interface")
        if ports.allSatisfy({ $0.rank == 4 }) {
            return try imageInterface(nodes, inputs: inputs, outputs: outputs)
        }
        if let position {
            try require(position.dtype == 7 && position.rank == 2 && position.dimensions[0] == 1, "invalid position_ids shape")
        }
        let source = Dictionary(uniqueKeysWithValues: inputs.map { ($0.name, $0) })
        let sink = Dictionary(uniqueKeysWithValues: outputs.map { ($0.name, $0) })
        var claimed = Set<String>(), stripped = [Node]()
        var recurrences = [String: TensorProgram.RecurrentPorts]()
        for node in nodes where node.outputs.count > 1 && ["RNN", "GRU", "LSTM"].contains(node.op) {
            let cell = node.op == "LSTM"
            guard node.inputs.count == (cell ? 7 : 6), node.outputs.count == (cell ? 3 : 2),
                node.inputs[4].isEmpty, case .integer(let h)? = node.attributes["hidden_size"],
                recurrences[node.output] == nil
            else { throw AdaptiveError("incomplete recurrent feedback") }
            for index in 0..<(cell ? 2 : 1) {
                guard let before = source[node.inputs[5 + index]], let after = sink[node.outputs[1 + index]],
                    before.dtype == 1, after.dtype == 1, before.dimensions == [1, 1, h],
                    after.dimensions == before.dimensions, claimed.insert(before.name).inserted,
                    claimed.insert(after.name).inserted
                else { throw AdaptiveError("invalid or shared recurrent state port") }
            }
            recurrences[node.output] = .init(
                initialHidden: node.inputs[5], finalHidden: node.outputs[1],
                initialCell: cell ? node.inputs[6] : nil, finalCell: cell ? node.outputs[2] : nil)
        }
        let past = source.filter { $0.value.rank == 4 }
        let present = sink.filter { $0.value.rank == 4 }
        let reserved = claimed.union(past.keys).union(present.keys)
        let privatePorts = reserved.union(positionInputs.map { $0.name })
        let data = try inputs.filter { !privatePorts.contains($0.name) }.map { port -> Port in
            if port.dtype == 1 { return port }
            for node in nodes where node.inputs.contains(port.name) {
                try require(
                    node.op == "Gather" && node.inputs.count == 2 && node.inputs[1] == port.name
                        && node.inputs[0] != port.name, "unsupported use of ONNX integer data")
            }
            return try Port(expandingIndex: port)
        }
        let results = outputs.filter { !privatePorts.contains($0.name) }
        guard let first = data.first, let output = results.first, results.count == 1, data.count <= 32,
            first.rank == 2 || first.rank == 3, data.allSatisfy({ $0.rank == first.rank }), output.rank == first.rank
        else { throw AdaptiveError("expected synchronized sequences and one data output") }

        var caches = [String: ManagedCache]()
        for node in nodes {
            if node.outputs.count > 1, recurrences[node.output] != nil,
                ["RNN", "GRU", "LSTM"].contains(node.op)
            {
                stripped.append(Node(removingState: node, keeping: node.inputs[3].isEmpty ? 3 : 4))
            } else if node.op == "RotaryEmbedding" && node.inputs.count == 4 {
                guard let position, node.inputs[3] == position.name else {
                    throw AdaptiveError("expected a shared position_ids input")
                }
                stripped.append(Node(managing: position, on: node))
            } else if node.op == "Attention" && node.outputs.count == 3 {
                guard opset >= 23, first.rank == 3, node.inputs.count == 6, node.inputs[3].isEmpty,
                    caches[node.output] == nil, let k = past[node.inputs[4]], let v = past[node.inputs[5]],
                    let nextK = present[node.outputs[1]], let nextV = present[node.outputs[2]],
                    k.dtype == 1, v.dtype == 1, k.dimensions[0] == 1, let heads = k.dimensions[1], k.dimensions[2] == nil,
                    let width = k.dimensions[3], [v, nextK, nextV].allSatisfy({ $0.dimensions == k.dimensions })
                else { throw AdaptiveError("invalid Attention past/present contract") }
                for port in [k, v, nextK, nextV] {
                    try require(claimed.insert(port.name).inserted, "shared ONNX state port")
                }
                let names = TensorProgram.CachePorts(
                    pastKey: k.name, pastValue: v.name, presentKey: nextK.name, presentValue: nextV.name)
                caches[node.output] = ManagedCache(names: names, heads: heads, width: width)
                stripped.append(Node(removingState: node, keeping: 3))
            } else {
                stripped.append(node)
            }
        }
        try require(
            claimed == reserved && hints.allSatisfy { !privatePorts.contains($0.name) }
                && stripped.allSatisfy { node in
                    (node.op == "Clip" || !node.inputs.contains("")) && privatePorts.isDisjoint(with: node.inputs)
                        && privatePorts.isDisjoint(with: node.outputs)
                },
            "unpaired, shared, or observable ONNX state ports")
        return SequenceInterface(
            nodes: stripped, inputs: data, output: output, position: position?.name,
            caches: caches, recurrences: recurrences)
    }

    static func verifyCaches(_ caches: [String: ManagedCache], program: TensorProgram) throws {
        let carries = program.recurrentPorts
        if caches.isEmpty && carries.isEmpty { return }
        guard let schema = program.stateSchema else {
            throw AdaptiveError("explicit state requires a dynamic causal graph")
        }
        let writers = schema.slots.filter { $0.kind != .position }
        // A dead feedback branch must not silently disappear. A second,
        // implicit writer would have reset at the file's next invocation.
        try require(
            Set(writers.map(\.node)) == Set(caches.keys).union(carries.keys),
            "unpaired or pruned state writer")
        for slot in writers {
            switch slot.kind {
            case .keyValue:
                guard let geometry = slot.attention, let pair = caches[slot.node],
                    pair.heads == geometry.kvHeads, pair.width == geometry.width
                else { throw AdaptiveError("Attention cache dimensions disagree with the live graph") }
            case .recurrent:
                guard let pair = carries[slot.node], slot.recurrentPorts == pair else {
                    throw AdaptiveError("missing recurrent state pair")
                }
            default: throw AdaptiveError("unexpected implicit state writer")
            }
        }
    }
}
