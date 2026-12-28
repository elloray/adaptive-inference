extension ONNX {
    /// Only remove axis operations that adapt the singleton batch/direction
    /// dimensions of a proven forward recurrence. Every affected edge must be
    /// private to the adapter. Keep the external sequence ABI unchanged.
    struct RecurrentViews {
        enum Shape { case timeFirst, batchFirstOutput, timeFirstOutput }
        var adapters = Set<String>()
        var shapes = [String: Shape]()

        func validate(_ info: Port, rows: Int?, width: Int) throws {
            let expected: [Int?]
            switch shapes[info.name] {
            case .timeFirst: expected = [rows, 1, width]
            case .batchFirstOutput: expected = [1, rows, 1, width]
            case .timeFirstOutput: expected = [rows, 1, 1, width]
            case nil: throw AdaptiveError("unknown recurrent view")
            }
            try require(
                info.dtype == 1 && info.rank == expected.count
                    && zip(info.dimensions, expected).allSatisfy { $0 == nil || $0 == $1 },
                "ONNX recurrent value descriptor disagrees with graph")
        }
    }

    static func recurrentViews(
        _ nodes: [Node], weights: [String: Weight], rank: Int, output: String, opset: Int
    ) throws -> RecurrentViews {
        var views = RecurrentViews()
        let byName = Dictionary(uniqueKeysWithValues: nodes.map { ($0.output, $0) })
        var uses = [String: [Node]]()
        for node in nodes {
            for arg in node.inputs { uses[arg, default: []].append(node) }
        }
        func onlyReader(_ value: String) throws -> Node {
            guard value != output, let readers = uses[value], readers.count == 1 else {
                throw AdaptiveError("observable ONNX recurrent adapter")
            }
            return readers[0]
        }
        func isSwap(_ node: Node) -> Bool {
            node.op == "Transpose" && node.inputs.count == 1 && node.attributes == ["perm": .integers([1, 0, 2])]
        }
        func axes(_ node: Node, _ op: String, _ dims: Int, _ expected: [Int]) throws {
            guard node.op == op, node.inputs.count == 2, node.attributes.isEmpty,
                let spec = weights[node.inputs[1]], spec.dtype == 7, spec.rank == 1, let list = spec.indices,
                list.map({ $0 < 0 ? $0 + dims : $0 }).sorted() == expected
            else { throw AdaptiveError("expected singleton recurrent axis adapter") }
        }
        for node in nodes where ["RNN", "GRU", "LSTM"].contains(node.op) {
            guard node.inputs.count >= 3, opset >= 14 || node.attributes["layout"] == nil,
                case .integer(let layout) = node.attributes["layout"] ?? .integer(0),
                layout == 0 || layout == 1
            else { throw AdaptiveError("unsupported recurrent layout") }
            let squeeze = try onlyReader(node.output)
            try require(squeeze.inputs.first == node.output, "invalid recurrent output adapter")
            if layout == 1 {
                try require(rank == 3, "batch-first recurrent input must have rank three")
                try axes(squeeze, "Squeeze", 4, [2])
                views.shapes[node.output] = .batchFirstOutput
            } else {
                guard let before = byName[node.inputs[0]], try onlyReader(before.output).output == node.output else {
                    throw AdaptiveError("expected an explicit time-major input adapter")
                }
                if rank == 2 {
                    try axes(before, "Unsqueeze", 3, [1])
                    try axes(squeeze, "Squeeze", 4, [1, 2])
                } else {
                    try axes(squeeze, "Squeeze", 4, [1])
                    let after = try onlyReader(squeeze.output)
                    try require(isSwap(before) && isSwap(after), "invalid time-major transpose pair")
                    views.shapes[squeeze.output] = .timeFirst
                    views.adapters.insert(after.output)
                }
                views.shapes[before.output] = .timeFirst
                views.shapes[node.output] = .timeFirstOutput
                views.adapters.insert(before.output)
            }
            views.adapters.insert(squeeze.output)
        }
        return views
    }
}

extension ONNX.Lowering {
    mutating func recurrent(_ node: ONNX.Node, channels: Int) throws -> (steps: [Step], channels: Int) {
        let args = node.inputs, attrs = node.attributes
        guard let kind = RecurrentLayer.Kind(rawValue: node.op.lowercased()), (3...4).contains(args.count),
            weights[args[0]] == nil, case .integer(let h)? = attrs["hidden_size"], (1...65536).contains(h),
            (attrs["direction"] ?? .string("forward")) == .string("forward"),
            attrs.keys.allSatisfy({
                ["layout", "hidden_size", "direction", "activations"].contains($0)
                    || (kind == .gru && $0 == "linear_before_reset") || (kind == .lstm && $0 == "input_forget")
            }),
            (attrs["input_forget"] ?? .integer(0)) == .integer(0),
            case .integer(let linear) = attrs["linear_before_reset"] ?? .integer(0), linear == 0 || linear == 1
        else { throw AdaptiveError("expected a forward, zero-initialized RNN, GRU or LSTM") }
        let activations: [String]
        switch kind {
        case .rnn: activations = ["Tanh"]
        case .gru: activations = ["Sigmoid", "Tanh"]
        case .lstm: activations = ["Sigmoid", "Tanh", "Tanh"]
        }
        try require(
            attrs["activations"] == nil || attrs["activations"] == .strings(activations),
            "unsupported recurrent activation functions")
        let w = try parameter(args[1], gates: true), r = try parameter(args[2], gates: true)
        let bias = try args.count == 4 ? parameter(args[3]) : nil
        let layer = try RecurrentLayer(
            kind, hiddenSize: h, inputWeight: w, recurrentWeight: r, bias: bias, linearBeforeReset: linear == 1)
        let n = h * layer.gates
        for (index, key, width) in [(1, w, channels), (2, r, h)] {
            guard weights[args[index]]?.dimensions == [1, n, width], let original = matrices[key] else {
                throw AdaptiveError("invalid recurrent kernel dimensions")
            }
            matrices[key] = try Matrix(rows: n, columns: width, original.elements)
        }
        if args.count == 4 { try require(weights[args[3]]?.dimensions == [1, 2 * n], "invalid recurrent bias") }
        return ([Step(node.output, .recurrent(layer), inputs: [args[0]])], h)
    }
}
