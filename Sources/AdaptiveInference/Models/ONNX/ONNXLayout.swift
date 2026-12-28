extension ONNX {
    /// Solve the order of the time and channel axes before resolving widths.
    /// Conv requires NCS. MatMul, normalization and Attention require NSC.
    /// An explicit [0,2,1] transpose toggles the constraint. Conflicting
    /// branches fail instead of silently reinterpreting a sequence as channels.
    static func layout(
        _ nodes: [Node], weights: [String: Weight], inputs: [Port], adapters: Set<String>
    ) throws
        -> (nodes: [Node], channels: Set<String>)
    {
        var pending = nodes.sorted { $0.output < $1.output }
        var result = [Node](), swapped = Dictionary(uniqueKeysWithValues: inputs.map { ($0.name, false) })
        var initial: Bool? = inputs.first?.rank == 4 ? true : nil
        // The channel dimension must be known. A symbolic time axis can
        // disambiguate NCS for standalone pointwise or reduction graphs.
        for port in inputs where port.rank == 3 && port.dimensions[1...].contains(nil) {
            let ncs = port.dimensions[2] == nil
            try require(initial == nil || initial == ncs, "conflicting ONNX sequence dimensions")
            initial = ncs
        }
        while !pending.isEmpty {
            let ready = pending.filter { node in
                node.inputs.allSatisfy { $0.isEmpty || swapped[$0] != nil || weights[$0] != nil }
            }
            try require(!ready.isEmpty, "cyclic ONNX dependency")
            for node in ready {
                let sources = node.inputs.compactMap { swapped[$0] }
                guard let parity = sources.first, sources.allSatisfy({ $0 == parity }) else {
                    throw AdaptiveError("incompatible or constant-only ONNX inputs")
                }
                let requireChannels: Bool?
                let adapter = adapters.contains(node.output)
                switch node.op {
                case "RNN", "GRU", "LSTM": requireChannels = false
                case "Transpose" where adapter: requireChannels = false
                case "Conv": requireChannels = true
                case "BatchNormalization": requireChannels = inputs.first?.batched
                case "Gather", "MatMul", "Gemm", "Einsum", "LayerNormalization", "RMSNormalization", "Attention", "RotaryEmbedding":
                    requireChannels = false
                case "Transpose":
                    try require(
                        inputs.first?.rank == 3 && node.inputs.count == 1
                            && node.attributes == ["perm": .integers([0, 2, 1])],
                        "unsupported ONNX transpose")
                    requireChannels = nil
                default: requireChannels = nil
                }
                if let requireChannels {
                    let orientation = requireChannels != parity
                    try require(initial == nil || initial == orientation, "inconsistent ONNX axis order")
                    initial = orientation
                }
                for name in node.outputs { swapped[name] = node.op == "Transpose" && !adapter ? !parity : parity }
                result.append(node)
            }
            pending.removeAll { swapped[$0.output] != nil }
        }
        let first = initial ?? false
        let channels = Set(swapped.compactMap { $0.value != first ? $0.key : nil })
        return (result, channels)
    }
}

extension ONNX.Lowering {
    func channelAxis(_ value: String) -> Int { channelsFirst.contains(value) ? 1 : rank - 1 }

    mutating func convolution(_ node: ONNX.Node, channels: Int) throws -> (steps: [Step], channels: Int) {
        let args = node.inputs, attrs = node.attributes
        guard rank == 3, (2...3).contains(args.count), channelsFirst.contains(args[0]),
            let w = weights[args[1]], w.rank == 3, let filter = w.matrix,
            attrs.keys.allSatisfy({ ["kernel_shape", "strides", "pads", "auto_pad", "group", "dilations"].contains($0) }),
            (attrs["kernel_shape"] ?? .integers([w.dimensions[2]])) == .integers([w.dimensions[2]]),
            (attrs["strides"] ?? .integers([1])) == .integers([1]),
            case .integer(let groups) = attrs["group"] ?? .integer(1),
            case .integers(let rates) = attrs["dilations"] ?? .integers([1]), rates.count == 1,
            case .string(let padding) = attrs["auto_pad"] ?? .string("NOTSET")
        else { throw AdaptiveError("expected a unit-stride ONNX Conv with a constant [O,I/group,K] filter") }
        let taps = w.dimensions[2]
        let extent = try TemporalConvolution(taps: taps, dilation: rates[0], groups: groups).left
        let left: Int
        switch padding {
        case "NOTSET":
            guard case .integers(let pads) = attrs["pads"] ?? .integers([0, 0]), pads.count == 2,
                (0...extent).contains(pads[0]), pads[1] == extent - pads[0]
            else { throw AdaptiveError("ONNX Conv must preserve sequence length") }
            left = pads[0]
        case "SAME_LOWER", "SAME_UPPER":
            try require(attrs["pads"] == nil, "conflicting ONNX padding")
            left = padding == "SAME_LOWER" ? (extent + 1) / 2 : extent / 2
        case "VALID" where extent == 0 && attrs["pads"] == nil: left = 0
        default: throw AdaptiveError("unsupported ONNX temporal padding")
        }
        let conv = try TemporalConvolution(taps: taps, dilation: rates[0], groups: groups, paddingLeft: left)
        try conv.validate(filter: filter, width: channels)
        let key = try parameter(args[1])
        let op: Step.Kernel = taps == 1 && groups == 1 ? .projection(key) : .convolution(conv, weight: key)
        let product = args.count == 3 ? temporary() : node.output
        var result = [Step(product, op, inputs: [args[0]])]
        if args.count == 3 {
            try require(weights[args[2]]?.dimensions == [filter.rows], "invalid ONNX Conv bias")
            result.append(Step(node.output, .bias(try parameter(args[2])), inputs: [product]))
        }
        return (result, filter.rows)
    }
}
