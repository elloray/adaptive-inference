extension ONNX {
    /// Synchronized sequences, optionally with a fixed batch of one. Flatten
    /// only that batch. TensorProgram checks edge shapes, cycles and parameter
    /// dimensions before pruning unreachable values.
    static func lower(
        _ nodes: [Node], inputs: [Port], output: Port, hints: [Port],
        weights original: [String: Weight], opset: Int, budget: Int, cachePorts: [String: ManagedCache],
        recurrentPorts: [String: TensorProgram.RecurrentPorts], translations: [String: IndexTranslation] = [:]
    ) throws -> TensorProgram {
        guard let input = inputs.first else { throw AdaptiveError("missing ONNX inputs") }
        var symbols = Set(original.keys)
        for port in inputs {
            try require(symbols.insert(port.name).inserted, "duplicate input or overridable ONNX initializer")
        }
        var readers = [String: Int]()
        for node in nodes {
            for result in node.outputs {
                try require(
                    result != "input" && symbols.insert(result).inserted,
                    "reserved or duplicate ONNX output")
            }
            for name in node.inputs where !name.isEmpty { readers[name, default: 0] += 1 }
        }
        try require(
            nodes.contains { $0.outputs.contains(output.name) } && readers.keys.allSatisfy(symbols.contains)
                && inputs.allSatisfy { readers[$0.name] != nil }
                && original.keys.allSatisfy { readers[$0] != nil }, "unresolved ONNX graph or unused initializer")

        let (graph, weights) = try foldParameters(
            nodes, weights: original, output: output.name, opset: opset, budget: budget)
        typealias Step = TensorProgram.Step
        var steps = [Step]()
        let folded = try foldAttention(
            graph, weights: weights, output: output.name, rank: input.rank, opset: opset, caches: cachePorts)
        let views = try recurrentViews(
            folded.nodes, weights: weights, rank: input.rank, output: output.name, opset: opset)
        let order = try layout(folded.nodes, weights: weights, inputs: inputs, adapters: views.adapters)
        let channelsFirst = order.channels.contains(input.name)
        let shape = try input.sequence(channelsFirst: channelsFirst)
        let image = try input.rank == 4 ? input.spatialShape() : nil
        try require(image != nil || (shape.rows ?? 1) <= 2048, "too many ONNX rows")
        try folded.validate(rows: shape.rows)
        var context = Lowering(
            weights: weights, symbols: symbols, rank: input.rank, opset: opset,
            channelsFirst: order.channels, sequenceRows: shape.rows, image: image, remaining: budget / 4)
        let ports = try inputs.map { port -> TensorProgram.Input in
            let other = try port.sequence(channelsFirst: channelsFirst)
            try require(other.rows == shape.rows, "expected synchronized ONNX sequence lengths")
            if port.dtype == 6 || port.dtype == 7 {
                try require(!channelsFirst && other.width == 1, "invalid ONNX index order")
                return .init(port.name, indices: port.dtype == 6 ? .int32 : .int64)
            }
            return .init(port.name, width: other.width)
        }
        var widths = Dictionary(uniqueKeysWithValues: ports.map { ($0.name, $0.width) })
        for node in order.nodes {
            if let region = folded.regions[node.output] {
                steps.append(Step(node.output, region.kernel, inputs: node.inputs))
                widths[node.output] = region.geometry.queryWidth
            } else if views.adapters.contains(node.output) {
                guard let arg = node.inputs.first, let width = widths[arg] else {
                    throw AdaptiveError("missing recurrent adapter input")
                }
                steps.append(Step(node.output, .identity, inputs: [arg]))
                widths[node.output] = width
            } else if node.op == "Split" {
                let pieces = try context.split(node, widths: widths)
                for (step, width) in pieces {
                    steps.append(step)
                    widths[step.name] = width
                }
            } else {
                let added = try context.lower(node, widths: widths)
                steps.append(contentsOf: added.steps)
                widths[node.output] = added.channels
            }
            try require(steps.count <= 256, "excessive ONNX graph expansion")
        }
        let matrices = context.matrices

        // Fuse only a validated single-use sigmoid with that exact operand.
        // Keep shared sigmoid results visible to all readers.
        let definitions = Dictionary(uniqueKeysWithValues: steps.map { ($0.name, $0) })
        var aliases = [String: String]()
        for (i, step) in steps.enumerated() where step.kernel == .multiply {
            for k in 0...1 {
                let gate = step.inputs[k], x = step.inputs[1 - k]
                if let s = definitions[gate], s.kernel == .sigmoid, s.inputs == [x],
                    gate != output.name, readers[gate] == 1
                {
                    steps[i] = Step(step.name, .silu, inputs: [x])
                    aliases[gate] = step.name
                    break
                }
            }
        }
        steps.removeAll { aliases[$0.name] != nil }
        try require(steps.count <= 128, "too many lowered ONNX steps")
        let program = try TensorProgram(
            ports: ports, rows: shape.rows, batched: input.batched, channelsFirst: channelsFirst,
            outputChannelsFirst: order.channels.contains(output.name), steps: steps, weights: matrices,
            output: output.name, cachePorts: folded.caches.mapValues(\.names), recurrentPorts: recurrentPorts, image: image,
            translations: translations)
        try verifyCaches(folded.caches, program: program)
        let analysis = try program.analyze(rows: shape.rows ?? 1)
        let activationLimit = image == nil ? 64 << 20 : 512 << 20
        try require(
            analysis.peakBytes <= 64 << 20 && analysis.bytes.values.reduce(0, +) <= activationLimit,
            "ONNX activation budget exceeded")
        var declared = Set<String>()
        for info in [output] + hints {
            try require(declared.insert(info.name).inserted, "duplicate ONNX value declaration")
            if let name = folded.views[info.name], let region = folded.regions[name] {
                try region.validate(info, rows: shape.rows)
                continue
            }
            if let weight = weights[info.name] {
                try require(weight.matches(info), "ONNX initializer declaration disagrees with tensor")
                continue
            }
            let name = aliases[info.name] ?? info.name
            if views.shapes[info.name] != nil, let width = widths[name] {
                try views.validate(info, rows: shape.rows, width: width)
                continue
            }
            if let image {
                guard try info.spatialShape() == image else { throw AdaptiveError("image geometry mismatch") }
            }
            let declaredShape = try info.sequence(channelsFirst: order.channels.contains(info.name))
            try require(
                definitions[info.name] != nil && info.dtype == 1 && info.rank == input.rank
                    && (declaredShape.rows == nil || declaredShape.rows == shape.rows)
                    && widths[name] == declaredShape.width,
                "ONNX value declaration disagrees with graph")
        }
        return program
    }

    /// https://onnx.ai/onnx/operators/onnx__Attention.html
    /// Equal sequence lengths give a zero causal offset. The default scale
    /// is 1/sqrt(head width). Dataflow enforces the K and V channel counts.
    static func attentionKernel(_ attrs: [String: Attribute], channels: Int, opset: Int) throws
        -> TensorProgram.Step.Kernel
    {
        var allowed = ["q_num_heads", "kv_num_heads", "is_causal"]
        if opset >= 25 { allowed += ["left_window_size", "right_window_size"] }
        guard attrs.keys.allSatisfy(allowed.contains),
            case .integer(let heads)? = attrs["q_num_heads"],
            case .integer(let kv)? = attrs["kv_num_heads"],
            case .integer(let causal) = attrs["is_causal"] ?? .integer(0), causal == 0 || causal == 1,
            heads > 0, channels.isMultiple(of: heads)
        else { throw AdaptiveError("unsupported ONNX attention attributes or head dimensions") }
        let geometry = try Attention(heads: heads, kvHeads: kv, width: channels / heads)
        guard case .integer(let left) = attrs["left_window_size"] ?? .integer(-1),
            case .integer(let right) = attrs["right_window_size"] ?? .integer(-1),
            (-1..<Int.max).contains(left), right == -1 || right == 0,
            causal == 1 || right == 0 || left == -1
        else { throw AdaptiveError("unsupported ONNX attention window") }
        return .attention(geometry, causal: causal == 1 || right == 0, window: left == -1 ? nil : left + 1)
    }
}
