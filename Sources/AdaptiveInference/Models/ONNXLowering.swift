extension ONNX {
    /// One sequence, optionally with a fixed leading batch of one. Flatten
    /// only that batch. TensorProgram checks edge shapes, cycles and parameter
    /// dimensions before pruning unreachable values.
    static func lower(
        _ nodes: [Node], input: Port, output: Port, hints: [Port],
        weights: [String: Weight], opset: Int, budget: Int
    ) throws -> TensorProgram {
        var symbols = Set(weights.keys)
        try require(symbols.insert(input.name).inserted, "overridable ONNX initializer")
        var readers = [String: Int]()
        for node in nodes {
            try require(
                node.output != "input" && symbols.insert(node.output).inserted,
                "reserved or duplicate ONNX output")
            for name in node.inputs { readers[name, default: 0] += 1 }
        }
        try require(
            nodes.contains { $0.output == output.name } && readers.keys.allSatisfy(symbols.contains)
                && weights.keys.allSatisfy { readers[$0] != nil }, "unresolved ONNX graph or unused initializer")

        typealias Step = TensorProgram.Step
        var steps = [Step](), matrices = [String: Matrix]()
        var attention = [Node]()
        var widths = [input.name: input.width], inherits = [String: String]()
        var remaining = budget / 4
        func parameter(_ name: String, transpose: Bool = false) throws -> String {
            guard let weight = weights[name] else { throw AdaptiveError("expected constant ONNX parameter") }
            // The same initializer can feed both orientations. Charge each
            // distinct materialization exactly once, including tied weights.
            let key = (transpose ? "T/" : "W/") + name
            if matrices[key] == nil {
                let count = weight.matrix.elements.count
                try require(count <= remaining, "ONNX parameter budget exceeded")
                remaining -= count
                if transpose { matrices[key] = try weight.matrix.transpose() }
                else { matrices[key] = weight.matrix }
            }
            return key
        }

        // Generated projection names cannot collide with an original value,
        // even on a different branch or in an unordered declaration.
        var index = 0
        func temporary() -> String {
            while true {
                let name = "onnx_projection_\(index)"
                index += 1
                if symbols.insert(name).inserted { return name }
            }
        }

        // See https://onnx.ai/onnx/operators/onnx__Gemm.html and
        // https://onnx.ai/onnx/operators/onnx__Softmax.html (opset 13+).
        for node in nodes.sorted(by: { $0.output < $1.output }) {
            let args = node.inputs, result = node.output, attrs = node.attributes
            let constants = args.filter { weights[$0] != nil }
            let values = args.filter { weights[$0] == nil }
            if let source = values.first { inherits[result] = source }
            if node.op == "Attention" {
                try require(
                    (23...24).contains(opset) && input.batched && values.count == 3,
                    "ONNX Attention requires opset 23 or 24 and three [1,S,C] operands")
                attention.append(node)
                continue
            }
            try require(
                attrs.isEmpty || node.op == "Softmax" || node.op == "Gemm", "unsupported ONNX attributes")
            if !["Add", "Mul", "MatMul", "Gemm"].contains(node.op) {
                try require(args.count == 1 && constants.isEmpty, "invalid ONNX unary input")
            }
            let kernel: Step.Kernel
            switch node.op {
            case "MatMul", "Gemm":
                try require(node.op != "Gemm" || !input.batched, "ONNX Gemm requires rank two")
                guard args.count == 2 || (node.op == "Gemm" && args.count == 3),
                    values == [args[0]], let weight = weights[args[1]], !weight.vector
                else { throw AdaptiveError("expected ONNX matrix times a constant matrix") }
                try require(
                    attrs.keys.allSatisfy { ["alpha", "beta", "transA", "transB"].contains($0) }
                        && (attrs["alpha"] ?? .scalar(1)) == .scalar(1)
                        && (attrs["beta"] ?? .scalar(1)) == .scalar(1)
                        && (attrs["transA"] ?? .integer(0)) == .integer(0),
                    "unsupported ONNX Gemm scaling or left transpose")
                let transB = attrs["transB"] ?? .integer(0)
                try require(transB == .integer(0) || transB == .integer(1), "invalid ONNX transB")
                // Projection stores [output, input]. ONNX defaults to [K, N].
                let matrix = try parameter(args[1], transpose: transB == .integer(0))
                widths[result] = matrices[matrix]?.rows
                if args.count == 3 {
                    let product = temporary()
                    steps.append(Step(product, .projection(matrix), inputs: values))
                    steps.append(Step(result, .bias(try parameter(args[2])), inputs: [product]))
                    continue
                }
                kernel = .projection(matrix)
            case "Add" where constants.count == 1 && values.count == 1:
                kernel = .bias(try parameter(constants[0]))
            case "Add", "Mul":
                try require(args.count == 2 && constants.isEmpty, "expected two ONNX tensor operands")
                kernel = node.op == "Add" ? .add : .multiply
            case "Softmax":
                let axis = attrs["axis"] ?? .integer(-1)
                try require(
                    attrs.keys.allSatisfy { $0 == "axis" }
                        && (axis == .integer(-1) || axis == .integer(input.rank - 1)),
                    "ONNX Softmax requires the last axis")
                kernel = .softmax
            case "Relu": kernel = .relu
            case "Sigmoid": kernel = .sigmoid
            case "Identity": kernel = .identity
            default: throw AdaptiveError("unsupported ONNX operator \(node.op)")
            }
            steps.append(Step(result, kernel, inputs: values))
        }

        // Only projections change channels in this subset. Resolve the Q
        // width through width-preserving edges, including previous attention
        // calls. No intermediate value_info or second program is needed.
        for node in attention {
            var source = node.inputs[0]
            var visited = Set<String>()
            while widths[source] == nil {
                guard visited.insert(source).inserted, let parent = inherits[source] else {
                    throw AdaptiveError("unresolved ONNX attention width")
                }
                source = parent
            }
            guard let channels = widths[source] else { throw AdaptiveError("missing ONNX query channels") }
            for name in visited { widths[name] = channels }
            widths[node.output] = channels
            let kernel = try attentionKernel(node.attributes, channels: channels)
            steps.append(Step(node.output, kernel, inputs: node.inputs))
        }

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
            input: input.name, inputWidth: input.width, rows: input.rows, batched: input.batched, steps: steps,
            weights: matrices, output: output.name)
        let analysis = try program.analyze(rows: input.rows ?? 1)
        try require(analysis.bytes.values.reduce(0, +) <= 64 << 20, "ONNX activation budget exceeded")
        var declared = Set<String>()
        for info in [output] + hints {
            try require(declared.insert(info.name).inserted, "duplicate ONNX value declaration")
            if let weight = weights[info.name] {
                try require(
                    info.rank == (weight.vector ? 1 : 2) && info.width == weight.matrix.columns
                        && (weight.vector || info.rows == weight.matrix.rows),
                    "ONNX initializer declaration disagrees with tensor")
                continue
            }
            let name = aliases[info.name] ?? info.name
            try require(
                definitions[info.name] != nil && info.rank == input.rank
                    && (info.rows == nil || info.rows == input.rows)
                    && program.graph.shapes[name]?.dimensions.last == info.width,
                "ONNX value declaration disagrees with graph")
        }
        return program
    }

    /// https://onnx.ai/onnx/operators/onnx__Attention.html
    /// Equal sequence lengths give a zero causal offset. The default scale
    /// is 1/sqrt(head width). Dataflow enforces the K and V channel counts.
    private static func attentionKernel(_ attrs: [String: Attribute], channels: Int) throws
        -> TensorProgram.Step.Kernel
    {
        guard attrs.keys.allSatisfy({ ["q_num_heads", "kv_num_heads", "is_causal"].contains($0) }),
            case .integer(let heads)? = attrs["q_num_heads"],
            case .integer(let kv)? = attrs["kv_num_heads"],
            case .integer(let causal) = attrs["is_causal"] ?? .integer(0), causal == 0 || causal == 1,
            heads > 0, channels.isMultiple(of: heads)
        else { throw AdaptiveError("unsupported ONNX attention attributes or head dimensions") }
        let geometry = try Attention(heads: heads, kvHeads: kv, width: channels / heads)
        return .attention(geometry, causal: causal == 1)
    }
}
