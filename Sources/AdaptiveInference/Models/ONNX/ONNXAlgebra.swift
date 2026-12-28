extension ONNX.Lowering {
    /// Recognize a contraction of the last data channel against a constant
    /// matrix. Preserve every leading axis in its original order.
    mutating func einsum(_ node: ONNX.Node, source: String) throws -> String {
        let args = node.inputs
        guard args.count == 2, args[0] == source, weights[args[1]]?.rank == 2,
            node.attributes.count == 1, case .string(let raw)? = node.attributes["equation"]
        else { throw AdaptiveError("expected an explicit ONNX channel contraction") }
        let text = raw.filter { $0 != " " }
        let sides = text.split(separator: "->", omittingEmptySubsequences: false)
        guard sides.count == 2 else { throw AdaptiveError("expected explicit Einsum output") }
        let operands = sides[0].split(separator: ",", omittingEmptySubsequences: false)
        guard operands.count == 2, operands[1].count == 2 else { throw AdaptiveError("invalid Einsum operands") }
        let input = operands[0], matrix = operands[1], output = sides[1]
        let prefix = input.dropLast()
        guard let x = input.last, let y = output.last, x != y, output.dropLast() == prefix,
            prefix == "..." || (input.count == rank && Set(prefix).count == prefix.count
                && prefix.allSatisfy({ $0.isASCII && $0.isLowercase })),
            x.isASCII, y.isASCII, x.isLowercase, y.isLowercase,
            !prefix.contains(x), !prefix.contains(y), Set(matrix) == Set([x, y])
        else { throw AdaptiveError("Einsum must preserve leading dimensions and contract one channel") }
        return try parameter(args[1], transpose: matrix.first == x)
    }

    mutating func affine(
        _ node: ONNX.Node, source: String, product: Step.Kernel, width: Int
    ) throws -> [Step] {
        guard case .scalar(let alpha) = node.attributes["alpha"] ?? .scalar(1),
            case .scalar(let beta) = node.attributes["beta"] ?? .scalar(1), alpha.isFinite, beta.isFinite
        else { throw AdaptiveError("invalid Gemm alpha or beta") }
        let bias = node.inputs.count == 3
        var name = alpha == 1 && !bias ? node.output : temporary()
        var steps = [Step(name, product, inputs: [source])]
        if alpha != 1 {
            let scaled = bias ? temporary() : node.output
            steps.append(Step(scaled, .channel(.multiply, weight: try literal(alpha), left: false), inputs: [name]))
            name = scaled
        }
        if bias {
            let id = node.inputs[2]
            var kernel = try channel(.add, id, width: width, left: false)
            if beta != 1 {
                guard let m = weights[id]?.matrix else { throw AdaptiveError("invalid Gemm bias") }
                let key = try derived("B/\(beta.bitPattern)/" + id, m.elements.map { $0 * beta })
                kernel = m.elements.count == width ? .bias(key) : .channel(.add, weight: key, left: false)
            }
            steps.append(Step(node.output, kernel, inputs: [name]))
        }
        return steps
    }

    mutating func prelu(_ node: ONNX.Node, source: String, width: Int) throws -> [Step] {
        guard node.attributes.isEmpty, node.inputs.count == 2, node.inputs[0] == source else {
            throw AdaptiveError("expected PRelu with a constant slope")
        }
        let op = try channel(.multiply, node.inputs[1], width: width, left: false, axis: channelAxis(source))
        let zero = try literal(0)
        let positive = temporary(), negative = temporary(), scaled = temporary()
        return [
            Step(positive, .relu, inputs: [source]),
            Step(negative, .channel(.minimum, weight: zero, left: false), inputs: [source]),
            Step(scaled, op, inputs: [negative]),
            Step(node.output, .add, inputs: [positive, scaled]),
        ]
    }

    mutating func aggregate(
        _ node: ONNX.Node, values: [String], widths: [String: Int]
    ) throws -> (steps: [Step], channels: Int) {
        guard values == node.inputs, let first = values.first, var width = widths[first], node.attributes.isEmpty
        else { throw AdaptiveError("expected synchronized ONNX summands") }
        if values.count == 1 { return ([Step(node.output, .identity, inputs: values)], width) }
        let mean = node.op == "Mean"
        var result = [Step](), last = first
        for i in 1..<values.count {
            guard let next = widths[values[i]], width == next || width == 1 || next == 1 else {
                throw AdaptiveError("incompatible ONNX summands")
            }
            let name = !mean && i == values.count - 1 ? node.output : temporary()
            let add: Step.Kernel = width == next ? .add : .binary(.add)
            result.append(Step(name, add, inputs: [last, values[i]]))
            width = max(width, next)
            last = name
        }
        if mean {
            let scale = try literal(Float(values.count))
            result.append(Step(node.output, .channel(.divide, weight: scale, left: false), inputs: [last]))
        }
        return (result, width)
    }
}
