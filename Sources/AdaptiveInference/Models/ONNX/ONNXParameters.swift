extension ONNX {
    /// Only fold operations whose operands are all immutable initializers.
    /// The original typed values remain visible to value_info validation,
    /// but no compact operand may reach the Float32 interpreter directly.
    static func foldParameters(
        _ nodes: [Node], weights: [String: Weight], output: String, opset: Int, budget: Int
    ) throws -> (graph: [Node], parameters: [String: Weight]) {
        var parameters = weights, graph = [Node]()
        var remaining = budget / MemoryLayout<Float>.stride
        for node in nodes {
            let isCast = node.op == "Cast"
            let dequantize = node.op == "DequantizeLinear"
            if !dequantize && !isCast {
                for name in node.inputs {
                    if let operand = weights[name] {
                        try require([1, 6, 7].contains(operand.dtype), "missing explicit weight conversion")
                    }
                }
                graph.append(node)
                continue
            }
            guard let name = node.inputs.first, let parameter = weights[name], let matrix = parameter.matrix,
                matrix.elements.count <= remaining, node.output != output
            else { throw AdaptiveError("expected an immutable, bounded ONNX weight conversion") }
            remaining -= matrix.elements.count
            let value: Matrix
            if isCast {
                let attrs = node.attributes
                try require(
                    [1, 10, 16].contains(parameter.dtype) && node.inputs.count == 1
                        && attrs["to"] == .integer(1)
                        && attrs.keys.allSatisfy { $0 == "to" || (opset >= 19 && $0 == "saturate") }
                        && (attrs["saturate"] ?? .integer(1)) == .integer(1),
                    "unsupported ONNX parameter cast")
                // Float16 and BFloat16 are exactly representable in Float32.
                value = matrix
            } else {
                value = try dequantized(node, parameter, matrix, weights: weights, opset: opset)
            }
            parameters[node.output] = Weight(converted: node.output, from: parameter, matrix: value)
        }
        let readers = Set(graph.flatMap(\.inputs))
        for node in nodes where node.op == "Cast" || node.op == "DequantizeLinear" {
            try require(readers.contains(node.output), "unused ONNX weight conversion")
        }
        return (graph, parameters)
    }

    /// Convert in the source tensor's axis order, before a MatMul transpose
    /// or a Conv filter flatten. Scales cannot be inferred from weight shape.
    private static func dequantized(
        _ node: Node, _ x: Weight, _ values: Matrix, weights: [String: Weight], opset: Int
    ) throws -> Matrix {
        let args = node.inputs, attrs = node.attributes
        guard x.dtype == 2 || x.dtype == 3, (2...3).contains(args.count),
            let scales = weights[args[1]], scales.dtype == 1, scales.rank <= 1, let scale = scales.matrix,
            scale.elements.allSatisfy({ $0 > 0 }),
            attrs.keys.allSatisfy({
                $0 == "axis" || (opset >= 21 && $0 == "block_size") || (opset >= 23 && $0 == "output_dtype")
            }),
            (attrs["block_size"] ?? .integer(0)) == .integer(0),
            [Attribute.integer(0), .integer(1)].contains(attrs["output_dtype"] ?? .integer(0)),
            case .integer(let axis) = attrs["axis"] ?? .integer(1)
        else { throw AdaptiveError("expected scalar or per-axis Int8/UInt8 dequantization to Float32") }

        let zero: [Float]?
        if args.count == 3 {
            guard let z = weights[args[2]], z.dtype == x.dtype, z.dimensions == scales.dimensions,
                let elements = z.matrix?.elements
            else { throw AdaptiveError("inconsistent weight zero point") }
            zero = elements
        } else {
            zero = nil
        }
        let stride: Int
        if scales.rank == 0 {
            stride = 1
        } else {
            let a = axis < 0 ? x.rank + axis : axis
            guard x.dimensions.indices.contains(a), x.dimensions[a] == scale.elements.count else {
                throw AdaptiveError("invalid weight scale axis")
            }
            stride = try product(Array(x.dimensions.dropFirst(a + 1)))
        }
        let result = values.elements.enumerated().map { i, sample -> Float in
            let j = (i / stride) % scale.elements.count
            return (sample - (zero?[j] ?? 0)) * scale.elements[j]
        }
        return try Matrix(rows: values.rows, columns: values.columns, result)
    }
}
