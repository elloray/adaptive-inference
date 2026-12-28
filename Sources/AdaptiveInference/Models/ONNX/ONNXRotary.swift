extension ONNX.Lowering {
    /// Rank-three RotaryEmbedding with shared, immutable sine/cosine tables.
    /// The public stream supplies dense rows in chronological order. Accept
    /// only a position port exclusively owned by these rotary operators.
    mutating func rotary(_ node: ONNX.Node, source: String, width: Int) throws -> Step.Kernel {
        let args = node.inputs, attrs = node.attributes
        guard opset >= 23, rank == 3, args.count == 3, args[0] == source,
            let cos = weights[args[1]], let sin = weights[args[2]], cos.dimensions == sin.dimensions,
            attrs.keys.allSatisfy({ ["num_heads", "rotary_embedding_dim", "interleaved"].contains($0) }),
            case .integer(let heads)? = attrs["num_heads"], heads > 0, width.isMultiple(of: heads),
            case .integer(let dimension) = attrs["rotary_embedding_dim"] ?? .integer(0),
            case .integer(let style) = attrs["interleaved"] ?? .integer(0), style == 0 || style == 1
        else { throw AdaptiveError("unsupported ONNX RotaryEmbedding") }
        let head = width / heads, n = dimension == 0 ? head : dimension
        let cosine, sine: String
        if let port = node.position {
            try require(
                port.dimensions[1] == sequenceRows && cos.rank == 2 && cos.dimensions[1] == n / 2,
                "position_ids or rotary cache shape mismatch")
            cosine = try parameter(args[1])
            sine = try parameter(args[2])
        } else {
            guard let rows = sequenceRows, cos.dimensions == [1, rows, n / 2] else {
                throw AdaptiveError("constant rank-three rotary tables require fixed sequence length")
            }
            cosine = try rotaryParameter(cos, rows: rows)
            sine = try rotaryParameter(sin, rows: rows)
        }
        let spec = try RotaryTable(
            headWidth: head, rotatedWidth: n, cosine: cosine, sine: sine,
            interleaved: style == 1, positionInput: node.position?.name)
        return .rotaryTable(spec)
    }

    private mutating func rotaryParameter(_ tensor: ONNX.Weight, rows: Int) throws -> String {
        guard let matrix = tensor.matrix else { throw AdaptiveError("expected Float32 rotary constants") }
        let key = "P/" + tensor.name
        if matrices[key] == nil {
            try require(matrix.elements.count <= remaining, "ONNX parameter budget exceeded")
            remaining -= matrix.elements.count
            matrices[key] = try Matrix(rows: rows, columns: tensor.dimensions[2], matrix.elements)
        }
        return key
    }
}
