extension ONNX.Lowering {
    /// A packed QKV projection is just an ordinary matrix multiplication
    /// followed by channel slices. Preserve unequal Q and KV widths.
    func split(_ node: ONNX.Node, widths: [String: Int]) throws -> [(Step, Int)] {
        let args = node.inputs, attrs = node.attributes, count = node.outputs.count
        guard (1...2).contains(args.count), let width = widths[args[0]],
            attrs.keys.allSatisfy({ $0 == "axis" || (opset >= 18 && $0 == "num_outputs") }),
            let axis = attrs["axis"],
            axis == .integer(channelAxis(args[0]) - rank) || axis == .integer(channelAxis(args[0]))
        else { throw AdaptiveError("expected ONNX Split along the channel axis") }
        let sizes: [Int]
        if args.count == 2 {
            guard attrs["num_outputs"] == nil, let spec = weights[args[1]],
                spec.dtype == 7, spec.rank == 1, let list = spec.indices, list.count == count
            else { throw AdaptiveError("invalid ONNX Split lengths") }
            sizes = list
        } else {
            if opset >= 18 {
                try require(attrs["num_outputs"] == .integer(count), "missing or inconsistent ONNX num_outputs")
            } else {
                try require(width.isMultiple(of: count), "uneven ONNX Split requires explicit lengths")
            }
            let size = (width - 1) / count + 1
            sizes = [Int](repeating: size, count: count - 1) + [width - size * (count - 1)]
        }
        var result = [(Step, Int)](), start = 0
        for (name, n) in zip(node.outputs, sizes) {
            try require(n > 0 && n <= width - start, "invalid ONNX split interval")
            result.append((Step(name, .slice(start: start, count: n), inputs: [args[0]]), n))
            start += n
        }
        try require(start == width, "ONNX split does not cover all channels")
        return result
    }

    func channelSlice(_ node: ONNX.Node, source: String, width: Int) throws -> Range<Int> {
        let args = node.inputs
        guard (4...5).contains(args.count), args[0] == source, node.attributes.isEmpty,
            let type = weights[args[1]]?.dtype, type == 6 || type == 7
        else { throw AdaptiveError("expected constant ONNX slice bounds") }
        let params = try args.dropFirst().map { id -> Int in
            guard let m = weights[id], m.dtype == type, m.rank == 1, let values = m.indices,
                values.count == 1
            else { throw AdaptiveError("expected one ONNX slice axis") }
            return values[0]
        }
        let ca = channelAxis(source)
        try require(
            (params[2] == ca - rank || params[2] == ca) && (params.count == 3 || params[3] == 1),
            "expected contiguous ONNX channel slice")
        func clamp(_ value: Int) -> Int { value < 0 ? max(0, width + value) : min(width, value) }
        let start = clamp(params[0]), end = clamp(params[1])
        try require(end > start, "empty ONNX channel slice")
        return start..<end
    }
}
