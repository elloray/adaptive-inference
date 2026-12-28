extension ONNX.Port {
    func spatialShape() throws -> ImageShape {
        guard rank == 4, dtype == 1, dimensions[0] == 1, dimensions[1] != nil,
            let h = dimensions[2], let w = dimensions[3]
        else { throw AdaptiveError("expected static Float32 [1,C,H,W]") }
        return try ImageShape(height: h, width: w)
    }
}

extension ONNX {
    /// Rank four is also used for attention state. Never treat a state port
    /// as an image on the basis of its rank alone.
    static func imageInterface(
        _ nodes: [Node], inputs: [Port], outputs: [Port]
    ) throws -> SequenceInterface {
        guard let first = inputs.first, inputs.count <= 32, outputs.count == 1 else {
            throw AdaptiveError("expected image inputs and one image output")
        }
        let shape = try first.spatialShape()
        for port in inputs + outputs {
            guard try port.spatialShape() == shape else { throw AdaptiveError("inconsistent image geometry") }
        }
        let operations: Set<String> = [
            "Conv", "AveragePool", "MaxPool", "BatchNormalization", "Clip", "HardSigmoid", "HardSwish",
            "Add", "Sub", "Mul", "Div", "Pow", "Min", "Max", "PRelu", "Slice", "Concat", "Split",
            "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL1", "ReduceL2",
            "ReduceSumSquare", "ReduceLogSumExp", "Softmax", "LogSoftmax", "Identity", "Relu", "Tanh",
            "LeakyRelu", "Sigmoid", "Swish", "Gelu", "Exp", "Log", "Sqrt", "Reciprocal", "Neg", "Abs",
            "Erf", "Cast", "DequantizeLinear", "Softplus", "Softsign", "Mish", "Sin", "Cos", "Floor",
            "Ceil", "Round", "Sign", "Sum", "Mean",
        ]
        try require(nodes.allSatisfy { operations.contains($0.op) }, "unsupported spatial graph operator")
        return SequenceInterface(
            nodes: nodes, inputs: inputs, output: outputs[0], position: nil, caches: [:], recurrences: [:])
    }
}

extension ONNX.Lowering {
    /// Pooling and convolution share the same origin convention. Reject
    /// downsampling, cropping, and any visible index output.
    mutating func spatial(
        _ node: ONNX.Node, source: String, channels: Int
    ) throws -> (steps: [Step], channels: Int) {
        let args = node.inputs, attrs = node.attributes
        let isConv = node.op == "Conv", average = node.op == "AveragePool"
        guard let image, rank == 4, args.first == source, channelsFirst.contains(source),
            (isConv ? (2...3).contains(args.count) : args.count == 1),
            (attrs["strides"] ?? .integers([1, 1])) == .integers([1, 1]),
            case .integers(let rates) = attrs["dilations"] ?? .integers([1, 1]), rates.count == 2,
            rates.allSatisfy({ (1...256).contains($0) }),
            case .string(let padding) = attrs["auto_pad"] ?? .string("NOTSET")
        else { throw AdaptiveError("expected a unit-stride spatial operation") }

        var valid: Set<String> = ["kernel_shape", "strides", "pads", "auto_pad", "dilations"]
        if isConv { valid.insert("group") }
        else {
            valid.insert("ceil_mode")
            valid.insert(average ? "count_include_pad" : "storage_order")
            try require(
                (attrs["ceil_mode"] ?? .integer(0)) == .integer(0)
                    && (attrs["storage_order"] ?? .integer(0)) == .integer(0)
                    && (!average || opset >= 19 || attrs["dilations"] == nil),
                "unsupported pooling options")
        }
        try require(Set(attrs.keys).isSubset(of: valid), "unknown spatial attribute")
        let kernel: [Int]
        var filter: ONNX.Weight?
        if isConv {
            guard let w = weights[args[1]], w.rank == 4, w.dtype == 1 else {
                throw AdaptiveError("expected a constant OIHW filter")
            }
            filter = w
            kernel = Array(w.dimensions.suffix(2))
            try require((attrs["kernel_shape"] ?? .integers(kernel)) == .integers(kernel), "wrong filter size")
        } else {
            guard case .integers(let sizes)? = attrs["kernel_shape"] else {
                throw AdaptiveError("missing pooling size")
            }
            kernel = sizes
        }
        try require(kernel.count == 2 && kernel.allSatisfy({ (1...256).contains($0) }), "invalid window")
        let extent = (0..<2).map { (kernel[$0] - 1) * rates[$0] }
        let origin: [Int]
        switch padding {
        case "NOTSET":
            guard case .integers(let pads) = attrs["pads"] ?? .integers([0, 0, 0, 0]), pads.count == 4,
                (0..<2).allSatisfy({ (0...extent[$0]).contains(pads[$0]) && pads[$0 + 2] == extent[$0] - pads[$0] })
            else { throw AdaptiveError("window must preserve height and width") }
            origin = Array(pads.prefix(2))
        case "SAME_UPPER", "SAME_LOWER":
            try require(attrs["pads"] == nil, "ambiguous spatial padding")
            origin = extent.map { padding == "SAME_LOWER" ? ($0 + 1) / 2 : $0 / 2 }
        case "VALID" where extent == [0, 0] && attrs["pads"] == nil: origin = [0, 0]
        default: throw AdaptiveError("unsupported spatial padding")
        }
        func window(_ operation: SpatialWindow.Operation) throws -> SpatialWindow {
            try SpatialWindow(
                operation, image: image, kernel: kernel, dilation: rates,
                paddingTop: origin[0], paddingLeft: origin[1])
        }
        guard let filter else {
            guard case .integer(let include) = attrs["count_include_pad"] ?? .integer(0),
                include == 0 || include == 1
            else { throw AdaptiveError("invalid count_include_pad") }
            let op = try window(average ? .average(includePadding: include == 1) : .maximum)
            return ([Step(node.output, .spatial(op), inputs: [source])], channels)
        }
        let outputs = filter.dimensions[0]
        guard case .integer(let groups) = attrs["group"] ?? .integer(1), groups > 0,
            channels.isMultiple(of: groups), outputs.isMultiple(of: groups),
            filter.dimensions[1] == channels / groups
        else { throw AdaptiveError("invalid convolution groups") }
        let name = args.count == 3 ? temporary() : node.output
        let key = try parameter(args[1])
        var steps = [Step]()
        if groups == 1 {
            var input = source
            if kernel != [1, 1] {
                input = temporary()
                let patches = try window(.patches)
                _ = try patches.channels(for: channels)
                steps.append(Step(input, .spatial(patches), inputs: [source]))
            }
            steps.append(Step(name, .projection(key), inputs: [input]))
        } else {
            let grouped = try window(.grouped(filter: key, groups: groups, outputs: outputs))
            steps.append(Step(name, .spatial(grouped), inputs: [source]))
        }
        if args.count == 3 {
            try require(weights[args[2]]?.dimensions == [outputs], "invalid image convolution bias")
            steps.append(Step(node.output, .bias(try parameter(args[2])), inputs: [name]))
        }
        return (steps, outputs)
    }
}
