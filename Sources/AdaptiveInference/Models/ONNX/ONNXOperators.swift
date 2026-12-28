extension ONNX {
    /// Lower values in topological order. Constants never become graph inputs.
    /// Structural constants (for example CumSum's axis) are consumed here.
    struct Lowering {
        typealias Step = TensorProgram.Step

        let weights: [String: Weight]
        var symbols: Set<String>
        let rank, opset: Int
        let channelsFirst: Set<String>
        let sequenceRows: Int?
        let image: ImageShape?
        var remaining: Int
        var matrices = [String: Matrix]()
        var index = 0

        mutating func parameter(_ name: String, transpose: Bool = false, gates: Bool = false) throws -> String {
            guard weights[name]?.dtype == 1, let m = weights[name]?.matrix else {
                throw AdaptiveError("expected Float32 ONNX parameter")
            }
            let key = (gates ? "R/" : (transpose ? "T/" : "W/")) + name
            if matrices[key] == nil {
                try require(m.elements.count <= remaining, "ONNX parameter budget exceeded")
                remaining -= m.elements.count
                matrices[key] = try transpose ? m.transpose() : m
            }
            return key
        }

        mutating func temporary() -> String {
            while true {
                let name = "onnx_projection_\(index)"
                index += 1
                if symbols.insert(name).inserted { return name }
            }
        }

        mutating func lower(_ node: Node, widths: [String: Int]) throws -> (steps: [Step], channels: Int) {
            let args = node.inputs, result = node.output, attrs = node.attributes
            let values = args.filter { !$0.isEmpty && weights[$0] == nil }
            let constants = args.filter { weights[$0] != nil }
            guard let source = values.first, let width = widths[source] else {
                throw AdaptiveError("expected a runtime ONNX operand")
            }
            let kernel: Step.Kernel
            var channels = width
            let ca = channelAxis(source), time = channelsFirst.contains(source) ? 2 : rank - 2
            let last = [Attribute.integer(ca - rank), .integer(ca)]
            switch node.op {
            case "Transpose":
                // Checked in layout(). Internally every value is already SC.
                kernel = .identity
            case "RNN", "GRU", "LSTM":
                return try recurrent(node, channels: width)
            case "AveragePool", "MaxPool":
                return try spatial(node, source: source, channels: width)
            case "Conv":
                if image != nil { return try spatial(node, source: source, channels: width) }
                return try convolution(node, channels: width)
            case "Gather":
                // Only an immutable row table indexed by a public integer
                // input. TensorProgram verifies the source's type and readers.
                guard args.count == 2, values == [args[1]], width == 1,
                    let table = weights[args[0]], table.rank == 2, let matrix = table.matrix,
                    attrs.keys.allSatisfy({ $0 == "axis" }),
                    case .integer(let axis) = attrs["axis"] ?? .integer(0), axis == 0 || axis == -2
                else { throw AdaptiveError("expected row lookup in a fixed rank-two table") }
                kernel = .gather(try parameter(args[0]))
                channels = matrix.columns
            case "Einsum":
                let key = try einsum(node, source: source)
                guard let matrix = matrices[key] else { throw AdaptiveError("missing contraction weights") }
                kernel = .projection(key)
                channels = matrix.rows
            case "MatMul", "Gemm":
                let gemm = node.op == "Gemm"
                guard (gemm ? rank == 2 : attrs.isEmpty),
                    args.count == 2 || (gemm && args.count == 3), values == [args[0]],
                    let w = weights[args[1]], w.rank == 2, let matrix = w.matrix,
                    args.count == 2 || (weights[args[2]]?.rank ?? 3) <= 2
                else { throw AdaptiveError("expected ONNX matrix times a constant matrix") }
                try require(
                    attrs.keys.allSatisfy { ["alpha", "beta", "transA", "transB"].contains($0) }
                        && (attrs["transA"] ?? .integer(0)) == .integer(0),
                    "unsupported ONNX Gemm attributes or left transpose")
                let transB = attrs["transB"] ?? .integer(0)
                try require(transB == .integer(0) || transB == .integer(1), "invalid ONNX transB")
                let key = try parameter(args[1], transpose: transB == .integer(0))
                channels = transB == .integer(0) ? matrix.columns : matrix.rows
                kernel = .projection(key)
                if gemm { return (try affine(node, source: source, product: kernel, width: channels), channels) }
            case "RotaryEmbedding":
                kernel = try rotary(node, source: source, width: width)
            case "Attention":
                try require(
                    opset >= 23 && rank == 3 && args.count == 3 && values.count == 3,
                    "ONNX Attention requires opset 23–25 and three [1,S,C] operands")
                kernel = try ONNX.attentionKernel(attrs, channels: width, opset: opset)
            case "BatchNormalization":
                return (try batchNorm(node, source: source, width: width), width)
            case "Clip", "HardSigmoid", "HardSwish":
                return (try boundedActivation(node, source: source), width)
            case "PRelu":
                return (try prelu(node, source: source, width: width), width)
            case "Sum", "Mean":
                return try aggregate(node, values: values, widths: widths)
            case "Add", "Sub", "Mul", "Div", "Pow", "Min", "Max":
                try require(args.count == 2 && attrs.isEmpty, "invalid ONNX binary operation")
                let op: TensorProgram.Binary
                switch node.op {
                case "Add": op = .add
                case "Sub": op = .subtract
                case "Mul": op = .multiply
                case "Div": op = .divide
                case "Min": op = .minimum
                case "Max": op = .maximum
                default: op = .power
                }
                if let name = constants.first {
                    kernel = try channel(
                        op, name, width: width, left: args[0] == name, axis: ca)
                } else {
                    let other = widths[args[1]]!
                    channels = max(width, other)
                    if width == other && op == .multiply { kernel = .multiply }
                    else if width == other && op == .add { kernel = .add }
                    else { kernel = .binary(op) }
                }
            case "Slice":
                let range = try channelSlice(node, source: source, width: width)
                kernel = .slice(start: range.lowerBound, count: range.count)
                channels = range.count
            case "Concat":
                guard constants.isEmpty, let axis = attrs["axis"], attrs.count == 1, last.contains(axis) else {
                    throw AdaptiveError("expected ONNX Concat over the final dimension")
                }
                channels = values.reduce(0) { $0 + widths[$1]! }
                try require(channels <= 65536, "ONNX concatenation too wide")
                kernel = values.count == 1 ? .identity : .concatenate
            case "LayerNormalization", "RMSNormalization":
                let layer = node.op == "LayerNormalization"
                guard opset >= (layer ? 17 : 23), args.count == 2 || (layer && args.count == 3),
                    values == [args[0]], constants.allSatisfy({ weights[$0]?.rank == 1 }),
                    attrs.keys.allSatisfy({ ["axis", "epsilon", "stash_type"].contains($0) }),
                    last.contains(attrs["axis"] ?? .integer(-1)),
                    (attrs["stash_type"] ?? .integer(1)) == .integer(1),
                    case .scalar(let eps) = attrs["epsilon"] ?? .scalar(1e-5)
                else { throw AdaptiveError("expected last-axis ONNX normalization with constant scale") }
                let gain = try parameter(args[1])
                let bias = try args.count == 3 ? parameter(args[2]) : nil
                kernel = .normalize(layer ? .layerNorm : .rmsNorm, gain: gain, bias: bias, epsilon: eps)
            case "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceSumSquare",
                 "ReduceL1", "ReduceL2", "ReduceLogSumExp":
                let axes: [Int]?
                if node.op == "ReduceSum" || opset >= 18 {
                    guard args.count == 2, let axis = weights[args[1]], axis.rank == 1, axis.dtype == 7,
                        attrs.keys.allSatisfy({ ["keepdims", "noop_with_empty_axes"].contains($0) }),
                        [Attribute.integer(0), .integer(1)].contains(attrs["noop_with_empty_axes"] ?? .integer(0))
                    else { throw AdaptiveError("expected constant ONNX reduction axes") }
                    axes = axis.indices
                } else {
                    guard args.count == 1, attrs.keys.allSatisfy({ ["keepdims", "axes"].contains($0) }),
                        case .integers(let list)? = attrs["axes"]
                    else { throw AdaptiveError("expected ONNX reduction axes") }
                    axes = list
                }
                try require(
                    args[0] == source && (axes == [ca - rank] || axes == [ca])
                        && (attrs["keepdims"] ?? .integer(1)) == .integer(1),
                    "expected ONNX channel reduction retaining the channel axis")
                channels = 1
                if node.op == "ReduceMean" { kernel = .mean }
                else {
                    let name = "reduce" + String(node.op.dropFirst(6))
                    guard let op = TensorProgram.Reduction(rawValue: name) else {
                        throw AdaptiveError("unrecognized channel reduction")
                    }
                    kernel = .reduce(op)
                }
            case "CumSum":
                guard args.count == 2, args[0] == source, let axis = weights[args[1]]?.indices,
                    axis == [time - rank] || axis == [time],
                    attrs.keys.allSatisfy({ ["exclusive", "reverse"].contains($0) }),
                    (attrs["reverse"] ?? .integer(0)) == .integer(0),
                    case .integer(let flag) = attrs["exclusive"] ?? .integer(0), flag == 0 || flag == 1
                else { throw AdaptiveError("expected a forward ONNX sequence CumSum") }
                kernel = .cumulativeSum(exclusive: flag == 1)
            default:
                try require(args.count == 1 && constants.isEmpty, "invalid ONNX unary input")
                kernel = try unary(node)
            }
            return ([Step(result, kernel, inputs: values)], channels)
        }

        mutating func channel(
            _ op: TensorProgram.Binary, _ id: String, width: Int, left: Bool, axis: Int? = nil
        ) throws -> Step.Kernel {
            // Validate the original dimensions before flattening. [C,1]
            // broadcasts on channels for NCS, but on time for NSC.
            guard let tensor = weights[id], let m = tensor.matrix, tensor.rank <= rank else {
                throw AdaptiveError("expected a floating point ONNX constant")
            }
            let ca = axis ?? (rank - 1)
            for (i, extent) in tensor.dimensions.enumerated() where extent != 1 {
                try require(i + rank - tensor.rank == ca && extent == width, "unsupported constant broadcast order")
            }
            let key = try parameter(id, transpose: m.rows != 1)
            if op == .add && m.elements.count == width { return .bias(key) }
            return .channel(op, weight: key, left: left)
        }

        func unary(_ node: Node) throws -> Step.Kernel {
            let attrs = node.attributes
            switch node.op {
            case "Softmax", "LogSoftmax":
                let axis = attrs["axis"] ?? .integer(-1)
                let ca = channelAxis(node.inputs[0])
                try require(
                    attrs.keys.allSatisfy { $0 == "axis" }
                        && (axis == .integer(ca - rank) || axis == .integer(ca)),
                    "ONNX Softmax requires the channel axis")
                return node.op == "Softmax" ? .softmax : .unary(.logSoftmax)
            case "Gelu":
                let mode = attrs["approximate"] ?? .string("none")
                try require(
                    opset >= 20 && attrs.keys.allSatisfy { $0 == "approximate" }
                        && (mode == .string("none") || mode == .string("tanh")), "unsupported ONNX Gelu")
                return .unary(mode == .string("tanh") ? .geluTanh : .gelu)
            case "LeakyRelu":
                guard attrs.keys.allSatisfy({ $0 == "alpha" }),
                    case .scalar(let alpha) = attrs["alpha"] ?? .scalar(0.01)
                else { throw AdaptiveError("invalid ONNX LeakyRelu") }
                return .leakyRelu(alpha: alpha)
            case "Swish":
                try require(
                    opset >= 24 && attrs.keys.allSatisfy { $0 == "alpha" }
                        && (attrs["alpha"] ?? .scalar(1)) == .scalar(1), "unsupported ONNX Swish scale")
                return .silu
            default: try require(attrs.isEmpty, "unexpected ONNX attributes")
            }
            switch node.op {
            case "Relu": return .relu
            case "Sigmoid": return .sigmoid
            case "Identity": return .identity
            case "Tanh": return .unary(.tanh)
            case "Neg": return .unary(.negate)
            case "Abs": return .unary(.absolute)
            case "Exp": return .unary(.exp)
            case "Log": return .unary(.log)
            case "Sqrt": return .unary(.sqrt)
            case "Reciprocal": return .unary(.reciprocal)
            case "Erf": return .unary(.erf)
            case "Mish" where opset >= 18: return .function(.mish)
            case "Softplus", "Softsign", "Sin", "Cos", "Floor", "Ceil", "Round", "Sign":
                guard let fn = TensorProgram.Function(rawValue: node.op.lowercased()) else {
                    throw AdaptiveError("unrecognized ONNX activation")
                }
                return .function(fn)
            default: throw AdaptiveError("unsupported ONNX operator \(node.op)")
            }
        }
    }
}
