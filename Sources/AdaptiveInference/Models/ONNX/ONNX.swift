import Foundation

/// Inference-only subset of https://github.com/onnx/onnx/blob/v1.20.0/onnx/onnx.proto3.
/// Only descriptive fields are skipped. No local functions, device
/// configuration, custom operators or nested graphs are accepted.
/// A byte-only decode has no authority to open model-relative files.
enum ONNX {
    static func decode(_ data: Data, budget: Int, files: ExternalData? = nil) throws -> TensorProgram {
        try require(budget >= 0 && (1...(128 << 20)).contains(data.count), "invalid ONNX size or budget")
        var model = ONNXProto(data)
        var ir = 0, opset = 0
        var graph: Data?
        while let field = try model.next(repeated: [14]) {
            switch field {
            case 1: ir = try model.integer()
            case 2, 3, 4, 6, 14: _ = try model.bytes()
            case 5: _ = try model.integer()
            case 7: graph = try model.bytes()
            case 8:
                var domain = try ONNXProto(model.bytes())
                while let key = try domain.next() {
                    switch key {
                    case 1: try checkDefaultDomain(domain.string())
                    case 2: opset = try domain.integer()
                    default: throw AdaptiveError("unsupported ONNX operator set")
                    }
                }
            default: throw AdaptiveError("unsupported ONNX model field \(field)")
            }
        }
        guard let graph, (7...13).contains(ir), (13...25).contains(opset) else {
            throw AdaptiveError("expected ONNX graph with IR 7–13 and default opset 13–25")
        }
        return try readGraph(graph, opset: opset, budget: min(budget, 64 << 20), files: files)
    }

    private static func checkDefaultDomain(_ value: String) throws {
        try require(value.isEmpty, "custom ONNX domains and overloads are unsupported")
    }

    private static func readGraph(_ data: Data, opset: Int, budget: Int, files: ExternalData?) throws -> TensorProgram {
        var graph = ONNXProto(data)
        var nodes = [Node](), weights = [String: Weight](), hints = [Port]()
        var inputs = [Port](), outputs = [Port]()
        var remaining = budget / 4
        var named = false, nodeCount = 0

        func insert(_ weight: Weight) throws {
            try require(weights.count < 256 && weights[weight.name] == nil, "invalid ONNX initializer table")
            weights[weight.name] = weight
            remaining -= weight.matrix?.elements.count ?? 0
        }
        while let field = try graph.next(repeated: [1, 5, 11, 12, 13, 16]) {
            switch field {
            case 1:
                try require(nodeCount < 128, "too many ONNX nodes")
                nodeCount += 1
                let node = try Node(graph.bytes())
                if node.op == "Constant" {
                    try insert(Weight.constant(node, limit: remaining, files: files))
                } else {
                    nodes.append(node)
                }
            case 2: named = try !graph.bytes().isEmpty
            case 5:
                try insert(Weight(graph.bytes(), limit: remaining, files: files))
            case 10, 16: _ = try graph.bytes()
            case 11, 12:
                try require(inputs.count + outputs.count < 544, "excessive ONNX port count")
                let port = try Port(graph.bytes())
                if field == 11 { inputs.append(port) } else { outputs.append(port) }
            case 13:
                try require(hints.count < 384, "too many ONNX value descriptors")
                hints.append(try Port(graph.bytes()))
            default: throw AdaptiveError("unsupported ONNX graph field \(field)")
            }
        }
        try require(named && !nodes.isEmpty, "empty ONNX graph")
        let lookup = try resolveIndices(
            nodes, inputs: inputs, outputs: outputs, hints: hints, weights: weights, opset: opset)
        let graphInputs = try sequenceInterface(
            lookup.nodes, inputs: inputs, outputs: outputs, weights: lookup.weights, hints: lookup.hints, opset: opset)
        let program = try lower(
            graphInputs.nodes, inputs: graphInputs.inputs, output: graphInputs.output, hints: lookup.hints,
            weights: lookup.weights, opset: opset, budget: budget, cachePorts: graphInputs.caches,
            recurrentPorts: graphInputs.recurrences, translations: lookup.translations)
        let managed = graphInputs.position.map { [$0] } ?? []
        try require(program.managedPositions == managed, "unowned position input")
        return program
    }

    struct Port {
        let name: String
        let dimensions: [Int?]
        let dtype: Int
        var rank: Int { dimensions.count }
        var batched: Bool { rank == 3 || rank == 4 }

        // The row IR packs one validated integer into a singleton channel.
        // Keep the original dtype for ABI construction and inspection.
        init(expandingIndex port: Port) throws {
            try require(
                (port.dtype == 6 || port.dtype == 7) && (port.rank == 1 || port.rank == 2),
                "expected [S] or [1,S] lookup indices")
            name = port.name
            dimensions = port.dimensions + [1]
            dtype = port.dtype
        }

        func sequence(channelsFirst: Bool) throws -> (rows: Int?, width: Int) {
            if rank == 4 && channelsFirst, let width = dimensions[1] {
                return (try spatialShape().pixels, width)
            }
            guard rank == 2 || rank == 3, !batched || dimensions[0] == 1, !channelsFirst || batched,
                let width = dimensions[channelsFirst ? 1 : rank - 1]
            else { throw AdaptiveError("expected a known channel count and unit batch") }
            return (dimensions[channelsFirst ? 2 : rank - 2], width)
        }

        init(_ data: Data) throws {
            var value = ONNXProto(data), name = ""
            var dims = [Int?](), dtype = 0, hasShape = false
            while let tag = try value.next(repeated: [4]) {
                switch tag {
                case 1: name = try value.string()
                case 2:
                    var type = try ONNXProto(value.bytes())
                    while let field = try type.next() {
                        if field == 6 {
                            _ = try type.bytes()
                            continue
                        }
                        try require(field == 1, "expected ONNX tensor type")
                        var tensor = try ONNXProto(type.bytes())
                        while let key = try tensor.next() {
                            switch key {
                            case 1: dtype = try tensor.integer()
                            case 2:
                                dims = try Self.shape(tensor.bytes())
                                hasShape = true
                            default: throw AdaptiveError("unsupported ONNX tensor type")
                            }
                        }
                    }
                case 3, 4: _ = try value.bytes()
                default: throw AdaptiveError("unsupported ONNX value descriptor")
                }
            }
            guard !name.isEmpty, [1, 2, 3, 6, 7, 10, 16].contains(dtype), hasShape,
                dims.allSatisfy({ (1...65536).contains($0 ?? 1) })
            else { throw AdaptiveError("invalid ONNX value shape or type") }
            self.name = name
            self.dtype = dtype
            dimensions = dims
        }

        private static func shape(_ data: Data) throws -> [Int?] {
            var shape = ONNXProto(data), dims = [Int?]()
            while let field = try shape.next(repeated: [1]) {
                try require(field == 1 && dims.count < 4, "invalid ONNX rank")
                var dim = try ONNXProto(shape.bytes())
                var fixed: Int?, symbolic = false
                while let key = try dim.next() {
                    switch key {
                    case 1: fixed = try dim.integer()
                    case 2:
                        let label = try dim.string()
                        try require(!label.isEmpty, "empty ONNX dimension variable")
                        symbolic = true
                    case 3: _ = try dim.bytes()
                    default: throw AdaptiveError("unsupported ONNX dimension")
                    }
                }
                try require(!symbolic || fixed == nil, "ambiguous ONNX dimension")
                dims.append(fixed)
            }
            return dims
        }
    }

    enum Attribute: Equatable {
        case integer(Int)
        case scalar(Float)
        case string(String)
        case tensor(Data)
        case integers([Int])
        case strings([String])

        static func read(_ data: Data) throws -> (String, Attribute) {
            var entry = ONNXProto(data), name = "", type = 0, payload: Int?
            var value: Attribute?, list = [Int](), strings = [String]()
            while let key = try entry.next(repeated: [8, 9]) {
                if [2, 3, 4, 5, 8, 9].contains(key) {
                    try require(payload == nil || payload == key, "mixed ONNX attributes")
                    payload = key
                }
                switch key {
                case 1: name = try entry.string()
                case 2: value = .scalar(try entry.scalar())
                case 3: value = .integer(try entry.integer())
                case 4: value = .string(try entry.string())
                case 5: value = .tensor(try entry.bytes())
                case 8: try entry.integers(into: &list)
                case 9:
                    try require(strings.count < 6, "excessive ONNX string list")
                    strings.append(try entry.string())
                case 13: _ = try entry.bytes()
                case 20: type = try entry.integer()
                default: throw AdaptiveError("unsupported ONNX attribute")
                }
            }
            guard !name.isEmpty, let payload, type == payload - 1 else {
                throw AdaptiveError("invalid ONNX attribute type")
            }
            if payload == 8 { return (name, .integers(list)) }
            if payload == 9 { return (name, .strings(strings)) }
            guard let value else { throw AdaptiveError("missing ONNX attribute") }
            return (name, value)
        }
    }

    struct Node {
        let op: String
        let inputs, outputs: [String]
        var output: String { outputs[0] }
        let attributes: [String: Attribute]
        let position: Port?

        init(attention: [String], output: String) {
            op = "Attention"
            inputs = attention
            outputs = [output]
            attributes = [:]
            position = nil
        }

        init(index: String, on node: Node) {
            op = node.op
            inputs = [node.inputs[0], index]
            outputs = node.outputs
            attributes = node.attributes
            position = node.position
        }

        init(managing port: Port, on node: Node) {
            op = node.op
            inputs = Array(node.inputs.prefix(3))
            outputs = node.outputs
            attributes = node.attributes
            position = port
        }

        init(removingState node: Node, keeping count: Int) {
            position = nil
            op = node.op
            inputs = Array(node.inputs.prefix(count))
            outputs = [node.output]
            attributes = node.attributes
        }

        init(_ data: Data) throws {
            var node = ONNXProto(data), op = "", outputs = [String]()
            var args = [String](), attrs = [String: Attribute]()
            while let tag = try node.next(repeated: [1, 2, 5, 9]) {
                switch tag {
                case 1:
                    try require(args.count < 32, "too many ONNX operands")
                    args.append(try node.string())
                case 2:
                    try require(outputs.count < 32, "too many ONNX results")
                    outputs.append(try node.string())
                case 3, 6, 9: _ = try node.bytes()
                case 4: op = try node.string()
                case 5:
                    let (key, value) = try Attribute.read(node.bytes())
                    try require(attrs.count < 8 && attrs[key] == nil, "duplicate or excessive ONNX attributes")
                    attrs[key] = value
                case 7, 8: try ONNX.checkDefaultDomain(node.string())
                default: throw AdaptiveError("unsupported ONNX node field \(tag)")
                }
            }
            let optionalInputs = [
                "Gemm": 3, "Attention": 7, "LayerNormalization": 3, "Split": 2, "Slice": 5, "Conv": 3,
                "RNN": 6, "GRU": 6, "LSTM": 8, "Clip": 3, "RotaryEmbedding": 4, "DequantizeLinear": 3,
            ]
            if let count = optionalInputs[op], args.count <= count {
                while args.last == "" { args.removeLast() }
            }
            let optionalOutputs = ["BatchNormalization": 3, "Attention": 4, "LayerNormalization": 3, "MaxPool": 2, "RNN": 2, "GRU": 2, "LSTM": 3]
            if let count = optionalOutputs[op], outputs.count <= count {
                while outputs.last == "" { outputs.removeLast() }
            }
            let cached = op == "Attention" && args.count == 6 && args[3].isEmpty && outputs.count == 3
                && args.enumerated().allSatisfy { $0.offset == 3 || !$0.element.isEmpty }
            let carry = (op == "LSTM" || op == "GRU" || op == "RNN")
                && args.count == (op == "LSTM" ? 7 : 6) && outputs.count == (op == "LSTM" ? 3 : 2)
                && args[4].isEmpty && args.prefix(3).allSatisfy { !$0.isEmpty }
                && args.dropFirst(5).allSatisfy { !$0.isEmpty }
            let upperOnly = op == "Clip" && args.count == 3 && !args[0].isEmpty && args[1].isEmpty && !args[2].isEmpty
            try require(
                !op.isEmpty && !outputs.isEmpty && !outputs.contains("")
                    && (op == "Split" || outputs.count == 1 || cached || carry)
                    && (args.isEmpty == (op == "Constant")) && (!args.contains("") || cached || upperOnly || carry),
                "missing ONNX operand or unsupported output list")
            self.op = op
            position = nil
            self.outputs = outputs
            inputs = args
            attributes = attrs
        }
    }
}
