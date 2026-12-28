import Foundation

/// Inference-only subset of https://github.com/onnx/onnx/blob/v1.19.1/onnx/onnx.proto3.
/// Only descriptive fields are skipped. No local functions, external files,
/// device configuration, custom operators or nested graphs are accepted.
enum ONNX {
    static func decode(_ data: Data, budget: Int) throws -> TensorProgram {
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
        guard let graph, (7...12).contains(ir), (13...24).contains(opset) else {
            throw AdaptiveError("expected ONNX graph with IR 7–12 and default opset 13–24")
        }
        return try readGraph(graph, opset: opset, budget: min(budget, 64 << 20))
    }

    private static func checkDefaultDomain(_ value: String) throws {
        try require(value.isEmpty, "custom ONNX domains and overloads are unsupported")
    }

    private static func readGraph(_ data: Data, opset: Int, budget: Int) throws -> TensorProgram {
        var graph = ONNXProto(data)
        var nodes = [Node](), weights = [String: Weight](), hints = [Port]()
        var input: Port?, output: Port?
        var remaining = budget / 4
        var named = false
        while let field = try graph.next(repeated: [1, 5, 13, 16]) {
            switch field {
            case 1:
                try require(nodes.count < 128, "too many ONNX nodes")
                nodes.append(try Node(graph.bytes()))
            case 2: named = try !graph.bytes().isEmpty
            case 5:
                try require(weights.count < 256, "too many ONNX initializers")
                let weight = try Weight(graph.bytes(), limit: remaining)
                try require(weights[weight.name] == nil, "duplicate ONNX initializer")
                weights[weight.name] = weight
                remaining -= weight.matrix.elements.count
            case 10, 16: _ = try graph.bytes()
            case 11: input = try Port(graph.bytes())
            case 12: output = try Port(graph.bytes())
            case 13:
                try require(hints.count < 384, "too many ONNX value descriptors")
                hints.append(try Port(graph.bytes()))
            default: throw AdaptiveError("unsupported ONNX graph field \(field)")
            }
        }
        guard named, let input, let output, !nodes.isEmpty,
            input.rank >= 2, output.rank == input.rank, (input.rows ?? 1) <= 2048
        else {
            throw AdaptiveError("expected one ONNX input and output shaped [S,C] or [1,S,C]")
        }
        return try lower(
            nodes, input: input, output: output, hints: hints, weights: weights, opset: opset, budget: budget)
    }

    struct Port {
        let name: String
        let rows: Int?
        let width: Int
        let rank: Int
        var batched: Bool { rank == 3 }

        init(_ data: Data) throws {
            var value = ONNXProto(data), name = ""
            var dims = [Int?](), dtype = 0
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
                            case 2: dims = try Self.shape(tensor.bytes())
                            default: throw AdaptiveError("unsupported ONNX tensor type")
                            }
                        }
                    }
                case 3, 4: _ = try value.bytes()
                default: throw AdaptiveError("unsupported ONNX value descriptor")
                }
            }
            // Rank one is reserved for optional initializer descriptors. Only
            // the sequence dimension may vary. A batch of one is exact.
            guard !name.isEmpty, dtype == 1, !dims.isEmpty, dims.count != 3 || dims[0] == 1,
                let width = dims[dims.count - 1], dims.allSatisfy({ (1...65536).contains($0 ?? 1) })
            else { throw AdaptiveError("expected named Float32 tensor with known channels and batch") }
            self.name = name
            rank = dims.count
            rows = dims.count > 1 ? dims[dims.count - 2] : nil
            self.width = width
        }

        private static func shape(_ data: Data) throws -> [Int?] {
            var shape = ONNXProto(data), dims = [Int?]()
            while let field = try shape.next(repeated: [1]) {
                try require(field == 1 && dims.count < 3, "invalid ONNX rank")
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

    struct Weight {
        let name: String
        let matrix: Matrix
        let vector: Bool

        init(_ data: Data, limit: Int) throws {
            var tensor = ONNXProto(data), name = "", dtype = 0
            var dims = [Int](), values = [Float]()
            var storage: Int?
            while let field = try tensor.next(repeated: [1, 4, 16]) {
                switch field {
                case 1: try tensor.dimensions(into: &dims)
                case 2: dtype = try tensor.integer()
                case 4, 9:
                    try require(storage == nil || storage == field, "mixed ONNX weight encodings")
                    storage = field
                    try tensor.floats(into: &values, limit: limit, raw: field == 9)
                case 8: name = try tensor.string()
                case 12, 16: _ = try tensor.bytes()
                case 14:
                    let location = try tensor.integer()
                    try require(location == 0, "external ONNX weights are unsupported")
                default: throw AdaptiveError("expected dense, inline ONNX Float32 weights")
                }
            }
            guard !name.isEmpty, dtype == 1, let width = dims.last else {
                throw AdaptiveError("expected named ONNX Float32 weight")
            }
            self.name = name
            vector = dims.count == 1
            matrix = try Matrix(rows: dims.count == 1 ? 1 : dims[0], columns: width, values)
        }
    }

    enum Attribute: Equatable {
        case integer(Int)
        case scalar(Float)

        static func read(_ data: Data) throws -> (String, Attribute) {
            var entry = ONNXProto(data), name = "", type = 0
            var number: Int?, scalar: Float?
            while let key = try entry.next() {
                switch key {
                case 1: name = try entry.string()
                case 2: scalar = try entry.scalar()
                case 3: number = try entry.integer()
                case 13: _ = try entry.bytes()
                case 20: type = try entry.integer()
                default: throw AdaptiveError("expected scalar ONNX attribute")
                }
            }
            if type == 1, let scalar, number == nil { return (name, .scalar(scalar)) }
            if type == 2, let number, scalar == nil { return (name, .integer(number)) }
            throw AdaptiveError("invalid ONNX attribute type")
        }
    }

    struct Node {
        let op, output: String
        let inputs: [String]
        let attributes: [String: Attribute]

        init(_ data: Data) throws {
            var node = ONNXProto(data), op = "", output = ""
            var args = [String](), attrs = [String: Attribute]()
            while let tag = try node.next(repeated: [1, 5, 9]) {
                switch tag {
                case 1:
                    try require(args.count < 3, "too many ONNX operands")
                    args.append(try node.string())
                case 2: output = try node.string()
                case 3, 6, 9: _ = try node.bytes()
                case 4: op = try node.string()
                case 5:
                    let (key, value) = try Attribute.read(node.bytes())
                    try require(attrs.count < 4 && attrs[key] == nil, "duplicate or excessive ONNX attributes")
                    attrs[key] = value
                case 7, 8: try ONNX.checkDefaultDomain(node.string())
                default: throw AdaptiveError("unsupported ONNX node field \(tag)")
                }
            }
            if op == "Gemm" && args.count == 3 && args[2].isEmpty { args.removeLast() }
            try require(
                !op.isEmpty && !output.isEmpty && !args.isEmpty && !args.contains(""),
                "missing ONNX operation, operand or output")
            self.op = op
            self.output = output
            inputs = args
            attributes = attrs
        }
    }
}
