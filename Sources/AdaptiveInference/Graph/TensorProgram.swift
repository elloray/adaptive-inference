import Foundation

/// Executable, single-assignment tensor IR. A program owns immutable
/// parameters and exact operator semantics. Dataflow carries the associated
/// dependency, type and lifetime information for the placement planner.
public struct TensorProgram: Sendable {
    public struct Step: Sendable {
        public enum Kernel: Hashable, Sendable {
            case projection(String)
            case bias(String)
            case silu, relu, sigmoid, softmax, identity
            case add, multiply
            case attention(Attention, causal: Bool)

            var parameter: String? {
                switch self {
                case .projection(let id), .bias(let id): id
                default: nil
                }
            }

            public var operation: String {
                switch self {
                case .projection: "projection"
                case .bias: "bias"
                case .silu: "silu"
                case .relu: "relu"
                case .sigmoid: "sigmoid"
                case .softmax: "softmax"
                case .identity: "identity"
                case .add: "add"
                case .multiply: "multiply"
                case .attention: "attention"
                }
            }
        }

        public let name: String
        public let kernel: Kernel
        public let inputs: [String]
        public init(_ name: String, _ kernel: Kernel, inputs: [String]) {
            self.name = name
            self.kernel = kernel
            self.inputs = inputs
        }
    }

    /// The external input name is canonicalized to "input" in steps and graph.
    public let input, output: String
    public let inputWidth: Int
    public let rows: Int?
    /// A fixed leading unit dimension at the file boundary, stripped inside the IR.
    public let batched: Bool
    public let steps: [Step]
    public let weights: [String: Matrix]
    public let graph: Dataflow
    public let digest: String

    public init(
        input: String, inputWidth: Int, rows: Int? = nil, batched: Bool = false,
        steps: [Step], weights: [String: Matrix],
        output: String
    ) throws {
        try self.init(
            input: input, inputWidth: inputWidth, rows: rows, batched: batched, steps: steps, weights: weights,
            output: output, preserveOrder: false)
    }

    init(
        input: String, inputWidth: Int, rows: Int?, batched: Bool = false,
        steps declared: [Step], weights: [String: Matrix],
        output: String, preserveOrder: Bool
    ) throws {
        try require(
            !input.isEmpty && !declared.isEmpty && inputWidth > 0 && (rows ?? 1) > 0
                && output != input && output != "input", "invalid tensor program interface")
        var nodes: [Dataflow.Node] = [try .init("input", .input(TensorShape([-1, inputWidth])))]
        var definitions = [String: Step]()
        var tokens = [String: [String]]()
        var digests = [String: String]()
        for declaration in declared {
            let name = declaration.name
            try require(
                name != input && name != "input" && definitions[name] == nil
                    && (input == "input" || !declaration.inputs.contains("input")),
                "reserved or duplicate value name")
            let step = Step(name, declaration.kernel, inputs: declaration.inputs.map { $0 == input ? "input" : $0 })
            var signature = [name, String(step.inputs.count)] + step.inputs + [step.kernel.operation]
            let op: Dataflow.Operation
            switch step.kernel {
            case .projection(let id), .bias(let id):
                guard let matrix = weights[id] else { throw AdaptiveError("missing tensor parameter") }
                if case .bias = step.kernel {
                    try require(matrix.rows == 1, "bias must be a channel vector")
                    op = .activation
                } else {
                    op = .linear(channels: matrix.rows)
                }
                let digest = digests[id] ?? matrix.elements.withUnsafeBytes { Evidence.digest(Data($0)) }
                digests[id] = digest
                signature += [id, String(matrix.rows), String(matrix.columns), digest]
            case .relu, .silu, .sigmoid, .softmax, .identity: op = .activation
            case .add: op = .residual
            case .multiply: op = .multiply
            case .attention(let heads, let causal):
                op = .attention(heads)
                signature += [String(heads.heads), String(heads.kvHeads), String(heads.width), String(causal)]
            }
            nodes.append(.init(name, op, inputs: step.inputs))
            definitions[name] = step
            tokens[name] = signature
        }
        let graph: Dataflow
        let inferred: [String: TensorShape]
        if preserveOrder {
            graph = try Dataflow(nodes, outputs: [output])
            inferred = graph.shapes
        } else {
            (graph, inferred) = try Dataflow.imported(nodes, outputs: [output])
        }
        // Validate parameter dimensions even on branches pruned by import.
        for step in definitions.values {
            if let id = step.kernel.parameter {
                try require(inferred[step.inputs[0]]?.dimensions.last == weights[id]?.columns, "weight shape mismatch")
            }
        }
        let ordered = graph.nodes.compactMap { definitions[$0.name] }
        let used = Set(ordered.compactMap { $0.kernel.parameter })
        self.input = input
        self.output = output
        self.inputWidth = inputWidth
        self.rows = rows
        self.batched = batched
        self.steps = ordered
        self.weights = weights.filter { used.contains($0.key) }
        self.graph = graph
        let signature = ["program-v1", input, String(inputWidth), rows.map(String.init) ?? "*", String(batched), output]
            + ordered.flatMap { tokens[$0.name]! }
        digest = try Evidence.digest(Evidence.data(signature))
    }

    public func analyze(rows count: Int) throws -> Dataflow.Analysis {
        try require(rows == nil || rows == count, "incorrect fixed row count")
        return try graph.analyze(specializations: ["input": [count, inputWidth]])
    }
}

extension Matrix {
    /// ONNX Softmax on the final, channel dimension.
    func rowSoftmax() throws -> Matrix {
        var result = elements
        for row in 0..<rows {
            let range = (row * columns)..<((row + 1) * columns)
            let high = elements[range].max()!
            var total: Float = 0
            for i in range {
                result[i] = expf(elements[i] - high)
                total += result[i]
            }
            for i in range { result[i] /= total }
        }
        return try Matrix(rows: rows, columns: columns, result)
    }
}
