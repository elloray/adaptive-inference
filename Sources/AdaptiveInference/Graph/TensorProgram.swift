import Foundation

/// Executable, single-assignment tensor IR. A program owns immutable
/// parameters and exact operator semantics. Dataflow carries the associated
/// dependency, type and lifetime information for the placement planner.
public struct TensorProgram: Sendable {
    public enum Unary: String, Sendable {
        case tanh, gelu, geluTanh, erf, negate, absolute, exp, log, sqrt, reciprocal, logSoftmax
    }
    public enum Binary: String, Sendable { case add, subtract, multiply, divide, power, minimum, maximum }
    public enum Normalization: String, Sendable { case layerNorm, rmsNorm, headRMSNorm }

    public struct Step: Sendable {
        public enum Kernel: Hashable, Sendable {
            case projection(String)
            case gather(String)
            case bias(String)
            case convolution(TemporalConvolution, weight: String)
            case recurrent(RecurrentLayer)
            case mixture(MixtureOfExperts)
            case silu, relu, sigmoid, softmax, identity
            case unary(Unary)
            case leakyRelu(alpha: Float)
            case add, multiply
            case binary(Binary)
            case channel(Binary, weight: String, left: Bool)
            case concatenate, mean
            case reduce(Reduction)
            case function(Function)
            case spatial(SpatialWindow)
            case slice(start: Int, count: Int)
            case normalize(Normalization, gain: String, bias: String?, epsilon: Float)
            case rotary(width: Int, theta: Float)
            case rotaryTable(RotaryTable)
            case cumulativeSum(exclusive: Bool)
            /// A local window includes the current query. Positions stay absolute.
            case attention(Attention, causal: Bool, window: Int? = nil)

            var parameters: [String] {
                switch self {
                case .gather(let id), .projection(let id), .bias(let id), .channel(_, let id, _), .convolution(_, let id): [id]
                case .spatial(let window): window.parameters
                case .recurrent(let layer): layer.parameters
                case .mixture(let layer): layer.parameters
                case .rotaryTable(let t): [t.cosine, t.sine]
                case .normalize(_, let gain, let bias, _): [gain] + (bias.map { [$0] } ?? [])
                default: []
                }
            }

            public var operation: String {
                switch self {
                case .projection: "projection"
                case .mixture: "moe"
                case .gather: "gather"
                case .bias: "bias"
                case .convolution: "conv1d"
                case .recurrent(let layer): layer.kind.rawValue
                case .silu: "silu"
                case .relu: "relu"
                case .sigmoid: "sigmoid"
                case .softmax: "softmax"
                case .identity: "identity"
                case .unary(let op): op.rawValue
                case .leakyRelu: "leakyRelu"
                case .add: "add"
                case .multiply: "multiply"
                case .binary(let op): op.rawValue
                case .channel(let op, _, _): "channel/" + op.rawValue
                case .concatenate: "concatenate"
                case .mean: "mean"
                case .function(let function): function.rawValue
                case .reduce(let reduction): reduction.rawValue
                case .spatial(let window): window.name
                case .slice: "slice"
                case .normalize(let kind, _, _, _): kind.rawValue
                case .rotary: "rotary"
                case .rotaryTable: "rotaryTable"
                case .cumulativeSum: "cumulativeSum"
                case .attention(_, _, let window): window == nil ? "attention" : "slidingAttention"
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
    public let inputs: [Input]
    /// Minimum table size per public ID. With per-reader translations,
    /// use indexRanges for the legal interval before any translation.
    public let indexBounds: [String: Int]
    let indexMappings: [String: IndexPacking]
    public var indexRanges: [String: IntegerDomain] { indexMappings.mapValues(\.domain) }
    public let cachePorts: [String: CachePorts]
    public let recurrentPorts: [String: RecurrentPorts]
    public let inputWidth: Int
    public let rows: Int?
    /// A fixed leading unit dimension at the file boundary, stripped inside the IR.
    public let batched: Bool
    /// An image has one row per pixel in scan order, distinct from a sequence.
    public let image: ImageShape?
    /// Optional channels-first external ports.
    public let channelsFirst, outputChannelsFirst: Bool
    public let steps: [Step]
    public let weights: [String: Matrix]
    public let graph: Dataflow
    public let stateSchema: GraphStateSchema?
    let expertWorkspace: ExpertWorkspace?
    public let positionLimit: Int?
    public let managedPositions: [String]
    public let digest: String

    public init(
        input: String, inputWidth: Int, rows: Int? = nil, batched: Bool = false,
        channelsFirst: Bool = false, outputChannelsFirst: Bool? = nil,
        steps: [Step], weights: [String: Matrix],
        output: String
    ) throws {
        try self.init(
            input: input, inputWidth: inputWidth, rows: rows, batched: batched, channelsFirst: channelsFirst,
            outputChannelsFirst: outputChannelsFirst ?? channelsFirst, steps: steps, weights: weights,
            output: output, preserveOrder: false)
    }

    init(
        input: String, inputWidth: Int, rows: Int?, batched: Bool = false,
        channelsFirst: Bool = false, outputChannelsFirst: Bool = false,
        steps declared: [Step], weights: [String: Matrix],
        output: String, preserveOrder: Bool, inventoryDigest: String? = nil,
        ports: [Input]? = nil, indexBounds: [String: Int] = [:], indexMappings: [String: IndexPacking] = [:],
        cachePorts: [String: CachePorts] = [:],
        recurrentPorts: [String: RecurrentPorts] = [:], image: ImageShape? = nil
    ) throws {
        try require(
            !input.isEmpty && !declared.isEmpty && inputWidth > 0 && (rows ?? 1) > 0
                && (batched || (!channelsFirst && !outputChannelsFirst))
                && output != input && output != "input", "invalid tensor program interface")
        if let image {
            try require(
                rows == image.pixels && batched && channelsFirst && outputChannelsFirst && indexBounds.isEmpty,
                "image programs need fixed NCHW ports")
        }
        self.image = image
        var nodes: [Dataflow.Node] = [try .init("input", .input(TensorShape([-1, inputWidth])))]
        var definitions = [String: Step]()
        var tokens = [String: [String]]()
        var digests = [String: String]()
        for declaration in declared {
            let name = declaration.name
            if case .spatial(let window) = declaration.kernel {
                try require(window.image == image, "spatial window and input geometry differ")
            }
            if case .gather = declaration.kernel {
                try require(!indexBounds.isEmpty, "declare an integer gather input")
            }
            try require(
                name != input && name != "input" && definitions[name] == nil
                    && (input == "input" || !declaration.inputs.contains("input")),
                "reserved or duplicate value name")
            let step = Step(name, declaration.kernel, inputs: declaration.inputs.map { $0 == input ? "input" : $0 })
            var signature = [name, String(step.inputs.count)] + step.inputs + [step.kernel.operation]
            let op = try step.kernel.descriptor(weights, signature: &signature)
            let parameters = step.kernel.parameters
            signature.append(String(parameters.count))
            for id in parameters {
                guard let matrix = weights[id] else { throw AdaptiveError("missing tensor parameter") }
                // A file importer may already have hashed the complete,
                // immutable tensor inventory (including the configuration).
                let digest = inventoryDigest ?? digests[id] ?? matrix.elements.withUnsafeBytes { Evidence.digest(Data($0)) }
                digests[id] = digest
                signature += [id, String(matrix.rows), String(matrix.columns), digest]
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
            guard let source = step.inputs.first, let width = inferred[source]?.dimensions.last else {
                throw AdaptiveError("missing operator input")
            }
            try step.kernel.validate(width: width, weights: weights)
        }
        let ordered = graph.nodes.compactMap { definitions[$0.name] }
        let used = Set(ordered.flatMap { $0.kernel.parameters })
        self.input = input
        self.inputs = ports ?? [Input(input, width: inputWidth)]
        self.indexBounds = indexBounds
        self.indexMappings = indexMappings
        self.cachePorts = cachePorts
        self.recurrentPorts = recurrentPorts
        self.output = output
        self.inputWidth = inputWidth
        self.rows = rows
        self.batched = batched
        self.channelsFirst = channelsFirst
        self.outputChannelsFirst = outputChannelsFirst
        self.steps = ordered
        expertWorkspace = try ExpertWorkspace(ordered, weights: weights)
        self.weights = weights.filter { used.contains($0.key) }
        let rotations = ordered.compactMap { step -> RotaryTable? in
            if case .rotaryTable(let table) = step.kernel { return table }
            return nil
        }
        let limit = rotations.compactMap { weights[$0.cosine]?.rows }.min()
        try require((rows ?? 1) <= (limit ?? Int.max), "fixed sequence exceeds rotary table length")
        positionLimit = limit
        managedPositions = Set(rotations.compactMap(\.positionInput)).sorted()
        let schema = rows == nil
            ? GraphStateSchema(
                steps: ordered, graph: graph, cachePorts: cachePorts, recurrentPorts: recurrentPorts,
                positionLimit: limit)
            : nil
        stateSchema = schema
        self.graph = try schema?.annotate(graph) ?? graph
        let portDigest = try Evidence.digest(Evidence.data(self.inputs))
        let cacheDigest = try Evidence.digest(Evidence.data(cachePorts))
        let recurrentDigest = try Evidence.digest(Evidence.data(recurrentPorts))
        let signature = [
            "program-v5", portDigest, cacheDigest, recurrentDigest, input, String(inputWidth),
            rows.map(String.init) ?? "*", String(batched),
            String(channelsFirst), String(outputChannelsFirst), output,
        ]
            + ordered.flatMap { tokens[$0.name]! }
        let geometry = image.map { ["nchw", String($0.height), String($0.width)] } ?? []
        let indices = indexMappings.isEmpty ? [] : ["indices", try Evidence.digest(Evidence.data(indexMappings))]
        digest = try Evidence.digest(Evidence.data(signature + geometry + indices))
    }

    public func analyze(rows count: Int) throws -> Dataflow.Analysis {
        try require(
            (rows == nil || rows == count) && count <= (positionLimit ?? Int.max), "incorrect sequence length")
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
