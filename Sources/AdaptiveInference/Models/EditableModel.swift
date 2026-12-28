import CoreAI
import Foundation

/// A small, data-only operator graph. The file names values and weights.
/// The host supplies all executable kernels and chooses legal placements.
public struct EditableModel: Workload {
    public static let filename = "adaptive-tensors.json"

    public enum Format: String, Sendable {
        case onnx, editable
    }

    /// Source recognition only. The decoder still validates the entire asset.
    public static func format(at root: URL) -> Format? {
        if root.pathExtension.lowercased() == "onnx" { return .onnx }
        if FileManager.default.fileExists(atPath: root.appending(path: filename).path) { return .editable }
        return nil
    }

    public struct Summary: Encodable, Sendable {
        public let entry = "forward"
        public let input: String
        public let rows: Int?
        public let batched: Bool
        public let inputWidth, maxRows: Int
        public let output: String
        public let outputWidth: Int
        public let operations: [String: Int]
        public struct Value: Encodable, Sendable {
            public let name, operation: String
            public let inputs: [String]
            public let depth, readers, lastUse, bytesPerRow: Int
        }
        public let values: [Value]
        public let peakLiveBytesPerRow: Int
        /// Sum over distinct crossing edges. Includes neither driver
        /// allocations nor the implicit return of the final result to the host.
        public let boundaryBytesPerRow: [String: Int]
    }

    private struct Manifest: Decodable {
        struct Weight: Decodable {
            let rows, columns: Int
            let values: [Float]
        }

        struct Step: Decodable {
            enum Kind: String, Decodable {
                case projection, bias, silu, relu, sigmoid, softmax, identity, add, multiply, attention
            }
            let name: String
            let op: Kind
            let inputs: [String]
            let weight: String?
            let attention: Attention?
            let causal: Bool?

            func decode() throws -> TensorGraph.Step {
                try require(
                    (1...128).contains(name.utf8.count) && name != "input" && (1...3).contains(inputs.count)
                        && inputs.allSatisfy { (1...128).contains($0.utf8.count) },
                    "invalid editable step")
                let kernel: TensorGraph.Step.Kernel
                switch op {
                case .projection, .bias:
                    guard let weight, attention == nil, causal == nil, inputs.count == 1 else {
                        throw AdaptiveError("expected a unary operation and a weight")
                    }
                    kernel = op == .projection ? .projection(weight) : .bias(weight)
                case .attention:
                    guard let attention, let causal, weight == nil, inputs.count == 3 else {
                        throw AdaptiveError("expected Q, K, V, head dimensions and a causal flag")
                    }
                    kernel = .attention(attention, causal: causal)
                default:
                    let binary = op == .add || op == .multiply
                    try require(
                        weight == nil && attention == nil && causal == nil
                            && inputs.count == (binary ? 2 : 1), "invalid pointwise operation")
                    switch op {
                    case .silu: kernel = .silu
                    case .relu: kernel = .relu
                    case .sigmoid: kernel = .sigmoid
                    case .softmax: kernel = .softmax
                    case .identity: kernel = .identity
                    case .add: kernel = .add
                    case .multiply: kernel = .multiply
                    default: throw AdaptiveError("unknown pointwise operation")
                    }
                }
                return .init(name, kernel, inputs: inputs)
            }
        }

        let version, inputWidth: Int
        let steps: [Step]
        let weights: [String: Weight]
        let output: String
    }

    public let summary: Summary
    public let parameterBytes: Int
    public let identity: PlanIdentity
    public let graph: TensorGraph
    public var program: TensorProgram { graph.program }
    public var baseline: String { graph.baseline }
    public var graphExecutions: [String: GraphExecution] { graph.graphExecutions }
    public var resident: Set<String> { graph.resident }

    public init(at directory: URL, trustedDigest: String? = nil, budget: Int? = nil) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let onnx = Self.format(at: root) == .onnx
        let url = try onnx
            ? AssetInventory.checkedURL(root.deletingLastPathComponent(), root.lastPathComponent)
            : AssetInventory.checkedURL(root, Self.filename)
        let length = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
        let limit = (onnx ? 128 : 8) << 20
        try require((1...limit).contains(length), "invalid editable model size")
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        guard let data = try file.read(upToCount: length + 1), data.count == length else {
            throw AdaptiveError("editable model changed while reading")
        }
        let digest = Evidence.digest(data)
        try require(trustedDigest == nil || trustedDigest == digest, "untrusted editable model")
        let program = try onnx
            ? ONNX.decode(data, budget: min(budget ?? Int.max, 64 << 20))
            : Self.decodeManifest(data, budget: budget)
        let model = try TensorGraph(program: program, maxPlacements: 32, maxScoreElements: 1 << 22)
        // All supported operations preserve rows. Bound the total logical
        // activations, including branches. TensorGraph also checks scratch.
        let analysis = try model.graph.analyze(specializations: ["input": [1, program.inputWidth]])
        let perRow = analysis.bytes.values.reduce(0, +)
        guard let width = analysis.shapes[program.output]?.dimensions.last, perRow > 0, perRow <= 64 << 20 else {
            throw AdaptiveError("invalid editable output or activation size")
        }
        let graph = model.graph
        let operations = Dictionary(uniqueKeysWithValues: program.steps.map { ($0.name, $0.kernel.operation) })
        let values = graph.nodes.map { node in
            Summary.Value(
                name: node.name, operation: operations[node.name] ?? node.operation.kind, inputs: node.inputs,
                depth: analysis.depth[node.name]!, readers: analysis.fanOut[node.name]!,
                lastUse: graph.lastUse[node.name]!, bytesPerRow: analysis.bytes[node.name]!)
        }
        var crossing = [String: Int]()
        for route in model.identity.routes {
            let placement = Dictionary(uniqueKeysWithValues: route.stages.map { ($0.name, $0.backend) })
            let cuts = try graph.cuts(for: placement)
            crossing[route.id] = cuts.reduce(0) { $0 + analysis.bytes[$1.source]! }
        }
        let maxRows = min(2048, (64 << 20) / perRow)
        try require((program.rows ?? 1) <= maxRows, "fixed rows exceed activation budget")
        summary = Summary(
            input: program.input, rows: program.rows, batched: program.batched,
            inputWidth: program.inputWidth, maxRows: program.rows ?? maxRows,
            output: program.output, outputWidth: width,
            operations: Dictionary(grouping: values, by: \.operation).mapValues(\.count),
            values: values, peakLiveBytesPerRow: analysis.peakBytes, boundaryBytesPerRow: crossing)
        parameterBytes = program.weights.values.reduce(0) { $0 + $1.elements.count * 4 }
        self.graph = model
        identity = try PlanIdentity(
            model: digest, revision: (onnx ? "onnx-1/" : "editable-2/") + model.identity.revision,
            routes: model.identity.routes, hardware: model.identity.hardware)
    }

    private static func decodeManifest(_ data: Data, budget: Int?) throws -> TensorProgram {
        let spec = try JSONDecoder().decode(Manifest.self, from: data)
        try require(
            spec.version == 1 && (1...65536).contains(spec.inputWidth) && (1...128).contains(spec.steps.count)
                && spec.weights.count <= spec.steps.count && spec.steps.contains { $0.name == spec.output },
            "invalid editable manifest")
        let steps = try spec.steps.map { try $0.decode() }
        try require(
            Set(spec.steps.compactMap(\.weight)) == Set(spec.weights.keys), "missing or unused weight")
        let limit = min(budget ?? Int.max, 4 << 20)
        try require(limit >= 0, "negative weight budget")
        var matrices = [String: Matrix](), bytes = 0
        for (name, weight) in spec.weights {
            try require(
                (1...128).contains(name.utf8.count) && (1...65536).contains(weight.rows)
                    && (1...65536).contains(weight.columns) && weight.values.count <= (limit - bytes) / 4,
                "invalid weight shape or exceeded weight budget")
            matrices[name] = try Matrix(rows: weight.rows, columns: weight.columns, weight.values)
            bytes += weight.values.count * 4
        }
        return try TensorProgram(
            input: "input", inputWidth: spec.inputWidth, steps: steps, weights: matrices, output: spec.output)
    }

    private func tensor(_ input: FunctionInput) throws -> NDArray {
        guard input.entry == summary.entry, input.tensors.count == 1,
            let tensor = input.tensors[summary.input], tensor.scalarType == .float32,
            tensor.shape.count == (summary.batched ? 3 : 2),
            !summary.batched || tensor.shape[0] == 1,
            let rows = tensor.shape.dropLast().last, (1...summary.maxRows).contains(rows),
            summary.rows == nil || rows == summary.rows,
            tensor.shape.last == summary.inputWidth
        else { throw AdaptiveError("expected forward(\(summary.input)) with a compatible float32 tensor") }
        return tensor
    }

    public func classify(_ input: FunctionInput) throws -> RequestClass {
        try RequestClass(summary.entry, shape: Array(tensor(input).shape.suffix(2)))
    }

    public func available(for request: RequestClass) async -> Set<String> {
        guard let rows = request.shape.first, rows <= summary.maxRows else { return [] }
        return await graph.available(for: request)
    }

    public func residentRoutes(for request: RequestClass) async -> Set<String> {
        await graph.residentRoutes(for: request)
    }

    public func bind(_ request: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<FunctionInput, [String: NDArray]>
    {
        guard let rows = request.shape.first, rows <= summary.maxRows else { throw AdmissionFailure.unavailable }
        let bound = try await graph.bind(request, route: route, resources: resources)
        return BoundRoute(setupMS: bound.setupMS) { input in
            let result = try await bound.run(self.matrix(input)).tensor
            let shape = (self.summary.batched ? [1] : []) + [result.rows, result.columns]
            return [self.summary.output: try NDArray(result.elements, shape)]
        }
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        _ = try await bind(request, route: route, resources: resources)
    }

    private func matrix(_ input: FunctionInput) throws -> Matrix {
        let value = try tensor(input)
        return try Matrix(
            rows: value.shape[summary.batched ? 1 : 0], columns: summary.inputWidth, value.values(Float.self))
    }

    public func calibrationRoutes(_ input: FunctionInput, candidates: Set<String>) async throws -> Set<String> {
        try await graph.calibrationRoutes(matrix(input), candidates: candidates)
    }

    public func execute(_ input: FunctionInput, route: String) async throws -> [String: NDArray] {
        let bound = try await bind(classify(input), route: route, resources: .current())
        return try await bound.run(input)
    }
}
