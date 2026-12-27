import CoreAI
import Foundation

/// A small, data-only operator graph. The file names values and weights.
/// The host supplies all executable kernels and chooses legal placements.
public struct EditableModel: Workload {
    public static let filename = "adaptive-tensors.json"

    public struct Summary: Encodable, Sendable {
        public let entry = "forward"
        public let input = "input"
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
            enum Kind: String, Decodable { case projection, silu, add, attention }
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
                case .projection:
                    guard let weight, attention == nil, causal == nil, inputs.count == 1 else {
                        throw AdaptiveError("expected a unary projection and a weight")
                    }
                    kernel = .projection(weight)
                case .attention:
                    guard let attention, let causal, weight == nil, inputs.count == 3 else {
                        throw AdaptiveError("expected Q, K, V, head dimensions and a causal flag")
                    }
                    kernel = .attention(attention, causal: causal)
                case .silu, .add:
                    try require(
                        weight == nil && attention == nil && causal == nil
                            && inputs.count == (op == .silu ? 1 : 2), "invalid pointwise operation")
                    kernel = op == .silu ? .silu : .add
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
    public var baseline: String { graph.baseline }
    public var graphExecutions: [String: GraphExecution] { graph.graphExecutions }
    public var resident: Set<String> { graph.resident }

    public init(at directory: URL, trustedDigest: String? = nil, budget: Int? = nil) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let url = try AssetInventory.checkedURL(root, Self.filename)
        let length = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
        try require((1...(8 << 20)).contains(length), "invalid editable manifest size")
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        guard let data = try file.read(upToCount: length + 1), data.count == length else {
            throw AdaptiveError("editable manifest changed while reading")
        }
        let digest = Evidence.digest(data)
        try require(trustedDigest == nil || trustedDigest == digest, "untrusted editable manifest")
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
        let metal = matrices.isEmpty ? nil : (try? MetalExecutor())
        let model = try TensorGraph(
            inputWidth: spec.inputWidth, steps: steps, weights: matrices, metal: metal,
            maxPlacements: 32, maxScoreElements: 1 << 22, output: spec.output)
        // All supported operations preserve rows. Bound the total logical
        // activations, including branches. TensorGraph also checks scratch.
        let analysis = try model.graph.analyze(specializations: ["input": [1, spec.inputWidth]])
        let perRow = analysis.bytes.values.reduce(0, +)
        guard let width = analysis.shapes[spec.output]?.dimensions.last, perRow > 0, perRow <= 64 << 20 else {
            throw AdaptiveError("invalid editable output or activation size")
        }
        let graph = model.graph
        let values = graph.nodes.map { node in
            Summary.Value(
                name: node.name, operation: node.operation.kind, inputs: node.inputs,
                depth: analysis.depth[node.name]!, readers: analysis.fanOut[node.name]!,
                lastUse: graph.lastUse[node.name]!, bytesPerRow: analysis.bytes[node.name]!)
        }
        var crossing = [String: Int]()
        for route in model.identity.routes {
            let placement = Dictionary(uniqueKeysWithValues: route.stages.map { ($0.name, $0.backend) })
            let cuts = try graph.cuts(for: placement)
            crossing[route.id] = cuts.reduce(0) { $0 + analysis.bytes[$1.source]! }
        }
        summary = Summary(
            inputWidth: spec.inputWidth, maxRows: min(2048, (64 << 20) / perRow),
            output: spec.output, outputWidth: width, operations: analysis.operationCounts,
            values: values, peakLiveBytesPerRow: analysis.peakBytes, boundaryBytesPerRow: crossing)
        parameterBytes = bytes
        self.graph = model
        identity = try PlanIdentity(
            model: digest, revision: "editable-1/" + model.identity.revision,
            routes: model.identity.routes, hardware: model.identity.hardware)
    }

    private func tensor(_ input: FunctionInput) throws -> NDArray {
        guard input.entry == summary.entry, input.tensors.count == 1,
            let tensor = input.tensors[summary.input], tensor.scalarType == .float32,
            tensor.shape.count == 2, (1...summary.maxRows).contains(tensor.shape[0]),
            tensor.shape[1] == summary.inputWidth
        else { throw AdaptiveError("expected forward(input) with a compatible 2D float32 tensor") }
        return tensor
    }

    public func classify(_ input: FunctionInput) throws -> RequestClass {
        try RequestClass(summary.entry, shape: tensor(input).shape)
    }

    public func available(for request: RequestClass) async -> Set<String> {
        await graph.available(for: request)
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        try await graph.admit(request, route: route, resources: resources)
    }

    private func matrix(_ input: FunctionInput) throws -> Matrix {
        let value = try tensor(input)
        return try Matrix(rows: value.shape[0], columns: summary.inputWidth, value.values(Float.self))
    }

    public func calibrationRoutes(_ input: FunctionInput, candidates: Set<String>) async throws -> Set<String> {
        try await graph.calibrationRoutes(matrix(input), candidates: candidates)
    }

    public func execute(_ input: FunctionInput, route: String) async throws -> [String: NDArray] {
        let result = try await graph.execute(matrix(input), route: route).tensor
        return [summary.output: try NDArray(result.elements, [result.rows, result.columns])]
    }
}
