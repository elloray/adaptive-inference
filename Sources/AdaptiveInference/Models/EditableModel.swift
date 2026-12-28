import CoreAI
import Foundation

/// A small, data-only operator graph. The file names values and weights.
/// The host supplies all executable kernels and chooses legal placements.
public struct EditableModel: Workload {
    public static let filename = "adaptive-tensors.json"

    public enum Format: String, Sendable {
        case onnx, editable, safetensors
    }

    /// Source recognition only. The decoder still validates the entire asset.
    public static func format(at root: URL) -> Format? {
        if root.pathExtension.lowercased() == "onnx" { return .onnx }
        if root.pathExtension.lowercased() == "safetensors" { return .safetensors }
        if FileManager.default.fileExists(atPath: root.appending(path: filename).path) { return .editable }
        return nil
    }

    public struct Summary: Encodable, Sendable {
        public let entry = "forward"
        public let input: String
        public let inputs: [TensorProgram.Input]
        public let indexBounds: [String: Int]
        public let indexRanges: [String: IntegerDomain]
        public let rows: Int?
        public let batched: Bool
        public let image: ImageShape?
        public let channelsFirst, outputChannelsFirst: Bool
        public let inputWidth, maxRows: Int
        public let managedPositions: [String]
        public let output: String
        public let outputWidth: Int
        public let state: GraphStateSchema?
        /// Interactive context limit and largest intermediate prompt tile.
        public let maxSessionRows, promptChunkRows: Int?
        /// One collected prompt + continuation. Independent of the tile size.
        public let maxCollectedRows: Int?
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
        /// Only present for routes with a separate continuation schedule.
        public let decodeBoundaryBytesPerRow: [String: Int]
    }

    public let summary: Summary
    public let parameterBytes: Int
    public let identity: PlanIdentity
    public let graph: TensorGraph
    let streaming: StreamCompiler?
    public var program: TensorProgram { graph.program }
    public var baseline: String { graph.baseline }
    public var graphExecutions: [String: GraphExecution] {
        var result = graph.graphExecutions
        for route in streaming?.routes ?? [] {
            let stages = Array(route.stages.dropFirst()) + Array((route.decodeStages ?? []).dropFirst())
            let devices = Set(stages.flatMap(\.backends))
            if devices.count > 1 { result[route.id] = .mixed }
            else { result[route.id] = route.decodeStages == nil ? .whole : .staged }
        }
        return result
    }
    public var resident: Set<String> { graph.resident }

    public init(
        at directory: URL, trustedDigest: String? = nil, budget: Int? = nil, stateBudget: MemoryBudget? = nil
    ) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let loaded = try Self.readProgram(at: root, trustedDigest: trustedDigest, budget: budget)
        try self.init(
            program: loaded.program, digest: loaded.digest, format: loaded.revision, stateBudget: stateBudget)
    }

    /// The direct Swift entry uses the same planning and state path as a file.
    public init(program: TensorProgram, stateBudget: MemoryBudget? = nil) throws {
        try self.init(program: program, digest: program.digest, format: "ir-1", stateBudget: stateBudget)
    }

    init(
        program: TensorProgram, digest: String, format: String, stateBudget: MemoryBudget?,
        metal: MetalExecutor? = try? MetalExecutor()
    ) throws {
        let model = try TensorGraph(program: program, metal: metal, maxPlacements: 32, maxScoreElements: 1 << 22)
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
        let maxRows: Int
        if program.image != nil {
            // Fixed shapes permit a separate peak limit and a bounded total
            // across many sequential layers, including expanded patches.
            maxRows = min(65_536, (64 << 20) / analysis.peakBytes, (512 << 20) / perRow)
        } else {
            maxRows = min(2048, (64 << 20) / perRow, program.positionLimit ?? Int.max)
        }
        try require((program.rows ?? 1) <= maxRows, "fixed rows exceed activation budget")
        let schema = program.stateSchema
        let stream = try schema.map { schema in
            try StreamCompiler(
                program: program, schema: schema, maxRows: min(1 << 20, program.positionLimit ?? Int.max),
                budget: stateBudget ?? MemoryBudget(bytes: Resources.current().available / 2),
                metal: model.metal, allowANE: model.identity.hardware.neuralEngines > 0, chunkLimit: maxRows,
                expertCache: model.expertCache)
        }
        streaming = stream
        let routes = model.identity.routes + (stream?.routes ?? [])
        func boundaryBytes(_ stages: [Route.Stage]) throws -> Int {
            let placement = Dictionary(uniqueKeysWithValues: stages.map { ($0.name, $0.backend) })
            let cuts = try graph.cuts(for: placement)
            var bytes = cuts.reduce(0) { $0 + analysis.bytes[$1.source]! }
            for (step, stage) in zip(program.steps, stages.dropFirst()) where stage.parallelBackend != nil {
                bytes += analysis.bytes[step.inputs[0]]! + analysis.bytes[step.name]!
            }
            return bytes
        }
        var crossing = [String: Int](), decodeCrossing = [String: Int]()
        for route in routes {
            crossing[route.id] = try boundaryBytes(route.stages)
            if let decode = route.decodeStages { decodeCrossing[route.id] = try boundaryBytes(decode) }
        }
        let externalBytes = 4 * (program.inputWidth + width + program.inputs.filter { $0.indexType == .int64 }.count)
        summary = Summary(
            input: program.input, inputs: program.inputs, indexBounds: program.indexBounds,
            indexRanges: program.indexRanges,
            rows: program.rows, batched: program.batched, image: program.image,
            channelsFirst: program.channelsFirst, outputChannelsFirst: program.outputChannelsFirst,
            inputWidth: program.inputWidth, maxRows: program.rows ?? maxRows,
            managedPositions: program.managedPositions, output: program.output, outputWidth: width, state: schema,
            maxSessionRows: stream?.maxRows, promptChunkRows: stream?.chunkRows,
            maxCollectedRows: stream.map { min($0.maxRows, (64 << 20) / externalBytes) },
            operations: Dictionary(grouping: values, by: \.operation).mapValues(\.count),
            values: values, peakLiveBytesPerRow: analysis.peakBytes, boundaryBytesPerRow: crossing,
            decodeBoundaryBytesPerRow: decodeCrossing)
        parameterBytes = program.weights.values.reduce(0) { $0 + $1.elements.count * 4 }
        self.graph = model
        identity = try PlanIdentity(
            model: digest, revision: format + "/" + model.identity.revision + (stream == nil ? "" : "/interactive-1"),
            routes: routes, hardware: model.identity.hardware)
    }

    public func classify(_ input: FunctionInput) throws -> RequestClass {
        if input.entry == StreamCompiler.phase { return try sequenceRequest(input) }
        try require(input.entry == summary.entry, "unexpected graph entry")
        let count = try program.checkedRows(input.tensors, limit: summary.maxRows)
        return RequestClass(summary.entry, shape: [count, summary.inputWidth])
    }

    public func available(for request: RequestClass) async -> Set<String> {
        if let streaming, streaming.accepts(request) {
            let total = request.shape[0] + request.expectedSteps
            guard let limit = summary.maxCollectedRows, total <= limit else { return [] }
            var paths = streaming.available(request, capacity: total, interactive: false)
            if total > summary.maxRows { paths.remove(StreamCompiler.recompute) }
            return paths
        }
        guard let rows = request.shape.first, rows <= summary.maxRows else { return [] }
        return await graph.available(for: request)
    }

    public func residentRoutes(for request: RequestClass) async -> Set<String> {
        if let streaming, streaming.accepts(request) { return await streaming.resident(request) }
        return await graph.residentRoutes(for: request)
    }

    public func bind(_ request: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<FunctionInput, [String: NDArray]>
    {
        if request.phase == StreamCompiler.phase {
            return try await bindSequence(request, route: route, resources: resources)
        }
        guard let rows = request.shape.first, rows <= summary.maxRows else { throw AdmissionFailure.unavailable }
        let bound = try await graph.bind(request, route: route, resources: resources)
        return BoundRoute(reportingSetupMS: bound.setupMS) { input in
            let result = try await bound.run(self.matrix(input))
            return ([self.summary.output: try self.program.array(result.tensor)], result.residency)
        }
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        _ = try await bind(request, route: route, resources: resources)
    }

    private func matrix(_ input: FunctionInput) throws -> Matrix {
        try require(input.entry == summary.entry, "unexpected graph entry")
        return try program.matrix(input.tensors, limit: summary.maxRows)
    }

    public func calibrationRoutes(_ input: FunctionInput, candidates: Set<String>) async throws -> Set<String> {
        if input.entry == StreamCompiler.phase { return candidates }
        return try await graph.calibrationRoutes(matrix(input), candidates: candidates)
    }

    public func execute(_ input: FunctionInput, route: String) async throws -> [String: NDArray] {
        let bound = try await bind(classify(input), route: route, resources: .current())
        return try await bound.run(input)
    }
}

public extension Adaptive {
    static func load(
        model program: TensorProgram, goal: Goal = .performance, mode: ExecutionMode = .dynamic,
        calibration: Calibration? = nil, stateBudget: MemoryBudget? = nil
    ) throws -> Engine<EditableModel> {
        try load(
            model: EditableModel(program: program, stateBudget: stateBudget),
            goal: goal, mode: mode, calibration: calibration)
    }
}
