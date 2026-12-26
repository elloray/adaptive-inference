import Foundation

public struct Prompt: Sendable {
    public let tokens: [Int]
    public let maximum: Int
    public init(_ tokens: [Int], maximum: Int) {
        self.tokens = tokens
        self.maximum = maximum
    }
}

public struct Generation: Sendable {
    public let tokens: [Int]
    public let text: String
    public let prefillMS: Double
    public let decodeMS: [Double]
}

public struct TextWorkload: Workload {
    private enum Execution: Sendable {
        case dense(ProjectionDevice, paged: Bool, fused: Bool)
        case exported(TextProgram)
    }
    public let model: Qwen2
    public let graph: Dataflow
    public let baseline = "cpu/paged"
    public let identity: PlanIdentity
    public let resident: Set<String>
    private let implementations: [String: Execution]
    private let budget: MemoryBudget
    private let pageSize = 16

    public init(
        _ model: Qwen2, metal: MetalExecutor? = nil, programs: [TextProgram] = [],
        budget: MemoryBudget? = nil
    ) throws {
        self.model = model
        graph = try model.dataflow()
        self.budget = try budget ?? MemoryBudget(bytes: Resources.current().available / 2)
        var routes = [Route]()
        var execution = [String: Execution]()
        func register(_ id: String, _ implementation: Execution, _ device: Backend, _ variant: String) throws {
            try require(execution[id] == nil, "duplicate language program")
            routes.append(
                Route(
                    id,
                    stages: [
                        .init("prefill", on: device, variant: variant),
                        .init("decode", on: device, variant: variant),
                    ]))
            execution[id] = implementation
        }
        try register(baseline, .dense(.cpu, paged: true, fused: false), .accelerate, "paged")
        try register("cpu/full", .dense(.cpu, paged: false, fused: false), .accelerate, "recompute")
        try register("cpu/fused", .dense(.cpu, paged: true, fused: true), .accelerate, "fused")
        if let metal {
            _ = try graph.projectionCuts(using: .metal)
            try register("mps/paged", .dense(.gpu(metal), paged: true, fused: true), .metal, "projection")
        }
        for item in programs {
            let name =
                "coreai/\(item.program.preference.rawValue)/\(item.prompt)/\(item.capacity)/\(item.half ? "f16" : "f32")"
            try register(name, .exported(item), .coreAI(item.program.preference), item.identity)
        }
        implementations = execution
        resident = Set(execution.keys)
        // Old MPS calibrations may include pressure from retained command buffers.
        let revision = metal == nil ? "dense-text-v1" : "dense-text-v2"
        identity = try PlanIdentity(model: model.identity, revision: revision, routes: routes)
    }

    public func classify(_ input: Prompt) throws -> RequestClass {
        try require(
            !input.tokens.isEmpty && input.maximum > 0 && input.tokens.count <= model.context
                && input.maximum - 1 <= model.context - input.tokens.count
                && input.tokens.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt or generation length")
        return RequestClass("generation", shape: [input.tokens.count], expectedSteps: input.maximum - 1)
    }

    public func available(for request: RequestClass) async -> Set<String> {
        resident.filter { id in
            guard case .exported(let graph) = implementations[id] else { return true }
            return request.shape == [graph.prompt] && request.expectedSteps <= graph.capacity - graph.prompt
        }
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        guard let implementation = implementations[route], let count = request.shape.first,
            count > 0, request.expectedSteps >= 0, count <= model.context,
            request.expectedSteps <= model.context - count
        else { throw AdmissionFailure.unavailable }
        let bytes: Int
        switch implementation {
        case .dense(_, true, _):
            let pages = (count + request.expectedSteps - 1) / pageSize + 1
            bytes = try product([pages, pageSize, model.layers, model.attention.kvWidth, 8])
        case .dense(_, false, _):
            bytes = 0
        case .exported(let graph):
            bytes = graph.stateBytes
        }
        // Check the upper bound before starting. Actual page reservations
        // remain atomic and on demand. A concurrent loss never causes replay.
        if bytes > budget.remaining { throw AdmissionFailure.insufficientMemory }
    }

    public func variableWork(_ output: Generation) -> VariableWork? {
        VariableWork(units: output.decodeMS.count, elapsedMS: output.decodeMS.reduce(0, +))
    }

    public func execute(_ input: Prompt, route: String) async throws -> Generation {
        _ = try classify(input)
        guard let backend = implementations[route] else { throw AdaptiveError("unknown text route") }
        let start = ContinuousClock.now
        let lease: MemoryBudget.Reservation?
        if case .exported(let graph) = backend {
            lease = try budget.reserve(graph.stateBytes)
        } else {
            lease = nil
        }
        defer { withExtendedLifetime(lease) {} }
        var context = input.tokens
        var output = [Int]()
        var times = [Double]()
        var logits: Matrix
        let cached: TextSession?, exported: TextProgramSession?
        switch backend {
        case .dense(let device, true, let fused):
            let session = try model.session(device: device, pageSize: pageSize, fused: fused, budget: budget)
            cached = session
            exported = nil
            logits = try await session.prefill(context)
        case .dense(let device, false, let fused):
            cached = nil
            exported = nil
            logits = try model.step(context, at: 0, pages: nil, on: device, fused: fused)
        case .exported(let graph):
            try require(
                graph.prompt == input.tokens.count && input.maximum - 1 <= graph.capacity - graph.prompt,
                "unavailable prompt specialization")
            let session = graph.session()
            exported = session
            cached = nil
            logits = try await session.prefill(context)
        }
        let first = milliseconds(.now - start)
        for i in 0..<input.maximum {
            try Task.checkCancellation()
            guard let token = logits.elements.indices.max(by: { logits.elements[$0] < logits.elements[$1] })
            else {
                throw AdaptiveError("no logits")
            }
            output.append(token)
            if token == model.eos || i + 1 == input.maximum { break }
            let tick = ContinuousClock.now
            if let cached {
                logits = try await cached.decode(token)
            } else if let exported {
                logits = try await exported.decode(token)
            } else {
                context.append(token)
                logits = try model.step(context, at: 0, pages: nil, on: .cpu, fused: false)
            }
            times.append(milliseconds(.now - tick))
        }
        return try Generation(tokens: output, text: model.text(output), prefillMS: first, decodeMS: times)
    }
}
