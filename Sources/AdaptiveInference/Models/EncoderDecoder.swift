import CoreAI
import Foundation

public extension FunctionInput {
    /// Source features run once. Optional continuation rows are submitted
    /// individually after the prompt and may never change earlier outputs.
    static func encoderDecoder(source: NDArray, prompt: NDArray? = nil, continuation: NDArray? = nil) -> Self {
        var tensors = ["source": source]
        tensors["prompt"] = prompt
        tensors["continuation"] = continuation
        return Self(EncoderDecoder.entry, tensors)
    }

    static func encoderDecoder(
        source: [String: NDArray], prompt: NDArray? = nil, continuation: NDArray? = nil
    ) -> Self {
        var tensors = Dictionary(uniqueKeysWithValues: source.map { ("source/" + $0.key, $0.value) })
        tensors["prompt"] = prompt
        tensors["continuation"] = continuation
        return Self(EncoderDecoder.entry, tensors)
    }
}

/// A pair of independently lowered programs joined by one typed edge. The
/// author specifies what the edge means. Adaptive chooses both placements
/// together and creates a fresh state owner for every invocation.
public struct EncoderDecoder: Workload {
    public enum Connection: Encodable, Sendable, Equatable {
        /// Prepend the encoder output to the decoder's optional embedded prompt.
        case prefix
        /// Each encoder row contains [K | V]. Prompt and continuation rows
        /// are projected queries. Optionally add the query to the context.
        case crossAttention(Attention, residual: Bool = false)

        var geometry: Attention? {
            if case .crossAttention(let g, _) = self { return g }
            return nil
        }
    }

    public static let entry = "encoder-decoder"
    static let openEntry = "open-encoder-decoder"
    public let encoder, decoder: EditableModel
    public let connection: Connection
    public let identity: PlanIdentity
    public let baseline = "host"
    public let graphExecutions: [String: GraphExecution]
    public var resident: Set<String> { [baseline] }
    let stream: StreamCompiler
    let pairs: [String: StagePair]

    public init(
        encoder: TensorProgram, decoder: TensorProgram, connection: Connection = .prefix,
        stateBudget: MemoryBudget? = nil, metal: MetalExecutor? = (try? MetalExecutor())
    ) throws {
        let first = try EditableModel(
            program: encoder, digest: encoder.digest, format: "ir-1", stateBudget: nil, metal: metal)
        let second = try EditableModel(
            program: decoder, digest: decoder.digest, format: "ir-1", stateBudget: stateBudget, metal: metal)
        try self.init(first: first, second: second, connection: connection, provenance: [])
    }

    init(first: EditableModel, second: EditableModel, connection: Connection, provenance: [String]) throws {
        let decoder = second.program
        guard let compiler = second.streaming, decoder.rows == nil, decoder.image == nil,
            decoder.inputs.count == 1, decoder.inputs[0].indexType == nil
        else { throw AdaptiveError("decoder requires one dynamic, floating-point, append-safe feature input") }
        switch connection {
        case .prefix:
            try require(first.summary.outputWidth == decoder.inputWidth, "encoder and prefix widths differ")
        case .crossAttention(let g, _):
            let packed = try product([2, g.kvWidth])
            try require(
                first.summary.outputWidth == packed && g.queryWidth == decoder.inputWidth,
                "invalid encoder KV or decoder query width")
        }
        let menu = StagePair.menu(encoder: first.graph, decoder: compiler, connection: connection)
        let link = try Evidence.digest(Evidence.data(connection))
        let signature = try Evidence.data(provenance + [first.identity.model, second.identity.model, link])
        identity = try PlanIdentity(
            model: Evidence.digest(signature),
            revision: "encoder-decoder-1/" + first.identity.revision + "/" + second.identity.revision,
            routes: menu.map(\.route), hardware: first.identity.hardware)
        pairs = Dictionary(uniqueKeysWithValues: menu.map { ($0.route.id, $0) })
        graphExecutions = Dictionary(uniqueKeysWithValues: menu.map { ($0.route.id, $0.execution) })
        self.encoder = first
        self.decoder = second
        self.connection = connection
        stream = compiler
    }

    struct Shape: Sendable {
        let source, prompt: Int
        let encoding, sequence: RequestClass
        var capacity: Int { sequence.shape[0] + sequence.expectedSteps }
    }

    /// Both dimensions must be positive in persisted plans. Store the
    /// source length and the actual initial state cursor. Their difference
    /// recovers an optional external prompt on a prefix connection.
    func requestClass(sourceRows s: Int, promptRows p: Int, steps: Int) throws -> RequestClass {
        guard s > 0, p >= 0, p <= Int.max - s else { throw AdmissionFailure.unavailable }
        let count = connection == .prefix ? s + p : p
        let key = RequestClass(Self.entry, shape: [s, count], expectedSteps: steps)
        _ = try shape(key)
        return key
    }

    func shape(_ key: RequestClass) throws -> Shape {
        guard key.phase == Self.entry || key.phase == Self.openEntry,
            key.shape.count == 2, key.expectedSteps >= 0,
            let bound = decoder.summary.maxCollectedRows else { throw AdmissionFailure.unavailable }
        let s = key.shape[0], count = key.shape[1], prefix = connection == .prefix ? s : 0
        // Open plans use zero to denote a separately timed horizon mix.
        // Their runtime contract starts with space for one decode row.
        let steps = key.phase == Self.openEntry ? max(1, key.expectedSteps) : key.expectedSteps
        guard s > 0, s <= encoder.summary.maxRows, encoder.program.rows == nil || encoder.program.rows == s,
            count > 0, count >= prefix, count <= bound,
            steps <= bound - count else { throw AdmissionFailure.unavailable }
        let p = count - prefix
        let sequence = RequestClass(
            StreamCompiler.phase, shape: [count, decoder.program.inputWidth], expectedSteps: steps)
        guard stream.accepts(sequence) else { throw AdmissionFailure.unavailable }
        return Shape(
            source: s, prompt: p,
            encoding: RequestClass("forward", shape: [s, encoder.program.inputWidth]), sequence: sequence)
    }

    private func ports(_ input: FunctionInput) throws -> [String: NDArray] {
        try require(input.entry == Self.entry, "unexpected encoder-decoder entry")
        var tensors = input.tensors
        tensors.removeValue(forKey: "prompt")
        tensors.removeValue(forKey: "continuation")
        if encoder.program.inputs.count == 1, tensors.count == 1, let x = tensors["source"] {
            return [encoder.program.inputs[0].name: x]
        }
        try require(tensors.keys.allSatisfy { $0.hasPrefix("source/") }, "unexpected encoder input")
        return Dictionary(uniqueKeysWithValues: tensors.map { (String($0.key.dropFirst(7)), $0.value) })
    }

    public func classify(_ input: FunctionInput) throws -> RequestClass {
        let s = try encoder.program.checkedRows(ports(input), limit: encoder.summary.maxRows)
        let p = try input.tensors["prompt"].map { try decoder.program.checkedRows($0, limit: stream.maxRows) } ?? 0
        let n = try input.tensors["continuation"].map {
            try decoder.program.checkedRows($0, limit: stream.maxRows)
        } ?? 0
        return try requestClass(sourceRows: s, promptRows: p, steps: n)
    }

    struct Inputs: Sendable {
        let source: Matrix
        let prompt, continuation: Matrix?
    }

    func inputs(_ input: FunctionInput, key: RequestClass) throws -> Inputs {
        let closed = RequestClass(Self.entry, shape: key.shape, expectedSteps: key.expectedSteps)
        guard try classify(input) == closed else { throw AdaptiveError("wrong encoder-decoder specialization") }
        return try Inputs(
            source: encoder.program.matrix(ports(input), limit: key.shape[0]),
            prompt: input.tensors["prompt"].map { try decoder.program.matrix($0, limit: key.shape[1]) },
            continuation: input.tensors["continuation"].map {
                try decoder.program.matrix($0, limit: key.expectedSteps)
            })
    }

    func equivalent(_ output: [String: NDArray], _ reference: [String: NDArray]) throws -> Bool {
        try decoder.equivalent(output, reference)
    }

    public func available(for request: RequestClass) async -> Set<String> {
        guard let shape = try? shape(request) else { return [] }
        let encoders = await encoder.available(for: shape.encoding)
        let decoders = stream.available(shape.sequence, capacity: shape.capacity, interactive: false)
        let available = stream.budget.remaining
        return Set(pairs.compactMap { id, pair in
            guard encoders.contains(pair.encoder), decoders.contains(pair.decoder),
                let size = try? storage(shape, pair: pair), size <= available else { return nil }
            return id
        })
    }

    public func residentRoutes(for request: RequestClass) async -> Set<String> {
        guard let shape = try? shape(request) else { return [] }
        let encoders = await encoder.residentRoutes(for: shape.encoding)
        let decoders = await stream.resident(shape.sequence)
        let kernelReady = stream.metal.map { MetalCrossAttention.isReady($0) } ?? false
        return Set(pairs.compactMap { id, pair in
            guard encoders.contains(pair.encoder), decoders.contains(pair.decoder),
                pair.attention != .metal || kernelReady else { return nil }
            return id
        })
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        _ = try await bind(request, route: route, resources: resources)
    }

    public func execute(_ input: FunctionInput, route: String) async throws -> [String: NDArray] {
        let binding = try await bind(classify(input), route: route, resources: .current())
        return try await binding.run(input)
    }
}

extension EncoderDecoder {
    /// Output-only qualification could hide an incorrect encoder behind
    /// normalization or a lossy decoder. Check each distinct implementation
    /// once per example, independently of how many decoder paths consume it.
    func screenEncoders(_ inputs: [FunctionInput]) async throws -> [String: String] {
        guard let example = inputs.first else { throw AdaptiveError("empty encoder check") }
        let key = try classify(example)
        let request = try shape(key).encoding
        let admitted = await available(for: key)
        let groups = Dictionary(grouping: pairs.values.filter { admitted.contains($0.route.id) }, by: \.encoder)
        let reference = try await encoder.graph.bind(request, route: encoder.baseline, resources: .current())
        var failed = [String: String]()
        for input in inputs {
            try Task.checkCancellation()
            guard try classify(input) == key else { throw AdaptiveError("mixed encoder check shapes") }
            let source = try encoder.program.matrix(ports(input), limit: key.shape[0])
            let truth = try await reference.run(source).tensor
            for name in groups.keys.sorted() where name != encoder.baseline && failed[name] == nil {
                do {
                    let bound = try await encoder.graph.bind(request, route: name, resources: .current())
                    let result = try await bound.run(source).tensor
                    if try result.worstRowError(to: truth) >= 0.005 {
                        failed[name] = "encoder feature row disagrees with host"
                    }
                } catch is CancellationError { throw CancellationError() }
                catch {
                    try Task.checkCancellation()
                    failed[name] = "encoder preparation or execution failed"
                }
            }
        }
        var issues = [String: String]()
        for (name, reason) in failed {
            for pair in groups[name] ?? [] { issues[pair.route.id] = reason }
        }
        return issues
    }
}
