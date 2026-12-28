import CoreAI
import Foundation
import Metal

extension EncoderDecoder {
    struct Budget: Sendable {
        let sourceBytes, retained, scratch: Int
    }

    func storage(_ shape: Shape, pair: StagePair) throws -> Int {
        let state = try stream.schema.bytes(capacity: shape.capacity, storage: pair.storage)
        let bank = try connection == .prefix ? 0 : product([shape.source, encoder.summary.outputWidth, 4])
        guard bank <= Int.max - state else { throw AdmissionFailure.insufficientMemory }
        return state + bank
    }

    /// The two stages share an admission envelope. Charge the encoder
    /// working set, one retained bank, the bridge workspace and decoder
    /// storage before either executable is submitted to the user's data.
    func budget(
        _ shape: Shape, pair: StagePair, resources: Resources, encoderBytes: Int? = nil
    ) throws -> Budget {
        guard try storage(shape, pair: pair) <= stream.budget.remaining else {
            throw AdmissionFailure.insufficientMemory
        }
        let source = try product([shape.source, encoder.summary.outputWidth, 4])
        let first = try encoderBytes ?? encoder.graph.stageBytes(shape.encoding, route: pair.encoder)
        var scratch = first
        func add(_ bytes: Int) throws {
            guard bytes >= 0, scratch >= 0, scratch <= resources.available,
                bytes <= resources.available - scratch else { throw AdmissionFailure.insufficientMemory }
            scratch += bytes
        }
        let retained = connection == .prefix ? 0 : source
        try add(retained)
        // The collected result and its public NDArray may overlap.
        try add(product([shape.capacity, decoder.summary.outputWidth, 4]))
        if connection != .prefix {
            let query = try product([shape.sequence.shape[0], decoder.program.inputWidth, 4])
            try add(query)
            try add(query)
            if pair.attention == .accelerate {
                try add(source)
                try add(product([min(32, shape.prompt), shape.source, 4]))
            } else {
                guard let metal = stream.metal, max(source, query) <= metal.device.maxBufferLength else {
                    throw AdmissionFailure.insufficientMemory
                }
            }
        } else if shape.prompt > 0 || shape.source > stream.chunkRows {
            try add(source)
        }
        return Budget(sourceBytes: source, retained: retained, scratch: scratch)
    }

    func prepare(_ key: RequestClass, route: String, resources: Resources) async throws -> EncoderDecoderBinding {
        let shape = try shape(key)
        guard let pair = pairs[route] else { throw AdmissionFailure.unavailable }
        let room = try budget(shape, pair: pair, resources: resources)
        let open = key.phase == Self.openEntry
        let sequence = open ? RequestClass(StreamCompiler.openPhase, shape: shape.sequence.shape) : shape.sequence
        let decoder = try await stream.bind(
            sequence, route: pair.decoder, capacity: shape.capacity, resources: resources,
            interface: open ? .session : .closed, outputScratch: room.scratch,
            continuingTo: open ? self.decoder.summary.maxCollectedRows : nil)
        let encoder = try await self.encoder.graph.bindStage(
            shape.encoding, route: pair.encoder, resources: resources)
        let kernel: MetalCrossAttention?
        let start = ContinuousClock.now
        if pair.attention == .metal {
            guard let metal = stream.metal else { throw AdmissionFailure.unavailable }
            do { kernel = try MetalCrossAttention(metal) }
            catch {
                try Task.checkCancellation()
                let source = error as NSError
                throw AdmissionFailure.specialization(domain: source.domain, code: source.code)
            }
        } else { kernel = nil }
        let setup = encoder.setupMS + decoder.setupMS + (kernel == nil ? 0 : milliseconds(.now - start))
        try Task.checkCancellation()
        return EncoderDecoderBinding(
            pair: pair, shape: shape, connection: connection, encoding: encoder, decoding: decoder,
            kernel: kernel, retained: room.retained, setupMS: setup)
    }

    public func bind(_ request: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<FunctionInput, [String: NDArray]>
    {
        guard request.phase == Self.entry else { throw AdmissionFailure.unavailable }
        let bound = try await prepare(request, route: route, resources: resources)
        return BoundRoute(reportingSetupMS: bound.setupMS) { input in
            let values = try self.inputs(input, key: request)
            let result = try await bound.run(values)
            return ([self.decoder.summary.output: try self.decoder.program.array(result.output)], result.traffic)
        }
    }

    /// Qualification uses the full causal graph with no incremental writes.
    /// All projected queries attend to the same immutable encoder memory.
    func control(_ key: RequestClass, resources: Resources) async throws
        -> BoundRoute<Inputs, (features: Matrix, output: Matrix)>
    {
        let shape = try shape(key)
        let full = RequestClass("forward", shape: [shape.capacity, decoder.program.inputWidth])
        // The independent full-graph control can need more space than
        // incremental inference. Admission must cover its own workspaces.
        var remaining = resources.available
        func charge(_ bytes: Int) throws {
            guard bytes >= 0, bytes <= remaining else { throw AdmissionFailure.insufficientMemory }
            remaining -= bytes
        }
        try charge(encoder.graph.stageBytes(shape.encoding, route: encoder.baseline))
        try charge(decoder.graph.stageBytes(full, route: decoder.baseline))
        let bankBytes = try connection == .prefix ? 0 : product([shape.source, encoder.summary.outputWidth, 4])
        if bankBytes > 0 {
            try charge(bankBytes)
            try charge(product([min(32, shape.capacity), shape.source, 4]))
            try charge(product([shape.capacity, decoder.program.inputWidth, 4, 2]))
        }
        let first = try await encoder.graph.bind(shape.encoding, route: encoder.baseline, resources: resources)
        let last = try await decoder.graph.bind(full, route: decoder.baseline, resources: resources)
        return BoundRoute { input in
            let lease = try bankBytes == 0 ? nil : self.stream.budget.reserve(bankBytes)
            defer { withExtendedLifetime(lease) {} }
            let features = try await first.run(input.source).tensor
            let x: Matrix
            switch self.connection {
            case .prefix:
                x = try features.followed(by: input.prompt).followed(by: input.continuation)
            case .crossAttention(let g, let residual):
                guard let prompt = input.prompt else { throw AdaptiveError("missing cross-attention prompt") }
                let queries = try prompt.followed(by: input.continuation)
                let bank = try CrossAttentionMemory(packed: features, attention: g)
                let context = try bank.evaluate(queries, strategy: .init(heads: .individual, tile: 32))
                x = try residual ? context.combine(queries, +) : context
            }
            return (features, try await last.run(x).tensor)
        }
    }

    public func bindReference(_ request: RequestClass, resources: Resources) async throws
        -> BoundRoute<FunctionInput, [String: NDArray]>
    {
        guard request.phase == Self.entry else { throw AdmissionFailure.unavailable }
        let reference = try await control(request, resources: resources)
        return BoundRoute { input in
            let expected = try await reference.run(self.inputs(input, key: request))
            return [self.decoder.summary.output: try self.decoder.program.array(expected.output)]
        }
    }
}
