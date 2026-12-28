import Foundation

struct EncoderDecoderBinding: Sendable {
    let pair: StagePair
    let shape: EncoderDecoder.Shape
    let connection: EncoderDecoder.Connection
    let encoding: BoundRoute<Matrix, TensorGraph.Completed>
    let decoding: StreamBinding
    let kernel: MetalCrossAttention?
    let retained: Int
    let setupMS: Double

    /// Scope the encoder's temporary output to prefill. The only possible
    /// escape is the retained read-only bank or a generated diagnostic copy.
    func start(_ inputs: EncoderDecoder.Inputs, inspecting: Bool = false) async throws
        -> (state: EncoderDecoderState, prefill: Matrix, features: Matrix?)
    {
        try Task.checkCancellation()
        let begin = ContinuousClock.now
        let lease = try retained == 0 ? nil : decoding.budget.reserve(retained)
        var decoder = try decoding.makeState()
        let encodingStart = ContinuousClock.now
        let product = try await encoding.run(inputs.source)
        let encoded = ContinuousClock.now
        try Task.checkCancellation()
        var traffic = product.residency
        let source = product.activation
        var control = TensorResidency()
        let features = try inspecting ? source.materialize(&control) : nil
        let transferStart = ContinuousClock.now
        let memory: EncoderMemory?
        let prefix: StageActivation?
        let edge: StageEntrance?
        switch connection {
        case .prefix:
            memory = nil
            if inputs.prompt == nil && source.rows <= decoding.chunkRows {
                prefix = source
                edge = nil
            } else {
                // Appending external rows or spanning multiple specializations
                // requires a host view. Never read back one copy per tile.
                let first = try source.materialize(&traffic)
                prefix = .host(try first.followed(by: inputs.prompt))
                edge = .init(source.backend == .accelerate ? .host : .readback, on: .accelerate, ms: 0)
            }
        case .crossAttention(let g, let residual):
            guard let lease else { throw AdaptiveError("unreserved encoder memory") }
            let bank = try EncoderMemory(
                source, geometry: g, residual: residual, kernel: kernel, reservation: lease, traffic: &traffic)
            memory = bank
            edge = bank.entrance
            prefix = nil
        }
        let ready = ContinuousClock.now
        let prompt: StageActivation
        if let memory, let query = inputs.prompt {
            let context = try memory.read(query, traffic: &traffic)
            prompt = context.rows > decoding.chunkRows ? .host(try context.materialize(&traffic)) : context
        } else if let prefix {
            prompt = prefix
        } else { throw AdaptiveError("missing decoder queries") }
        let first = try await decoder.append(activation: prompt)
        guard let entry = edge ?? decoder.entrance else { throw AdaptiveError("missing encoder handoff") }
        let deferred = edge == nil ? entry.ms : 0
        let activity = EncoderDecoderActivity(
            encoder: pair.encoder, decoder: pair.decoder, producer: source.backend, consumer: entry.consumer,
            stateOwner: pair.storage == .privateMetal ? .metal : .accelerate, handoff: entry.mode,
            sourceRows: source.rows, prefillRows: decoding.promptRows,
            sourceBytes: source.rows * source.columns * 4, retainedBytes: retained, stateBytes: decoding.bytes,
            encoderMS: milliseconds(encoded - encodingStart), handoffMS: milliseconds(ready - transferStart) + deferred,
            prefillMS: milliseconds(encodingStart - begin) + max(0, milliseconds(.now - ready) - deferred))
        return (EncoderDecoderState(decoder: decoder, memory: memory, traffic: traffic, activity: activity), first, features)
    }

    func run(_ inputs: EncoderDecoder.Inputs, inspecting: Bool = false) async throws
        -> (output: Matrix, traffic: TensorResidency, features: Matrix?)
    {
        let first = try await start(inputs, inspecting: inspecting)
        var state = first.state
        guard let next = inputs.continuation else { return (first.prefill, state.residency, first.features) }
        let width = first.prefill.columns
        var elements = first.prefill.elements
        elements.reserveCapacity(try product([shape.capacity, width]))
        for row in 0..<next.rows {
            try Task.checkCancellation()
            let y = try await state.append(next.taking(row..<(row + 1)))
            elements.append(contentsOf: y.elements)
        }
        return (try Matrix(rows: shape.capacity, columns: width, elements), state.residency, first.features)
    }
}

/// Single writer, private to the request or interactive session. No
/// per-token routing can accidentally re-run the source or switch KV owners.
struct EncoderDecoderState: Sendable {
    var decoder: StreamState
    let memory: EncoderMemory?
    var traffic: TensorResidency
    var activity: EncoderDecoderActivity

    var residency: TensorResidency {
        var result = traffic
        result.record(decoder.traffic)
        result.encoderDecoder = activity
        return result
    }

    mutating func append(_ row: Matrix) async throws -> Matrix {
        guard row.rows == 1, row.columns == decoder.binding.program.inputWidth,
            decoder.valid, decoder.position < decoder.capacity else { throw AdaptiveError("invalid decoder step") }
        try Task.checkCancellation()
        let start = ContinuousClock.now
        let input = try memory?.read(row, traffic: &traffic) ?? .host(row)
        let output = try await decoder.append(activation: input)
        activity.decodeMS += milliseconds(.now - start)
        activity.steps += 1
        return output
    }
}
