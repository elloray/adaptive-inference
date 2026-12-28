import Foundation

/// A snapshot spans *all* live layers at one completed row. Paged KV and
/// Metal use the same physical ring slots. The CPU convolution suffix is
/// chronological, so its staging view may need two blits across the wrap.
struct KVTransfer: Sendable {
    enum Content: Sendable {
        case kv
        case vector
        case history(rows: Int, columns: Int)
    }

    struct Part: Sendable {
        let name: String
        let content: Content
        let offset, bytes: Int
    }

    struct Segment: Sendable {
        let name: String
        let shared, device, bytes: Int
    }

    // Both planes live in the Metal owner's coordinate system. The
    // length of the packed live prefix never determines the V offset.
    let metalCapacity, position: Int
    let parts: [Part]
    let segments: [Segment]
    let bytes: Int

    static func supports(_ schema: GraphStateSchema) -> Bool {
        schema.slots.contains { $0.kind != .position }
    }

    init(schema: GraphStateSchema, position: Int, capacity: Int) throws {
        guard Self.supports(schema), position > 0, position <= capacity,
            capacity <= (schema.positionLimit ?? Int.max) else { throw AdmissionFailure.unavailable }
        var result = [Part](), spans = [Segment]()
        var offset = 0
        for slot in schema.slots {
            let origin = offset
            func append(_ count: Int, at device: Int = 0) throws {
                guard count > 0, count <= Int.max - offset, device >= 0, count <= Int.max - device else {
                    throw AdmissionFailure.insufficientMemory
                }
                spans.append(Segment(name: slot.node, shared: offset, device: device, bytes: count))
                offset += count
            }
            let content: Content
            let row = try product([slot.channels, MemoryLayout<Float>.stride])
            switch slot.kind {
            case .position: continue
            case .keyValue:
                let span = min(slot.window ?? capacity, capacity)
                let size = try product([min(position, span), row])
                try append(size)
                try append(size, at: product([span, row]))
                content = .kv
            case .runningSum, .recurrent:
                // The recurrent ABI stores hidden followed by cell for LSTM.
                try append(row)
                content = .vector
            case .convolutionHistory:
                let span = min(slot.historyRows, capacity)
                guard span > 0 else { throw AdmissionFailure.unavailable }
                let rows = min(position, span)
                let first = (position - rows) % span
                let head = min(rows, span - first)
                _ = try product([span, row])
                try append(head * row, at: first * row)
                if head < rows { try append((rows - head) * row) }
                content = .history(rows: rows, columns: slot.channels)
            }
            result.append(Part(name: slot.node, content: content, offset: origin, bytes: offset - origin))
        }
        metalCapacity = capacity
        self.position = position
        bytes = offset
        parts = result
        segments = spans
    }
}

extension StreamCompiler {
    /// The target is prepared in the same compiler, with the same weights,
    /// context horizon and chunk ABI. Never borrow another model's binding.
    /// A forecast is a minimum amount of work the migration must cover
    /// without another allocation. A missing forecast only requires one row.
    func move(
        _ source: StreamState, to route: String, request: RequestClass, resources: Resources,
        through forecast: Int? = nil
    ) async throws -> StreamState {
        let limit = source.binding.growthLimit
        guard request.phase == Self.openPhase, accepts(request), source.valid,
            source.binding.owner == owner, source.binding.budget === budget,
            source.binding.schema == schema, source.binding.interface != .closed,
            source.position >= source.binding.promptRows,
            source.position <= source.capacity, source.position < limit,
            request.shape.first == source.binding.promptRows, let destination = placements[route],
            destination.storage != source.binding.placement.storage
        else { throw AdmissionFailure.unavailable }
        let required = forecast ?? (source.position + 1)
        guard required > source.position, required <= limit else { throw AdmissionFailure.unavailable }
        let minimum = max(source.capacity, required)
        let preferred = forecast == nil && source.position == source.capacity
            ? source.capacity + min(limit - source.capacity, source.capacity) : minimum

        // Staging packs valid rows only. Hold it in both budgets before
        // computing the target's headroom, including its command batch.
        let packed = try KVTransfer(schema: schema, position: source.position, capacity: source.capacity)
        guard packed.bytes <= resources.available else { throw AdmissionFailure.insufficientMemory }
        let lease = try budget.reserve(packed.bytes)
        defer { withExtendedLifetime(lease) {} }
        let available = Resources(
            available: resources.available - packed.bytes, pressure: resources.pressure,
            thermal: resources.thermal, load: resources.load, lowPower: resources.lowPower,
            powerSource: resources.powerSource)
        let plan = try footprint(
            request, route: route, capacity: minimum, resources: available,
            interface: source.binding.interface, outputScratch: source.binding.outputScratch)
        let size = try schema.fittingCapacity(
            minimum: minimum, preferred: preferred, limit: limit,
            storage: destination.storage, budget: min(budget.remaining, plan.stateHeadroom))
        let target = try await bind(
            request, route: route, capacity: size.rows, resources: available,
            interface: source.binding.interface, outputScratch: source.binding.outputScratch, continuingTo: limit)
        try Task.checkCancellation()
        // Upload directly into the larger target. On a download the old
        // Metal planes still have their original stride, even at capacity.
        let layout = destination.storage == .privateMetal && size.rows != source.capacity
            ? try KVTransfer(schema: schema, position: source.position, capacity: size.rows) : packed
        guard layout.bytes == packed.bytes else { throw AdmissionFailure.unavailable }
        return try source.transferred(layout, to: target)
    }
}
