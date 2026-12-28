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
        bytes = offset
        parts = result
        segments = spans
    }
}

extension StreamCompiler {
    /// The target is prepared in the same compiler, with the same weights,
    /// context horizon and chunk ABI. Never borrow another model's binding.
    func move(
        _ source: StreamState, to route: String, request: RequestClass, resources: Resources
    ) async throws -> StreamState {
        guard request.phase == Self.openPhase, source.valid, source.binding.owner == owner, source.binding.budget === budget,
            source.binding.schema == schema, source.position >= source.binding.promptRows,
            source.position < source.capacity, request.shape.first == source.binding.promptRows,
            let destination = placements[route],
            destination.storage != source.binding.placement.storage
        else { throw AdmissionFailure.unavailable }
        let transfer = try KVTransfer(schema: schema, position: source.position, capacity: source.capacity)
        guard transfer.bytes <= resources.available, transfer.bytes <= budget.remaining else {
            throw AdmissionFailure.insufficientMemory
        }
        let plan = try footprint(
            request, route: route, capacity: source.capacity, resources: resources, interface: .session)
        guard plan.stateBytes <= budget.remaining - transfer.bytes,
            plan.peak <= resources.available - transfer.bytes else { throw AdmissionFailure.insufficientMemory }
        let lease = try budget.reserve(transfer.bytes)
        defer { withExtendedLifetime(lease) {} }
        let target = try await bind(
            request, route: route, capacity: source.capacity, resources: resources,
            continuingTo: source.binding.growthLimit)
        try Task.checkCancellation()
        return try source.transferred(transfer, to: target)
    }
}
