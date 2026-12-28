import Foundation

/// Transfer only the shared, batch-one FP32 ring ABI. Position is an
/// absolute cursor. A wrapped destination must use the same physical span.
struct KVTransfer: Sendable {
    struct Plane: Sendable {
        let name: String
        let offset, bytes, stride: Int
    }
    let planes: [Plane]
    let bytes: Int

    static func supports(_ schema: GraphStateSchema) -> Bool {
        schema.cacheCount > 0 && schema.slots.allSatisfy { $0.kind == .position || $0.kind == .keyValue }
    }

    init(schema: GraphStateSchema, position: Int, capacity: Int) throws {
        guard Self.supports(schema), position > 0, position <= capacity else {
            throw AdmissionFailure.unavailable
        }
        var result = [Plane]()
        var offset = 0
        for slot in schema.slots where slot.kind == .keyValue {
            let span = min(slot.window ?? capacity, capacity)
            let stride = try product([span, slot.channels, 4])
            let size = try product([min(position, span), slot.channels, 4])
            guard size <= (Int.max - offset) / 2 else { throw AdmissionFailure.insufficientMemory }
            result.append(Plane(name: slot.node, offset: offset, bytes: size, stride: stride))
            offset += size * 2
        }
        bytes = offset
        planes = result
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
