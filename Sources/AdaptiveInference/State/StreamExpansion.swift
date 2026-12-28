import Foundation
import Metal

extension GraphStateSchema {
    /// Page rounding and window caps make storage a monotone staircase.
    /// Both initial admission and later growth follow this same byte curve.
    func fittingCapacity(
        minimum: Int, preferred: Int, limit: Int, storage: Storage, budget: Int
    ) throws -> (rows: Int, bytes: Int) {
        guard minimum > 0, minimum <= preferred, preferred <= limit else { throw AdmissionFailure.unavailable }
        func fits(_ rows: Int) -> Bool {
            guard let size = try? bytes(capacity: rows, storage: storage) else { return false }
            return size <= budget
        }
        var lower = minimum, upper = preferred
        if fits(upper) {
            lower = upper
        } else {
            guard fits(lower) else { throw AdmissionFailure.insufficientMemory }
            while lower < upper {
                let middle = lower + (upper - lower + 1) / 2
                if fits(middle) { lower = middle } else { upper = middle - 1 }
            }
        }
        let size = try bytes(capacity: lower, storage: storage)
        if lower < limit && (try? bytes(capacity: limit, storage: storage)) == size { lower = limit }
        return (lower, size)
    }
}

/// A capacity change on the *same* owner at a completed decode boundary.
/// If a ring has wrapped then it already spans its whole window and must
/// not move. Every buffer that grows still holds the prefix in linear order.
struct StreamExpansion: Sendable {
    struct Move: Sendable {
        let slot: GraphStateSchema.Slot
        let planes: Int
        let oldStride: Int
        let newStride: Int
    }
    let capacity: Int
    let bytes: Int
    let temporaryBytes: Int
    let moves: [Move]

    init(
        schema: GraphStateSchema, storage: GraphStateSchema.Storage, current: Int,
        limit: Int, reserved: Int, available: Int
    ) throws {
        guard current > 0, current < limit, reserved >= 0 else {
            throw AdaptiveError("session capacity exhausted")
        }
        var pending = [(slot: GraphStateSchema.Slot, planes: Int, bound: Int, stride: Int)]()
        var overlap = 0
        if storage == .privateMetal {
            for slot in schema.slots {
                let bound: Int, planes: Int
                switch slot.kind {
                case .keyValue:
                    bound = min(limit, slot.window ?? limit)
                    planes = 2
                case .convolutionHistory:
                    bound = min(limit, slot.historyRows)
                    planes = 1
                case .position, .runningSum, .recurrent: continue
                }
                if bound <= current { continue }
                let stride = try product([current, slot.channels, MemoryLayout<Float>.stride])
                guard stride <= (reserved - overlap) / planes else { throw AdaptiveError("inconsistent growth layout") }
                overlap += stride * planes
                pending.append((slot, planes, bound, stride))
            }
        }
        guard available >= overlap else { throw AdmissionFailure.insufficientMemory }
        // Double under ordinary conditions and admit a shorter increase
        // when other streams also need the pool.
        let allowed = reserved + min(Int.max - reserved, available - overlap)
        let chosen = try schema.fittingCapacity(
            minimum: current + 1, preferred: current + min(limit - current, current),
            limit: limit, storage: storage, budget: allowed)
        try require(chosen.bytes >= reserved, "state size declined during growth")
        capacity = chosen.rows
        bytes = chosen.bytes
        temporaryBytes = overlap
        moves = try pending.map { item in
            let stride = try product([min(item.bound, chosen.rows), item.slot.channels, MemoryLayout<Float>.stride])
            return Move(slot: item.slot, planes: item.planes, oldStride: item.stride, newStride: stride)
        }
    }

    /// The original buffers stay readable if any allocation, encoding or
    /// completion fails. No private buffer is mapped or staged through a CPU.
    func resized(
        _ original: [String: MetalAllocation], using kernels: MetalSequence
    ) throws -> [String: MetalAllocation] {
        guard !moves.isEmpty else { return original }
        var result = original
        var transfers = [(Move, any MTLBuffer, any MTLBuffer)]()
        for move in moves {
            try Task.checkCancellation()
            guard let old = original[move.slot.node]?.buffer, old.length / move.planes >= move.oldStride,
                let new = try kernels.allocate(move.slot, capacity: capacity),
                new.length / move.planes >= move.newStride, move.newStride > move.oldStride
            else { throw AdaptiveError("invalid private state growth") }
            transfers.append((move, old, new))
            result[move.slot.node] = MetalAllocation(new)
        }
        let command = try kernels.metal.commandBuffer()
        guard let blit = command.makeBlitCommandEncoder() else { throw AdmissionFailure.unavailable }
        for (move, old, new) in transfers {
            for plane in 0..<move.planes {
                blit.copy(
                    from: old, sourceOffset: plane * move.oldStride, to: new,
                    destinationOffset: plane * move.newStride, size: move.oldStride)
            }
        }
        blit.endEncoding()
        try kernels.metal.finish(command)
        try Task.checkCancellation()
        return result
    }
}
