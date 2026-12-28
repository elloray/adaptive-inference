import Foundation
import Metal

/// Model-scoped, immutable, and independent of both token count and the
/// destination of the dense branch. Tied matrices occupy one bank slice.
struct MetalExperts: Sendable {
    private let bank, descriptors: MetalAllocation
    private let pipelines: [ExpertKernel: any MTLComputePipelineState]
    private let geometry: MixtureOfExperts.Geometry
    private let count, k: Int

    init(layer: ExpertPlan.Layer, weights: [String: Matrix], metal: MetalExecutor) throws {
        let definition = layer.definition
        geometry = layer.geometry
        count = definition.routed.count
        k = definition.topK
        let capacity = layer.geometry.packedElements
        let storage = try metal.buffer(product([capacity, 4]))
        var offsets = [String: UInt32]()
        var cursor = 0
        func insert(_ name: String) throws -> UInt32 {
            if let offset = offsets[name] { return offset }
            guard let w = weights[name], w.elements.count <= capacity - cursor,
                let offset = UInt32(exactly: cursor) else { throw AdaptiveError("expert bank overflow") }
            _ = w.elements.withUnsafeBytes { memcpy(storage.contents() + cursor * 4, $0.baseAddress!, $0.count) }
            cursor += w.elements.count
            offsets[name] = offset
            return offset
        }
        // The router starts at zero. Expert records match the five uints in
        // ExpertKernels exactly, with no Swift struct alignment assumptions.
        _ = try insert(definition.router)
        var records = [UInt32]()
        for expert in definition.routed {
            try Task.checkCancellation()
            guard let up = weights[expert.up] else { throw AdaptiveError("missing expert") }
            records.append(try insert(expert.up))
            records.append(try expert.gate.map(insert) ?? UInt32.max)
            records.append(try expert.down.map(insert) ?? UInt32.max)
            records.append(expert.down == nil ? 0 : UInt32(up.rows))
            switch expert.activation ?? .silu {
            case .silu: records.append(0)
            case .relu: records.append(1)
            case .geluTanh: records.append(2)
            }
        }
        try require(cursor == capacity, "expert bank size changed")
        bank = MetalAllocation(storage)
        descriptors = try MetalAllocation(metal.copy(records))
        pipelines = try metal.sequencePipelines(ExpertKernel.allCases, source: ExpertKernel.source)
    }

    /// The work object is local to one invocation. A committed buffer retains
    /// its resources. No wait is performed by encode or commit.
    struct Work {
        let command: any MTLCommandBuffer
        let invalid, ids: any MTLBuffer
        let result: ResidentTensor

        func wait() throws {
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw command.error ?? AdaptiveError("Metal expert dispatch failed")
            }
            try require(invalid.contents().load(as: UInt32.self) == 0, "non-finite expert result")
        }

        /// Only used on generated inputs, outside measured windows.
        func verify(_ choices: [[ExpertRouting.Choice]]) throws {
            let actual = ids.contents().assumingMemoryBound(to: UInt32.self)
            var cursor = 0
            for row in choices {
                for item in row {
                    guard actual[cursor] == UInt32(item.id) else { throw ExpertCheckFailure.routing }
                    cursor += 1
                }
            }
        }
    }

    private func dispatch(
        _ op: ExpertKernel, command: any MTLCommandBuffer, rows: Int, order: ResidentTensor.Order,
        grid: Int, buffers: [any MTLBuffer]
    ) throws {
        guard let pipeline = pipelines[op], let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("missing expert pipeline or encoder")
        }
        defer { encoder.endEncoding() }
        let lanes = pipeline.threadExecutionWidth
        try require(lanes > 0 && lanes <= pipeline.maxTotalThreadsPerThreadgroup, "unsupported SIMD width")
        let shape: [UInt32] = [
            UInt32(rows), UInt32(geometry.input), UInt32(geometry.output), UInt32(count),
            UInt32(k), UInt32(geometry.maxHidden), order == .channels ? 1 : 0, UInt32(lanes),
        ]
        encoder.setComputePipelineState(pipeline)
        shape.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i + 1) }
        let size = MTLSize(width: grid, height: 1, depth: 1)
        let group = MTLSize(width: lanes, height: 1, depth: 1)
        if op == .expand || op == .reduce {
            encoder.dispatchThreadgroups(size, threadsPerThreadgroup: group)
        } else {
            encoder.dispatchThreads(size, threadsPerThreadgroup: group)
        }
    }

    /// In the GPU control the dense result is ready at encode time, so the
    /// join can be appended to the same command buffer.
    func encode(_ x: ResidentTensor, dense: ResidentTensor?, metal: MetalExecutor) throws -> Work {
        let rows = x.rows
        try require(x.columns == geometry.input, "invalid expert activations")
        let logits = try metal.buffer(product([rows, count, 4]))
        let slots = try product([rows, k])
        let ids = try metal.buffer(product([slots, 4]))
        let mass = try metal.buffer(product([slots, 4]))
        let hidden = try metal.buffer(product([slots, max(1, geometry.maxHidden), 4]))
        let y = try ResidentTensor(rows: rows, columns: geometry.output, order: .rows, metal: metal)
        let invalid = try metal.copy([UInt32(0)])
        let command = try metal.commandBuffer()
        func encode(_ op: ExpertKernel, _ n: Int, _ buffers: [any MTLBuffer]) throws {
            try dispatch(op, command: command, rows: rows, order: x.order, grid: n, buffers: [invalid] + buffers)
        }
        try encode(.logits, rows * count, [x.buffer, bank.buffer, logits])
        try encode(.select, rows, [logits, ids, mass])
        if geometry.maxHidden > 0 {
            try encode(.expand, slots * geometry.maxHidden, [x.buffer, bank.buffer, descriptors.buffer, ids, hidden])
        }
        try encode(
            .reduce, rows * geometry.output, [x.buffer, bank.buffer, descriptors.buffer, ids, mass, hidden, y.buffer])
        let work = Work(command: command, invalid: invalid, ids: ids, result: y)
        if let dense { try encodeJoin(dense, into: work, command: command) }
        return work
    }

    private func encodeJoin(
        _ dense: ResidentTensor, into work: Work, command: any MTLCommandBuffer
    ) throws {
        let y = work.result
        try require(dense.rows == y.rows && dense.columns == y.columns && dense.buffer !== y.buffer,
                    "invalid expert join")
        try dispatch(
            .join, command: command, rows: y.rows, order: dense.order, grid: y.rows * y.columns,
            buffers: [work.invalid, dense.buffer, y.buffer])
    }

    func join(_ dense: ResidentTensor, into work: Work, metal: MetalExecutor) throws {
        let command = try metal.commandBuffer()
        try encodeJoin(dense, into: work, command: command)
        try metal.finish(command)
        try require(work.invalid.contents().load(as: UInt32.self) == 0, "non-finite shared expert sum")
    }
}
