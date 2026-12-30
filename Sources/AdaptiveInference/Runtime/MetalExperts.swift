import Foundation
import Metal

/// Model-scoped, immutable, and independent of both token count and the
/// destination of the dense branch. Tied matrices occupy one bank slice.
struct MetalExperts: Sendable {
    enum ExecutionStrategy: Sendable {
        case automatic
        case unclustered
        case clustered
    }

    private let bank, descriptors: MetalAllocation
    private let pipelines: [ExpertKernel: any MTLComputePipelineState]
    private let geometry: MixtureOfExperts.Geometry
    private let count, k: Int
    private let bankBytes: Int
    private let expertWeightElements: [Int]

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
        var weightElems = [Int]()
        weightElems.reserveCapacity(definition.routed.count)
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
            if expert.down == nil {
                weightElems.append(geometry.output * geometry.input)
            } else if expert.gate == nil {
                weightElems.append(up.rows * geometry.input + geometry.output * up.rows)
            } else {
                weightElems.append(2 * up.rows * geometry.input + geometry.output * up.rows)
            }
        }
        try require(cursor == capacity, "expert bank size changed")
        bank = MetalAllocation(storage)
        descriptors = try MetalAllocation(metal.copy(records))
        pipelines = try metal.sequencePipelines(ExpertKernel.allCases, source: ExpertKernel.source)
        bankBytes = capacity * MemoryLayout<Float>.stride
        expertWeightElements = weightElems
    }

    /// The work object is local to one invocation. A committed buffer retains
    /// its resources. No wait is performed by encode or commit.
    struct Work {
        let command: any MTLCommandBuffer
        let invalid, ids: any MTLBuffer
        let invalidPool: PooledMetalBuffer
        let pooledScratch: [PooledMetalBuffer]
        let uniqueMeta: (any MTLBuffer)?
        let rows, k: Int
        let expertWeightElements: [Int]
        let result: ResidentTensor

        func wait() throws {
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw command.error ?? AdaptiveError("Metal expert dispatch failed")
            }
            try require(invalid.contents().load(as: UInt32.self) == 0, "non-finite expert result")
        }

        /// Returns privacy-preserving aggregate counts after `wait()`. Never
        /// exposes which expert IDs were selected.
        func telemetry() -> (uniqueExperts: Int, logicalRoutedWeightBytes: Int) {
            if let uniqueMeta {
                let meta = uniqueMeta.contents().assumingMemoryBound(to: UInt64.self)
                return (Int(meta[0]), Int(meta[1]) * MemoryLayout<Float>.stride)
            }
            let actual = ids.contents().assumingMemoryBound(to: UInt32.self)
            var seen = Set<Int>()
            let slots = rows * k
            seen.reserveCapacity(min(slots, expertWeightElements.count))
            var weightElements = 0
            for i in 0..<slots {
                let id = Int(actual[i])
                if seen.insert(id).inserted, id >= 0 && id < expertWeightElements.count {
                    weightElements += expertWeightElements[id]
                }
            }
            return (seen.count, weightElements * MemoryLayout<Float>.stride)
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

    private func makeShape(rows: Int, order: ResidentTensor.Order, lanes: Int, sg: Int) -> [UInt32] {
        [
            UInt32(rows), UInt32(geometry.input), UInt32(geometry.output), UInt32(count),
            UInt32(k), UInt32(geometry.maxHidden), order == .channels ? 1 : 0, UInt32(lanes),
            UInt32(sg), 0, 0, 0,
        ]
    }

    private func simdGroups(for pipeline: any MTLComputePipelineState) throws -> (lanes: Int, sg: Int) {
        let lanes = pipeline.threadExecutionWidth
        try require(lanes > 0 && lanes <= pipeline.maxTotalThreadsPerThreadgroup, "unsupported SIMD width")
        let sg = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / lanes))
        return (lanes, sg)
    }

    private func encodeOp(
        _ op: ExpertKernel, on encoder: any MTLComputeCommandEncoder, rows: Int, order: ResidentTensor.Order,
        grid: Int, buffers: [any MTLBuffer]
    ) throws {
        guard let pipeline = pipelines[op] else { throw AdaptiveError("missing expert pipeline \(op.rawValue)") }
        let (lanes, sg) = try simdGroups(for: pipeline)
        let shape = makeShape(rows: rows, order: order, lanes: lanes, sg: sg)
        encoder.setComputePipelineState(pipeline)
        shape.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i + 1) }
        if op == .expand || op == .reduce {
            let tgCount = (grid + sg - 1) / sg
            encoder.dispatchThreadgroups(
                MTLSize(width: tgCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: lanes * sg, height: 1, depth: 1))
        } else {
            encoder.dispatchThreads(
                MTLSize(width: grid, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(lanes * sg, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        }
    }

    private func encodeCluster(
        on encoder: any MTLComputeCommandEncoder, rows: Int, order: ResidentTensor.Order, buffers: [any MTLBuffer]
    ) throws {
        guard let pipeline = pipelines[.cluster], let refExpand = pipelines[.expandGrouped] else {
            throw AdaptiveError("missing expert cluster pipeline")
        }
        let (lanes, _) = try simdGroups(for: pipeline)
        let (_, sg) = try simdGroups(for: refExpand)
        let groupWidth = min(256, pipeline.maxTotalThreadsPerThreadgroup)
        let shape = makeShape(rows: rows, order: order, lanes: lanes, sg: sg)
        encoder.setComputePipelineState(pipeline)
        shape.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i + 1) }
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: groupWidth, height: 1, depth: 1))
    }

    private func encodeIndirect(
        _ op: ExpertKernel, on encoder: any MTLComputeCommandEncoder, rows: Int, order: ResidentTensor.Order,
        indirect: any MTLBuffer, indirectOffset: Int, buffers: [any MTLBuffer]
    ) throws {
        guard let pipeline = pipelines[op] else { throw AdaptiveError("missing expert indirect pipeline \(op.rawValue)") }
        let (lanes, sg) = try simdGroups(for: pipeline)
        let shape = makeShape(rows: rows, order: order, lanes: lanes, sg: sg)
        encoder.setComputePipelineState(pipeline)
        shape.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i + 1) }
        encoder.dispatchThreadgroups(
            indirectBuffer: indirect, indirectBufferOffset: indirectOffset,
            threadsPerThreadgroup: MTLSize(width: lanes * sg, height: 1, depth: 1))
    }

    /// In the GPU control the dense result is ready at encode time, so the
    /// join can be appended to the same command buffer.
    func encode(
        _ x: ResidentTensor, dense: ResidentTensor?, metal: MetalExecutor,
        strategy: ExecutionStrategy = .automatic
    ) throws -> Work {
        let rows = x.rows
        try require(x.columns == geometry.input, "invalid expert activations")
        let logitsPool = try metal.acquirePooledBuffer(bytes: try product([rows, count, 4]))
        let slots = try product([rows, k])
        let idsPool = try metal.acquirePooledBuffer(bytes: try product([slots, 4]))
        let massPool = try metal.acquirePooledBuffer(bytes: try product([slots, 4]))
        let hiddenPool = try metal.acquirePooledBuffer(bytes: try product([slots, max(1, geometry.maxHidden), 4]))
        let invalidPool = try metal.acquirePooledBuffer(bytes: 4)
        invalidPool.buffer.contents().storeBytes(of: UInt32(0), as: UInt32.self)
        var pooledScratch: [PooledMetalBuffer] = [logitsPool, idsPool, massPool, hiddenPool, invalidPool]

        let logits = logitsPool.buffer
        let ids = idsPool.buffer
        let mass = massPool.buffer
        let hidden = hiddenPool.buffer
        let y = try ResidentTensor(rows: rows, columns: geometry.output, order: .rows, metal: metal)
        let invalid = invalidPool.buffer
        let command = try metal.commandBuffer()
        let useClustered: Bool
        switch strategy {
        case .automatic:
            // Measured M4 L2-aware threshold: avoid clustering overhead on tiny L2-resident layers.
            useClustered = rows > 1 && bankBytes >= 8 * 1024 * 1024
        case .unclustered: useClustered = false
        case .clustered: useClustered = true
        }
        var uniqueMeta: (any MTLBuffer)?
        if useClustered {
            let countsPool = try metal.acquirePooledBuffer(bytes: try product([count, 4]))
            let offsetsPool = try metal.acquirePooledBuffer(bytes: try product([count + 1, 4]))
            let cursorPool = try metal.acquirePooledBuffer(bytes: try product([count, 4]))
            let sortedSlotsPool = try metal.acquirePooledBuffer(bytes: try product([slots, 4]))
            let activeExpertsPool = try metal.acquirePooledBuffer(bytes: try product([count, 4]))
            let metaPool = try metal.acquirePooledBuffer(bytes: 16)
            let indirectPool = try metal.acquirePooledBuffer(bytes: MemoryLayout<UInt32>.stride * 6)
            let slotOutPool = try metal.acquirePooledBuffer(bytes: try product([slots, geometry.output, 4]))
            pooledScratch.append(contentsOf: [
                countsPool, offsetsPool, cursorPool, sortedSlotsPool,
                activeExpertsPool, metaPool, indirectPool, slotOutPool,
            ])
            let expertCounts = countsPool.buffer
            let expertOffsets = offsetsPool.buffer
            let writeCursor = cursorPool.buffer
            let sortedSlots = sortedSlotsPool.buffer
            let activeExperts = activeExpertsPool.buffer
            let meta = metaPool.buffer
            let indirectArgs = indirectPool.buffer
            let slotOut = slotOutPool.buffer
            uniqueMeta = meta

            // Encoder 1: logits -> select -> cluster (writes indirect args).
            guard let enc1 = command.makeComputeCommandEncoder() else {
                throw AdaptiveError("missing expert encoder 1")
            }
            try encodeOp(.logits, on: enc1, rows: rows, order: x.order, grid: rows * count, buffers: [invalid, x.buffer, bank.buffer, logits])
            try encodeOp(.select, on: enc1, rows: rows, order: x.order, grid: rows, buffers: [invalid, logits, ids, mass])
            try encodeCluster(
                on: enc1, rows: rows, order: x.order,
                buffers: [
                    descriptors.buffer, ids, expertCounts, expertOffsets, writeCursor,
                    sortedSlots, activeExperts, meta, indirectArgs,
                ])
            enc1.endEncoding()

            // Encoder 2: expandGrouped -> downGrouped -> combine (reads indirect args).
            guard let enc2 = command.makeComputeCommandEncoder() else {
                throw AdaptiveError("missing expert encoder 2")
            }
            if geometry.maxHidden > 0 {
                try encodeIndirect(
                    .expandGrouped, on: enc2, rows: rows, order: x.order,
                    indirect: indirectArgs, indirectOffset: 0,
                    buffers: [
                        invalid, x.buffer, bank.buffer, descriptors.buffer,
                        expertOffsets, sortedSlots, activeExperts, hidden,
                    ])
            }
            try encodeIndirect(
                .downGrouped, on: enc2, rows: rows, order: x.order,
                indirect: indirectArgs, indirectOffset: MemoryLayout<UInt32>.stride * 3,
                buffers: [
                    invalid, x.buffer, bank.buffer, descriptors.buffer,
                    expertOffsets, sortedSlots, activeExperts, hidden, slotOut,
                ])
            try encodeOp(.combine, on: enc2, rows: rows, order: x.order, grid: rows * geometry.output, buffers: [invalid, slotOut, mass, y.buffer])
            enc2.endEncoding()
        } else {
            // Single merged encoder for unclustered: logits -> select -> expand -> reduce.
            guard let enc = command.makeComputeCommandEncoder() else {
                throw AdaptiveError("missing expert encoder")
            }
            try encodeOp(.logits, on: enc, rows: rows, order: x.order, grid: rows * count, buffers: [invalid, x.buffer, bank.buffer, logits])
            try encodeOp(.select, on: enc, rows: rows, order: x.order, grid: rows, buffers: [invalid, logits, ids, mass])
            if geometry.maxHidden > 0 {
                try encodeOp(.expand, on: enc, rows: rows, order: x.order, grid: slots * geometry.maxHidden, buffers: [invalid, x.buffer, bank.buffer, descriptors.buffer, ids, hidden])
            }
            try encodeOp(
                .reduce, on: enc, rows: rows, order: x.order, grid: rows * geometry.output,
                buffers: [invalid, x.buffer, bank.buffer, descriptors.buffer, ids, mass, hidden, y.buffer])
            enc.endEncoding()
        }
        for buf in pooledScratch { buf.markInFlight(on: command) }
        let work = Work(
            command: command, invalid: invalid, ids: ids, invalidPool: invalidPool,
            pooledScratch: pooledScratch, uniqueMeta: uniqueMeta,
            rows: rows, k: k, expertWeightElements: expertWeightElements, result: y)
        if let dense { try encodeJoin(dense, into: work, command: command) }
        return work
    }

    private func encodeJoin(
        _ dense: ResidentTensor, into work: Work, command: any MTLCommandBuffer
    ) throws {
        let y = work.result
        try require(dense.rows == y.rows && dense.columns == y.columns && dense.buffer !== y.buffer,
                    "invalid expert join")
        guard let enc = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("missing expert join encoder")
        }
        try encodeOp(
            .join, on: enc, rows: y.rows, order: dense.order, grid: y.rows * y.columns,
            buffers: [work.invalid, dense.buffer, y.buffer])
        enc.endEncoding()
    }

    func join(_ dense: ResidentTensor, into work: Work, metal: MetalExecutor) throws {
        let command = try metal.commandBuffer()
        work.invalidPool.markInFlight(on: command)
        try encodeJoin(dense, into: work, command: command)
        try metal.finish(command)
        try require(work.invalid.contents().load(as: UInt32.self) == 0, "non-finite shared expert sum")
    }
}
