import Foundation
import Metal

/// Standalone Q4 (symmetric group quantization via `PackedWeights`) Metal MoE
/// executor for gated SwiGLU/SiLU experts, supporting both token-slot-centric
/// (`.unclustered`) and lossless expert-clustered indirect Grouped GEMM
/// (`.clustered`) paths on the exact same packed weights.
///
/// Both paths share `Metal4MPP`'s branchless `XOR 0x88` `half4` zero-shift Q4
/// dot product (`scaleX = half4(4, 0.25, 4, 0.25)`), FP16 intermediate
/// activations, `sg = 4` simdgroups/TG, merged encoders, and `NR = 2` on
/// `down`/`reduce` for an apples-to-apples M4 bandwidth comparison.
struct QuantizedMetalExperts: Sendable {
    enum ExecutionStrategy: Sendable {
        case automatic
        case unclustered
        case clustered
    }

    struct Result: Sendable {
        let output: Matrix
        let uniqueExperts: Int
        let selections: Int
        let logicalRoutedWeightBytes: Int
        let wallMS: Double
        let gpuMS: Double
        let idsForCheck: [UInt32]?
    }

    let inputWidth: Int
    let outputWidth: Int
    let hiddenWidth: Int
    let expertCount: Int
    let topK: Int
    let groupSize: Int
    let normTopKProb: Bool
    let bytesPerExpert: Int

    let zeroCopyMapped: Bool

    private let routerBuffer: MetalAllocation
    private let qBytesLease: ResidentBufferLease
    private let qBytesOffset: Int
    private let scalesLease: ResidentBufferLease
    private let scalesOffset: Int
    private let descriptors: MetalAllocation
    private let pipelines: [Kernel: any MTLComputePipelineState]

    private enum Kernel: String, CaseIterable, Sendable {
        case f32ToF16 = "adaptive_q4moe_f32_to_f16"
        case logits = "adaptive_q4moe_logits"
        case logitsF16 = "adaptive_q4moe_logits_f16"
        case select = "adaptive_q4moe_select"
        case countUnique = "adaptive_q4moe_count_unique"
        case expand = "adaptive_q4moe_expand"
        case reduce = "adaptive_q4moe_reduce"
        case reduceF16 = "adaptive_q4moe_reduce_f16"
        case cluster = "adaptive_q4moe_cluster"
        case expandGrouped = "adaptive_q4moe_expand_grouped"
        case downGrouped = "adaptive_q4moe_down_grouped"
        case combine = "adaptive_q4moe_combine"
        case combineF16 = "adaptive_q4moe_combine_f16"
        case residualAddF16 = "adaptive_q4moe_residual_add_f16"
        case residualRMSNormF16 = "adaptive_q4moe_residual_rmsnorm_f16"
    }

    /// Reusable GPU scratch for zero-allocation single-command-buffer MoE execution.
    final class GPUScratch: @unchecked Sendable {
        private let metal: MetalExecutor
        let expertCount: Int
        let topK: Int
        let inputWidth: Int
        let outputWidth: Int
        let hiddenWidth: Int
        let layerCount: Int
        private(set) var capacityRows: Int = 0

        private(set) var logitsBuf: any MTLBuffer
        private(set) var idsBuf: any MTLBuffer
        private(set) var massBuf: any MTLBuffer
        private(set) var hiddenHBuf: any MTLBuffer
        private(set) var countsBuf: any MTLBuffer
        private(set) var offsetsBuf: any MTLBuffer
        private(set) var cursorBuf: any MTLBuffer
        private(set) var sortedSlotsBuf: any MTLBuffer
        private(set) var activeExpertsBuf: any MTLBuffer
        private(set) var indirectBuf: any MTLBuffer
        private(set) var slotOutBuf: any MTLBuffer
        let uniqueMetaBuf: any MTLBuffer
        let invalidBuf: any MTLBuffer

        init(
            metal: MetalExecutor,
            layerCount: Int,
            expertCount: Int,
            topK: Int,
            inputWidth: Int,
            outputWidth: Int,
            hiddenWidth: Int,
            initialRows: Int = 16
        ) throws {
            self.metal = metal
            self.layerCount = max(1, layerCount)
            self.expertCount = expertCount
            self.topK = topK
            self.inputWidth = inputWidth
            self.outputWidth = outputWidth
            self.hiddenWidth = hiddenWidth

            func makeBuf(_ bytes: Int) throws -> any MTLBuffer {
                guard let b = metal.device.makeBuffer(length: max(16, bytes), options: .storageModeShared) else {
                    throw AdmissionFailure.insufficientMemory
                }
                return b
            }
            let rows = max(1, initialRows)
            let slots = try product([rows, topK])
            self.capacityRows = rows
            self.logitsBuf = try makeBuf(try product([rows, expertCount, 4]))
            self.idsBuf = try makeBuf(try product([slots, 4]))
            self.massBuf = try makeBuf(try product([slots, 4]))
            self.hiddenHBuf = try makeBuf(try product([slots, hiddenWidth, 2]))
            self.countsBuf = try makeBuf(try product([expertCount, 4]))
            self.offsetsBuf = try makeBuf(try product([expertCount + 1, 4]))
            self.cursorBuf = try makeBuf(try product([expertCount, 4]))
            self.sortedSlotsBuf = try makeBuf(try product([slots, 4]))
            self.activeExpertsBuf = try makeBuf(try product([expertCount, 4]))
            self.indirectBuf = try makeBuf(MemoryLayout<UInt32>.stride * 6)
            self.slotOutBuf = try makeBuf(try product([slots, outputWidth, 4]))
            self.uniqueMetaBuf = try makeBuf(try product([self.layerCount, 8]))
            self.invalidBuf = try makeBuf(16)
            self.invalidBuf.contents().storeBytes(of: UInt32(0), as: UInt32.self)
        }

        func ensureCapacity(rows: Int) throws {
            guard rows > capacityRows else { return }
            func makeBuf(_ bytes: Int) throws -> any MTLBuffer {
                guard let b = metal.device.makeBuffer(length: max(16, bytes), options: .storageModeShared) else {
                    throw AdmissionFailure.insufficientMemory
                }
                return b
            }
            let slots = try product([rows, topK])
            self.logitsBuf = try makeBuf(try product([rows, expertCount, 4]))
            self.idsBuf = try makeBuf(try product([slots, 4]))
            self.massBuf = try makeBuf(try product([slots, 4]))
            self.hiddenHBuf = try makeBuf(try product([slots, hiddenWidth, 2]))
            self.sortedSlotsBuf = try makeBuf(try product([slots, 4]))
            self.slotOutBuf = try makeBuf(try product([slots, outputWidth, 4]))
            self.capacityRows = rows
        }

        func clearMeta() {
            invalidBuf.contents().storeBytes(of: UInt32(0), as: UInt32.self)
            memset(uniqueMetaBuf.contents(), 0, layerCount * 8)
        }
    }

    init(
        router: Matrix,
        experts: [(up: Matrix, gate: Matrix, down: Matrix)],
        topK: Int,
        groupSize: Int = 64,
        normTopKProb: Bool = true,
        metal: MetalExecutor
    ) throws {
        guard !experts.isEmpty, router.rows == experts.count, topK > 0, topK <= experts.count else {
            throw AdaptiveError("invalid Q4 MoE router or top-k")
        }
        let width = router.columns
        let hidden = experts[0].up.rows
        let output = experts[0].down.rows
        try require(
            width.isMultiple(of: 2) && hidden.isMultiple(of: 2)
                && groupSize > 0 && groupSize <= min(width, hidden),
            "Q4 MoE requires even width/hidden and valid groupSize")
        let inGroups = (width - 1) / groupSize + 1
        let hidGroups = (hidden - 1) / groupSize + 1
        let upElems = hidden * width
        let downElems = output * hidden
        let upBytes = upElems / 2
        let downBytes = downElems / 2
        let upScales = hidden * inGroups
        let downScales = output * hidGroups

        var allBytes = [UInt8]()
        allBytes.reserveCapacity(experts.count * (2 * upBytes + downBytes))
        var allScales = [Float]()
        allScales.reserveCapacity(experts.count * (2 * upScales + downScales))
        var desc = [UInt32]()
        desc.reserveCapacity(experts.count * 6)

        var byteCursor = 0
        var scaleCursor = 0
        for (up, gate, down) in experts {
            try Task.checkCancellation()
            try require(
                up.rows == hidden && up.columns == width
                    && gate.rows == hidden && gate.columns == width
                    && down.rows == output && down.columns == hidden,
                "Q4 MoE expert shape mismatch")
            let pUp = try PackedWeights(up, bits: 4, groupSize: groupSize)
            let pGate = try PackedWeights(gate, bits: 4, groupSize: groupSize)
            let pDown = try PackedWeights(down, bits: 4, groupSize: groupSize)
            desc.append(UInt32(byteCursor))
            desc.append(UInt32(scaleCursor))
            allBytes.append(contentsOf: pUp.bytes)
            allScales.append(contentsOf: pUp.scales)
            byteCursor += pUp.bytes.count
            scaleCursor += pUp.scales.count

            desc.append(UInt32(byteCursor))
            desc.append(UInt32(scaleCursor))
            allBytes.append(contentsOf: pGate.bytes)
            allScales.append(contentsOf: pGate.scales)
            byteCursor += pGate.bytes.count
            scaleCursor += pGate.scales.count

            desc.append(UInt32(byteCursor))
            desc.append(UInt32(scaleCursor))
            allBytes.append(contentsOf: pDown.bytes)
            allScales.append(contentsOf: pDown.scales)
            byteCursor += pDown.bytes.count
            scaleCursor += pDown.scales.count
        }

        self.inputWidth = width
        self.outputWidth = output
        self.hiddenWidth = hidden
        self.expertCount = experts.count
        self.topK = topK
        self.groupSize = groupSize
        self.normTopKProb = normTopKProb
        self.zeroCopyMapped = false
        self.bytesPerExpert = (2 * upBytes + downBytes) + (2 * upScales + downScales) * MemoryLayout<Float>.stride
        self.routerBuffer = try MetalAllocation(metal.copy(router.elements))
        self.qBytesLease = metal.leaseResident(try metal.copy(allBytes))
        self.qBytesOffset = 0
        self.scalesLease = metal.leaseResident(try metal.copy(allScales))
        self.scalesOffset = 0
        self.descriptors = try MetalAllocation(metal.copy(desc))
        self.pipelines = try metal.sequencePipelines(Kernel.allCases, source: Self.source)
    }

    init(
        router: Matrix,
        packedExperts: [(up: PackedWeights, gate: PackedWeights, down: PackedWeights)],
        topK: Int,
        normTopKProb: Bool = true,
        metal: MetalExecutor
    ) throws {
        guard !packedExperts.isEmpty, router.rows == packedExperts.count, topK > 0, topK <= packedExperts.count else {
            throw AdaptiveError("invalid pre-quantized Q4 MoE")
        }
        let first = packedExperts[0]
        let width = router.columns
        let hidden = first.up.rows
        let output = first.down.rows
        let gs = first.up.groupSize
        try require(width.isMultiple(of: 2) && hidden.isMultiple(of: 2), "Q4 MoE requires even width/hidden")

        var allBytes = [UInt8]()
        var allScales = [Float]()
        var desc = [UInt32]()
        var byteCursor = 0
        var scaleCursor = 0
        var perExpertBytes = 0
        for (idx, exp) in packedExperts.enumerated() {
            for part in [exp.up, exp.gate, exp.down] {
                try require(part.bits == 4 && part.groupSize == gs, "mismatched packed Q4 expert")
                desc.append(UInt32(byteCursor))
                desc.append(UInt32(scaleCursor))
                allBytes.append(contentsOf: part.bytes)
                allScales.append(contentsOf: part.scales)
                byteCursor += part.bytes.count
                scaleCursor += part.scales.count
                if idx == 0 {
                    perExpertBytes += part.bytes.count + part.scales.count * MemoryLayout<Float>.stride
                }
            }
        }
        self.inputWidth = width
        self.outputWidth = output
        self.hiddenWidth = hidden
        self.expertCount = packedExperts.count
        self.topK = topK
        self.groupSize = gs
        self.normTopKProb = normTopKProb
        self.zeroCopyMapped = false
        self.bytesPerExpert = perExpertBytes
        self.routerBuffer = try MetalAllocation(metal.copy(router.elements))
        self.qBytesLease = metal.leaseResident(try metal.copy(allBytes))
        self.qBytesOffset = 0
        self.scalesLease = metal.leaseResident(try metal.copy(allScales))
        self.scalesOffset = 0
        self.descriptors = try MetalAllocation(metal.copy(desc))
        self.pipelines = try metal.sequencePipelines(Kernel.allCases, source: Self.source)
    }

    /// Zero-copy bank initializer sharing a single mapped `.aqpack` `MTLBuffer` lease
    /// across stacked `[E * hidden, width]` up/gate banks and `[E * output, hidden]` down bank.
    init(
        router: Matrix,
        upBank: ResidentPackedWeights,
        gateBank: ResidentPackedWeights,
        downBank: ResidentPackedWeights,
        expertCount: Int,
        topK: Int,
        normTopKProb: Bool = true,
        metal: MetalExecutor
    ) throws {
        try require(expertCount >= 2 && (1...expertCount).contains(topK), "invalid Q4 MoE bank expert/topK count")
        try require(router.rows == expertCount, "Q4 MoE bank router row mismatch")
        let width = router.columns
        try require(upBank.rows.isMultiple(of: expertCount) && downBank.rows.isMultiple(of: expertCount), "Q4 MoE bank row divisibility")
        let hidden = upBank.rows / expertCount
        let output = downBank.rows / expertCount
        let gs = upBank.groupSize
        try require(
            upBank.columns == width && gateBank.columns == width
                && gateBank.rows == expertCount * hidden
                && downBank.columns == hidden && downBank.rows == expertCount * output
                && upBank.bits == 4 && gateBank.bits == 4 && downBank.bits == 4
                && gateBank.groupSize == gs && downBank.groupSize == gs
                && width.isMultiple(of: 2) && hidden.isMultiple(of: 2),
            "Q4 MoE bank geometry mismatch")
        try require(
            upBank.bytesBuffer === gateBank.bytesBuffer && upBank.bytesBuffer === downBank.bytesBuffer
                && upBank.scalesBuffer === gateBank.scalesBuffer && upBank.scalesBuffer === downBank.scalesBuffer,
            "Q4 MoE banks must share the same mapped MTLBuffer lease")
        let minB = min(upBank.bytesOffset, min(gateBank.bytesOffset, downBank.bytesOffset))
        let minS = min(upBank.scalesOffset, min(gateBank.scalesOffset, downBank.scalesOffset))
        try require(
            (upBank.scalesOffset - minS).isMultiple(of: 4)
                && (gateBank.scalesOffset - minS).isMultiple(of: 4)
                && (downBank.scalesOffset - minS).isMultiple(of: 4),
            "Q4 MoE bank scale alignment mismatch")

        let inGroups = (width - 1) / gs + 1
        let hidGroups = (hidden - 1) / gs + 1
        let upBStride = (hidden * width) / 2
        let upSStride = hidden * inGroups
        let dnBStride = (output * hidden) / 2
        let dnSStride = output * hidGroups

        let upBBase = upBank.bytesOffset - minB
        let upSBase = (upBank.scalesOffset - minS) / 4
        let gateBBase = gateBank.bytesOffset - minB
        let gateSBase = (gateBank.scalesOffset - minS) / 4
        let dnBBase = downBank.bytesOffset - minB
        let dnSBase = (downBank.scalesOffset - minS) / 4

        var desc = [UInt32]()
        desc.reserveCapacity(expertCount * 6)
        for e in 0..<expertCount {
            desc.append(UInt32(upBBase + e * upBStride))
            desc.append(UInt32(upSBase + e * upSStride))
            desc.append(UInt32(gateBBase + e * upBStride))
            desc.append(UInt32(gateSBase + e * upSStride))
            desc.append(UInt32(dnBBase + e * dnBStride))
            desc.append(UInt32(dnSBase + e * dnSStride))
        }

        self.inputWidth = width
        self.outputWidth = output
        self.hiddenWidth = hidden
        self.expertCount = expertCount
        self.topK = topK
        self.groupSize = gs
        self.normTopKProb = normTopKProb
        self.zeroCopyMapped = upBank.zeroCopyMapped && gateBank.zeroCopyMapped && downBank.zeroCopyMapped
        self.bytesPerExpert = (2 * upBStride + dnBStride) + (2 * upSStride + dnSStride) * MemoryLayout<Float>.stride
        self.routerBuffer = try MetalAllocation(metal.copy(router.elements))
        self.qBytesLease = upBank.bytesLease
        self.qBytesOffset = minB
        self.scalesLease = upBank.scalesLease
        self.scalesOffset = minS
        self.descriptors = try MetalAllocation(metal.copy(desc))
        self.pipelines = try metal.sequencePipelines(Kernel.allCases, source: Self.source)
    }

    func run(
        _ x: Matrix,
        metal: MetalExecutor,
        strategy: ExecutionStrategy = .automatic,
        includeIDsForCheck: Bool = false
    ) throws -> Result {
        try require(x.columns == inputWidth && x.rows > 0, "invalid Q4 MoE input shape")
        let start = ContinuousClock.now
        let rows = x.rows
        let slots = try product([rows, topK])
        let inGroups = (inputWidth - 1) / groupSize + 1
        let hidGroups = (hiddenWidth - 1) / groupSize + 1

        let xPool = try metal.acquirePooledBuffer(bytes: try product([x.elements.count, 4]))
        _ = x.elements.withUnsafeBytes { memcpy(xPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let xHPool = try metal.acquirePooledBuffer(bytes: try product([rows, inputWidth, 2]))
        let logitsPool = try metal.acquirePooledBuffer(bytes: try product([rows, expertCount, 4]))
        let idsPool = try metal.acquirePooledBuffer(bytes: try product([slots, 4]))
        let massPool = try metal.acquirePooledBuffer(bytes: try product([slots, 4]))
        let hiddenHPool = try metal.acquirePooledBuffer(bytes: try product([slots, hiddenWidth, 2]))
        let yPool = try metal.acquirePooledBuffer(bytes: try product([rows, outputWidth, 4]))
        let invalidPool = try metal.acquirePooledBuffer(bytes: 4)
        invalidPool.buffer.contents().storeBytes(of: UInt32(0), as: UInt32.self)
        var pooled: [PooledMetalBuffer] = [xPool, xHPool, logitsPool, idsPool, massPool, hiddenHPool, yPool, invalidPool]

        let xBuf = xPool.buffer
        let xHBuf = xHPool.buffer
        let logits = logitsPool.buffer
        let ids = idsPool.buffer
        let mass = massPool.buffer
        let hiddenH = hiddenHPool.buffer
        let yBuf = yPool.buffer
        let invalid = invalidPool.buffer
        let command = try metal.commandBuffer()

        let totalBankBytes = expertCount * bytesPerExpert
        let useClustered: Bool
        switch strategy {
        case .automatic:
            // Measured M4 L2-aware threshold: avoid clustering overhead when active Q4 fits inside L2.
            useClustered = rows >= 8 && totalBankBytes >= 16 * 1024 * 1024
        case .unclustered: useClustered = false
        case .clustered: useClustered = true
        }

        let nrDown = (hiddenWidth.isMultiple(of: 16) && groupSize >= 16
            && (groupSize & (groupSize - 1)) == 0 && outputWidth >= 2) ? 2 : 1

        func makeShape(lanes: Int, sg: Int) -> [UInt32] {
            [
                UInt32(rows), UInt32(inputWidth), UInt32(outputWidth), UInt32(expertCount),
                UInt32(topK), UInt32(hiddenWidth), UInt32(groupSize), UInt32(lanes),
                UInt32(inGroups), UInt32(hidGroups), UInt32(sg), UInt32(nrDown),
                UInt32(normTopKProb ? 1 : 0),
            ]
        }

        func simdGroups(_ pso: any MTLComputePipelineState) -> (lanes: Int, sg: Int) {
            let lanes = max(1, pso.threadExecutionWidth)
            let sg = min(4, max(1, pso.maxTotalThreadsPerThreadgroup / lanes))
            return (lanes, sg)
        }

        func encodeSimple(
            _ op: Kernel, on enc: any MTLComputeCommandEncoder, grid: Int, simdGrid: Bool,
            buffers: [any MTLBuffer], offsets: [Int]? = nil
        ) throws {
            guard let pso = pipelines[op] else { throw AdaptiveError("missing Q4 MoE pipeline \(op.rawValue)") }
            let (lanes, sg) = simdGroups(pso)
            let shape = makeShape(lanes: lanes, sg: sg)
            enc.setComputePipelineState(pso)
            shape.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 0) }
            for (i, buf) in buffers.enumerated() {
                enc.setBuffer(buf, offset: offsets?[i] ?? 0, index: i + 1)
            }
            if simdGrid {
                let tgCount = (grid + sg - 1) / sg
                enc.dispatchThreadgroups(
                    MTLSize(width: tgCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: lanes * sg, height: 1, depth: 1))
            } else {
                enc.dispatchThreads(
                    MTLSize(width: grid, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(
                        width: min(lanes * sg, pso.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            }
        }

        var uniqueMetaBuf: (any MTLBuffer)?
        if useClustered {
            let countsPool = try metal.acquirePooledBuffer(bytes: try product([expertCount, 4]))
            let offsetsPool = try metal.acquirePooledBuffer(bytes: try product([expertCount + 1, 4]))
            let cursorPool = try metal.acquirePooledBuffer(bytes: try product([expertCount, 4]))
            let sortedSlotsPool = try metal.acquirePooledBuffer(bytes: try product([slots, 4]))
            let activeExpertsPool = try metal.acquirePooledBuffer(bytes: try product([expertCount, 4]))
            let metaPool = try metal.acquirePooledBuffer(bytes: 8)
            let indirectPool = try metal.acquirePooledBuffer(bytes: MemoryLayout<UInt32>.stride * 6)
            let slotOutPool = try metal.acquirePooledBuffer(bytes: try product([slots, outputWidth, 4]))
            pooled.append(contentsOf: [
                countsPool, offsetsPool, cursorPool, sortedSlotsPool,
                activeExpertsPool, metaPool, indirectPool, slotOutPool,
            ])
            let counts = countsPool.buffer
            let offsets = offsetsPool.buffer
            let cursor = cursorPool.buffer
            let sortedSlots = sortedSlotsPool.buffer
            let activeExperts = activeExpertsPool.buffer
            let meta = metaPool.buffer
            let indirect = indirectPool.buffer
            let slotOut = slotOutPool.buffer
            uniqueMetaBuf = meta

            // Encoder 1: f32->f16 + logits -> select -> cluster (writes indirect args).
            guard let enc1 = command.makeComputeCommandEncoder() else { throw AdaptiveError("missing Q4 encoder 1") }
            try encodeSimple(.f32ToF16, on: enc1, grid: rows * inputWidth, simdGrid: false, buffers: [xBuf, xHBuf])
            try encodeSimple(.logits, on: enc1, grid: rows * expertCount, simdGrid: false, buffers: [invalid, xBuf, routerBuffer.buffer, logits])
            try encodeSimple(.select, on: enc1, grid: rows, simdGrid: false, buffers: [invalid, logits, ids, mass])
            guard let cPso = pipelines[.cluster], let gPso = pipelines[.expandGrouped] else {
                throw AdaptiveError("missing Q4 cluster pipeline")
            }
            let (cLanes, _) = simdGroups(cPso)
            let (_, gSG) = simdGroups(gPso)
            let cShape = makeShape(lanes: cLanes, sg: gSG)
            enc1.setComputePipelineState(cPso)
            cShape.withUnsafeBytes { enc1.setBytes($0.baseAddress!, length: $0.count, index: 0) }
            let cBufs: [any MTLBuffer] = [ids, counts, offsets, cursor, sortedSlots, activeExperts, meta, indirect]
            for (i, buf) in cBufs.enumerated() { enc1.setBuffer(buf, offset: 0, index: i + 1) }
            enc1.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, cPso.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            enc1.endEncoding()

            // Encoder 2: expandGrouped -> downGrouped -> combine.
            guard let enc2 = command.makeComputeCommandEncoder() else { throw AdaptiveError("missing Q4 encoder 2") }
            func encodeIndirect(_ op: Kernel, offset: Int, buffers: [any MTLBuffer], offsets: [Int]? = nil) throws {
                guard let pso = pipelines[op] else { throw AdaptiveError("missing Q4 indirect pipeline \(op.rawValue)") }
                let (lanes, sg) = simdGroups(pso)
                let shape = makeShape(lanes: lanes, sg: sg)
                enc2.setComputePipelineState(pso)
                shape.withUnsafeBytes { enc2.setBytes($0.baseAddress!, length: $0.count, index: 0) }
                for (i, buf) in buffers.enumerated() {
                    enc2.setBuffer(buf, offset: offsets?[i] ?? 0, index: i + 1)
                }
                enc2.dispatchThreadgroups(
                    indirectBuffer: indirect, indirectBufferOffset: offset,
                    threadsPerThreadgroup: MTLSize(width: lanes * sg, height: 1, depth: 1))
            }
            try encodeIndirect(
                .expandGrouped, offset: 0,
                buffers: [
                    invalid, xHBuf, qBytesLease.buffer, scalesLease.buffer, descriptors.buffer,
                    offsets, sortedSlots, activeExperts, hiddenH,
                ],
                offsets: [0, 0, qBytesOffset, scalesOffset, 0, 0, 0, 0, 0])
            try encodeIndirect(
                .downGrouped, offset: MemoryLayout<UInt32>.stride * 3,
                buffers: [
                    invalid, qBytesLease.buffer, scalesLease.buffer, descriptors.buffer,
                    offsets, sortedSlots, activeExperts, hiddenH, slotOut,
                ],
                offsets: [0, qBytesOffset, scalesOffset, 0, 0, 0, 0, 0, 0])
            try encodeSimple(.combine, on: enc2, grid: rows * outputWidth, simdGrid: false, buffers: [invalid, slotOut, mass, yBuf])
            enc2.endEncoding()
        } else {
            // Single merged encoder for unclustered.
            guard let enc = command.makeComputeCommandEncoder() else { throw AdaptiveError("missing Q4 encoder") }
            try encodeSimple(.f32ToF16, on: enc, grid: rows * inputWidth, simdGrid: false, buffers: [xBuf, xHBuf])
            try encodeSimple(.logits, on: enc, grid: rows * expertCount, simdGrid: false, buffers: [invalid, xBuf, routerBuffer.buffer, logits])
            try encodeSimple(.select, on: enc, grid: rows, simdGrid: false, buffers: [invalid, logits, ids, mass])
            try encodeSimple(
                .expand, on: enc, grid: slots * hiddenWidth, simdGrid: true,
                buffers: [invalid, xHBuf, qBytesLease.buffer, scalesLease.buffer, descriptors.buffer, ids, hiddenH],
                offsets: [0, 0, qBytesOffset, scalesOffset, 0, 0, 0])
            guard let rPso = pipelines[.reduce] else { throw AdaptiveError("missing Q4 reduce pipeline") }
            let (rLanes, rSG) = simdGroups(rPso)
            let rShape = makeShape(lanes: rLanes, sg: rSG)
            enc.setComputePipelineState(rPso)
            rShape.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 0) }
            let rBufs: [(any MTLBuffer, Int)] = [
                (invalid, 0), (qBytesLease.buffer, qBytesOffset), (scalesLease.buffer, scalesOffset),
                (descriptors.buffer, 0), (ids, 0), (mass, 0), (hiddenH, 0), (yBuf, 0),
            ]
            for (i, item) in rBufs.enumerated() { enc.setBuffer(item.0, offset: item.1, index: i + 1) }
            let rowGroups = (outputWidth + (rSG * nrDown) - 1) / (rSG * nrDown)
            enc.dispatchThreadgroups(
                MTLSize(width: rowGroups, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: rLanes * rSG, height: 1, depth: 1))
            enc.endEncoding()
        }

        for buf in pooled { buf.markInFlight(on: command) }
        try metal.finish(command)
        return try withExtendedLifetime(pooled) {
            try require(invalid.contents().load(as: UInt32.self) == 0, "non-finite Q4 MoE output")
            let gpuMS = (command.gpuEndTime > command.gpuStartTime)
                ? (command.gpuEndTime - command.gpuStartTime) * 1000.0
                : 0.0

            let outCount = rows * outputWidth
            let outPtr = yBuf.contents().assumingMemoryBound(to: Float.self)
            let output = try Matrix(rows: rows, columns: outputWidth, Array(UnsafeBufferPointer(start: outPtr, count: outCount)))

            let uniqueExperts: Int
            if let uniqueMetaBuf {
                uniqueExperts = Int(uniqueMetaBuf.contents().load(as: UInt32.self))
            } else {
                let idPtr = ids.contents().assumingMemoryBound(to: UInt32.self)
                var seen = Set<UInt32>()
                seen.reserveCapacity(min(slots, expertCount))
                for i in 0..<slots { seen.insert(idPtr[i]) }
                uniqueExperts = seen.count
            }
            let idsCopy: [UInt32]? = includeIDsForCheck
                ? Array(UnsafeBufferPointer(start: ids.contents().assumingMemoryBound(to: UInt32.self), count: slots))
                : nil

            return Result(
                output: output,
                uniqueExperts: uniqueExperts,
                selections: slots,
                logicalRoutedWeightBytes: uniqueExperts * bytesPerExpert,
                wallMS: milliseconds(.now - start),
                gpuMS: gpuMS,
                idsForCheck: idsCopy)
        }
    }

    /// Encodes a native FP16-I/O Q4 MoE forward directly onto a caller-owned
    /// `MTLCommandBuffer` so an entire transformer step executes inside ONE CB.
    /// When `.clustered` is chosen, it closes the current encoder after `cluster`,
    /// opens a fresh encoder on the SAME `command` for indirect GEMMs, and leaves
    /// that new encoder open in `encoder`.
    func encodeOnGPU(
        on command: any MTLCommandBuffer,
        encoder: inout (any MTLComputeCommandEncoder)?,
        xHBuf: any MTLBuffer,
        yHBuf: any MTLBuffer,
        rows: Int,
        layerIndex: Int,
        scratch: GPUScratch,
        strategy: ExecutionStrategy = .automatic
    ) throws {
        try require(rows > 0 && rows <= scratch.capacityRows, "Q4 MoE GPU scratch too small")
        let slots = try product([rows, topK])
        let inGroups = (inputWidth - 1) / groupSize + 1
        let hidGroups = (hiddenWidth - 1) / groupSize + 1
        let totalBankBytes = expertCount * bytesPerExpert
        let useClustered: Bool
        switch strategy {
        case .automatic:
            useClustered = rows >= 8 && totalBankBytes >= 16 * 1024 * 1024
        case .unclustered: useClustered = false
        case .clustered: useClustered = true
        }
        let nrDown = (hiddenWidth.isMultiple(of: 16) && groupSize >= 16
            && (groupSize & (groupSize - 1)) == 0 && outputWidth >= 2) ? 2 : 1
        let metaOffset = layerIndex * 8

        func makeShape(lanes: Int, sg: Int) -> [UInt32] {
            [
                UInt32(rows), UInt32(inputWidth), UInt32(outputWidth), UInt32(expertCount),
                UInt32(topK), UInt32(hiddenWidth), UInt32(groupSize), UInt32(lanes),
                UInt32(inGroups), UInt32(hidGroups), UInt32(sg), UInt32(nrDown),
                UInt32(normTopKProb ? 1 : 0),
            ]
        }
        func simdGroups(_ pso: any MTLComputePipelineState) -> (lanes: Int, sg: Int) {
            let lanes = max(1, pso.threadExecutionWidth)
            let sg = min(4, max(1, pso.maxTotalThreadsPerThreadgroup / lanes))
            return (lanes, sg)
        }
        func encodeOp(
            _ op: Kernel, on enc: any MTLComputeCommandEncoder, grid: Int, simdGrid: Bool,
            items: [(any MTLBuffer, Int)]
        ) throws {
            guard let pso = pipelines[op] else { throw AdaptiveError("missing Q4 MoE pipeline \(op.rawValue)") }
            let (lanes, sg) = simdGroups(pso)
            let shape = makeShape(lanes: lanes, sg: sg)
            enc.setComputePipelineState(pso)
            shape.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: 0) }
            for (i, item) in items.enumerated() { enc.setBuffer(item.0, offset: item.1, index: i + 1) }
            if simdGrid {
                enc.dispatchThreadgroups(
                    MTLSize(width: (grid + sg - 1) / sg, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: lanes * sg, height: 1, depth: 1))
            } else {
                enc.dispatchThreads(
                    MTLSize(width: grid, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: min(lanes * sg, pso.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            }
        }

        if encoder == nil {
            guard let e = command.makeComputeCommandEncoder() else { throw AdaptiveError("missing Q4 GPU encoder") }
            encoder = e
        }
        guard let enc1 = encoder else { throw AdaptiveError("missing Q4 GPU encoder") }
        try encodeOp(
            .logitsF16, on: enc1, grid: rows * expertCount, simdGrid: true,
            items: [(scratch.invalidBuf, 0), (xHBuf, 0), (routerBuffer.buffer, 0), (scratch.logitsBuf, 0)])
        try encodeOp(
            .select, on: enc1, grid: rows, simdGrid: false,
            items: [(scratch.invalidBuf, 0), (scratch.logitsBuf, 0), (scratch.idsBuf, 0), (scratch.massBuf, 0)])

        if useClustered {
            guard let cPso = pipelines[.cluster], let gPso = pipelines[.expandGrouped] else {
                throw AdaptiveError("missing Q4 cluster pipeline")
            }
            let (cLanes, _) = simdGroups(cPso)
            let (_, gSG) = simdGroups(gPso)
            let cShape = makeShape(lanes: cLanes, sg: gSG)
            enc1.setComputePipelineState(cPso)
            cShape.withUnsafeBytes { enc1.setBytes($0.baseAddress!, length: $0.count, index: 0) }
            let cItems: [(any MTLBuffer, Int)] = [
                (scratch.idsBuf, 0), (scratch.countsBuf, 0), (scratch.offsetsBuf, 0),
                (scratch.cursorBuf, 0), (scratch.sortedSlotsBuf, 0), (scratch.activeExpertsBuf, 0),
                (scratch.uniqueMetaBuf, metaOffset), (scratch.indirectBuf, 0),
            ]
            for (i, item) in cItems.enumerated() { enc1.setBuffer(item.0, offset: item.1, index: i + 1) }
            enc1.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, cPso.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            enc1.endEncoding()

            guard let enc2 = command.makeComputeCommandEncoder() else { throw AdaptiveError("missing Q4 GPU encoder 2") }
            encoder = enc2
            func encodeIndirect(_ op: Kernel, offset: Int, items: [(any MTLBuffer, Int)]) throws {
                guard let pso = pipelines[op] else { throw AdaptiveError("missing Q4 indirect pipeline \(op.rawValue)") }
                let (lanes, sg) = simdGroups(pso)
                let shape = makeShape(lanes: lanes, sg: sg)
                enc2.setComputePipelineState(pso)
                shape.withUnsafeBytes { enc2.setBytes($0.baseAddress!, length: $0.count, index: 0) }
                for (i, item) in items.enumerated() { enc2.setBuffer(item.0, offset: item.1, index: i + 1) }
                enc2.dispatchThreadgroups(
                    indirectBuffer: scratch.indirectBuf, indirectBufferOffset: offset,
                    threadsPerThreadgroup: MTLSize(width: lanes * sg, height: 1, depth: 1))
            }
            try encodeIndirect(
                .expandGrouped, offset: 0,
                items: [
                    (scratch.invalidBuf, 0), (xHBuf, 0), (qBytesLease.buffer, qBytesOffset),
                    (scalesLease.buffer, scalesOffset), (descriptors.buffer, 0),
                    (scratch.offsetsBuf, 0), (scratch.sortedSlotsBuf, 0),
                    (scratch.activeExpertsBuf, 0), (scratch.hiddenHBuf, 0),
                ])
            try encodeIndirect(
                .downGrouped, offset: MemoryLayout<UInt32>.stride * 3,
                items: [
                    (scratch.invalidBuf, 0), (qBytesLease.buffer, qBytesOffset),
                    (scalesLease.buffer, scalesOffset), (descriptors.buffer, 0),
                    (scratch.offsetsBuf, 0), (scratch.sortedSlotsBuf, 0),
                    (scratch.activeExpertsBuf, 0), (scratch.hiddenHBuf, 0), (scratch.slotOutBuf, 0),
                ])
            try encodeOp(
                .combineF16, on: enc2, grid: rows * outputWidth, simdGrid: false,
                items: [(scratch.invalidBuf, 0), (scratch.slotOutBuf, 0), (scratch.massBuf, 0), (yHBuf, 0)])
        } else {
            guard let cuPso = pipelines[.countUnique] else { throw AdaptiveError("missing Q4 countUnique pipeline") }
            let (cuLanes, cuSG) = simdGroups(cuPso)
            let cuShape = makeShape(lanes: cuLanes, sg: cuSG)
            enc1.setComputePipelineState(cuPso)
            cuShape.withUnsafeBytes { enc1.setBytes($0.baseAddress!, length: $0.count, index: 0) }
            enc1.setBuffer(scratch.idsBuf, offset: 0, index: 1)
            enc1.setBuffer(scratch.uniqueMetaBuf, offset: metaOffset, index: 2)
            enc1.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

            try encodeOp(
                .expand, on: enc1, grid: slots * hiddenWidth, simdGrid: true,
                items: [
                    (scratch.invalidBuf, 0), (xHBuf, 0), (qBytesLease.buffer, qBytesOffset),
                    (scalesLease.buffer, scalesOffset), (descriptors.buffer, 0),
                    (scratch.idsBuf, 0), (scratch.hiddenHBuf, 0),
                ])
            guard let rPso = pipelines[.reduceF16] else { throw AdaptiveError("missing Q4 reduceF16 pipeline") }
            let (rLanes, rSG) = simdGroups(rPso)
            let rShape = makeShape(lanes: rLanes, sg: rSG)
            enc1.setComputePipelineState(rPso)
            rShape.withUnsafeBytes { enc1.setBytes($0.baseAddress!, length: $0.count, index: 0) }
            let rItems: [(any MTLBuffer, Int)] = [
                (scratch.invalidBuf, 0), (qBytesLease.buffer, qBytesOffset), (scalesLease.buffer, scalesOffset),
                (descriptors.buffer, 0), (scratch.idsBuf, 0), (scratch.massBuf, 0),
                (scratch.hiddenHBuf, 0), (yHBuf, 0),
            ]
            for (i, item) in rItems.enumerated() { enc1.setBuffer(item.0, offset: item.1, index: i + 1) }
            let rowGroups = (outputWidth + (rSG * nrDown) - 1) / (rSG * nrDown)
            enc1.dispatchThreadgroups(
                MTLSize(width: rowGroups, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: rLanes * rSG, height: 1, depth: 1))
        }
    }

    /// Fuses `residual += moeOut [+ (hasGate ? sigmoid(dot(gateW, norm2[r])) : 1) * sharedOut]` in FP16.
    func encodeResidualAdd(
        on encoder: any MTLComputeCommandEncoder,
        residual: any MTLBuffer,
        moeOut: any MTLBuffer,
        sharedOut: (any MTLBuffer)?,
        gateWeight: (any MTLBuffer)?,
        norm2: any MTLBuffer,
        rows: Int,
        width: Int
    ) throws {
        guard let pso = pipelines[.residualAddF16] else { throw AdaptiveError("missing Q4 residualAddF16 pipeline") }
        var flags: UInt32 = 0
        if sharedOut != nil { flags |= 1 }
        if sharedOut != nil && gateWeight != nil { flags |= 2 }
        var params = SIMD4<UInt32>(UInt32(rows), UInt32(width), flags, 0)
        encoder.setComputePipelineState(pso)
        encoder.setBytes(&params, length: 16, index: 0)
        encoder.setBuffer(residual, offset: 0, index: 1)
        encoder.setBuffer(moeOut, offset: 0, index: 2)
        encoder.setBuffer(sharedOut ?? moeOut, offset: 0, index: 3)
        encoder.setBuffer(gateWeight ?? routerBuffer.buffer, offset: 0, index: 4)
        encoder.setBuffer(norm2, offset: 0, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Fuses `residual += moeOut [+ gate * sharedOut]` followed immediately by
    /// `normOut = RMSNorm(residual, nextGain, eps)` in ONE simdgroup dispatch.
    /// `norm2` and `normOut` may safely alias the same buffer.
    func encodeResidualRMSNorm(
        on encoder: any MTLComputeCommandEncoder,
        residual: any MTLBuffer,
        moeOut: any MTLBuffer,
        sharedOut: (any MTLBuffer)?,
        gateWeight: (any MTLBuffer)?,
        norm2: any MTLBuffer,
        nextGain: any MTLBuffer,
        normOut: any MTLBuffer,
        rows: Int,
        width: Int,
        epsilon: Float
    ) throws {
        guard let pso = pipelines[.residualRMSNormF16] else {
            throw AdaptiveError("missing Q4 residualRMSNormF16 pipeline")
        }
        var flags: UInt32 = 0
        if sharedOut != nil { flags |= 1 }
        if sharedOut != nil && gateWeight != nil { flags |= 2 }
        var params = SIMD4<UInt32>(UInt32(rows), UInt32(width), flags, epsilon.bitPattern)
        encoder.setComputePipelineState(pso)
        encoder.setBytes(&params, length: 16, index: 0)
        encoder.setBuffer(residual, offset: 0, index: 1)
        encoder.setBuffer(moeOut, offset: 0, index: 2)
        encoder.setBuffer(sharedOut ?? moeOut, offset: 0, index: 3)
        encoder.setBuffer(gateWeight ?? routerBuffer.buffer, offset: 0, index: 4)
        encoder.setBuffer(norm2, offset: 0, index: 5)
        encoder.setBuffer(nextGain, offset: 0, index: 6)
        encoder.setBuffer(normOut, offset: 0, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    private static let source = """
        #include <metal_stdlib>
        using namespace metal;

        struct QShape {
            uint rows, width, output, experts;
            uint k, hidden, group, lanes;
            uint inGroups, hidGroups, sg, nrDown;
            uint normTopK;
        };
        struct QExpert {
            uint upBytes, upScales;
            uint gateBytes, gateScales;
            uint downBytes, downScales;
        };
        struct DispatchArgs {
            uint x, y, z;
        };

        inline float checked(float value, device atomic_uint *invalid) {
            if (isfinite(value)) return value;
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            return 0.0f;
        }
        inline float silu(float v) {
            float e = exp(-abs(v));
            return v >= 0.0f ? v / (1.0f + e) : v * e / (1.0f + e);
        }
        inline int unpack_s4(uint nibble) {
            return nibble > 7u ? int(nibble) - 16 : int(nibble);
        }
        inline float dequant_nibble(uint byteVal, bool high, float scale) {
            uint nibble = high ? ((byteVal >> 4u) & 15u) : (byteVal & 15u);
            return float(unpack_s4(nibble)) * scale;
        }
        // Branchless zero-shift XOR 0x88 half4 Q4 dot product matching Metal4MPP.
        // Inputs x0..x3 must already be multiplied by half4(4.0h, 0.25h, 4.0h, 0.25h);
        // returns 4.0 * dot(x, signed_q4). Multiply simd_sum result by 0.25f.
        inline half dot16_q4_h4(
            half4 x0, half4 x1, half4 x2, half4 x3, half bias32, uchar4 pa, uchar4 pb) {
            pa ^= uchar4(0x88u);
            pb ^= uchar4(0x88u);
            return dot(x0, half4(half(pa.x & 0x0Fu), half(pa.x & 0xF0u), half(pa.y & 0x0Fu), half(pa.y & 0xF0u)))
                 + dot(x1, half4(half(pa.z & 0x0Fu), half(pa.z & 0xF0u), half(pa.w & 0x0Fu), half(pa.w & 0xF0u)))
                 + dot(x2, half4(half(pb.x & 0x0Fu), half(pb.x & 0xF0u), half(pb.y & 0x0Fu), half(pb.y & 0xF0u)))
                 + dot(x3, half4(half(pb.z & 0x0Fu), half(pb.z & 0xF0u), half(pb.w & 0x0Fu), half(pb.w & 0xF0u)))
                 - bias32;
        }

        kernel void adaptive_q4moe_f32_to_f16(
            constant QShape &p [[buffer(0)]],
            device const float *src [[buffer(1)]],
            device half *dst [[buffer(2)]],
            uint i [[thread_position_in_grid]]) {
            dst[i] = half(clamp(src[i], -65504.0f, 65504.0f));
        }

        kernel void adaptive_q4moe_logits(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const float *x [[buffer(2)]],
            device const float *w [[buffer(3)]],
            device float *scores [[buffer(4)]],
            uint i [[thread_position_in_grid]]) {
            uint row = i / p.experts;
            uint offset = (i % p.experts) * p.width;
            float v = 0.0f;
            for (uint c = 0u; c < p.width; ++c) {
                v = fma(x[row * p.width + c], w[offset + c], v);
            }
            scores[i] = checked(v, invalid);
        }

        kernel void adaptive_q4moe_logits_f16(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const half *xH [[buffer(2)]],
            device const float *w [[buffer(3)]],
            device float *scores [[buffer(4)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint i = tgid * p.sg + simd_id;
            if (i >= p.rows * p.experts) return;
            uint row = i / p.experts;
            uint offset = (i % p.experts) * p.width;
            float v = 0.0f;
            if ((p.width & 3u) == 0u) {
                uint n4 = p.width >> 2u;
                device const half4 *x4 = (device const half4 *)(xH + row * p.width);
                device const float4 *w4 = (device const float4 *)(w + offset);
                for (uint c4 = lane; c4 < n4; c4 += p.lanes) {
                    half4 xv = x4[c4];
                    float4 wv = w4[c4];
                    v = fma(float(xv.x), wv.x, v);
                    v = fma(float(xv.y), wv.y, v);
                    v = fma(float(xv.z), wv.z, v);
                    v = fma(float(xv.w), wv.w, v);
                }
            } else {
                for (uint c = lane; c < p.width; c += p.lanes) {
                    v = fma(float(xH[row * p.width + c]), w[offset + c], v);
                }
            }
            v = simd_sum(v);
            if (lane == 0u) {
                scores[i] = checked(v, invalid);
            }
        }

        kernel void adaptive_q4moe_count_unique(
            constant QShape &p [[buffer(0)]],
            device const uint *ids [[buffer(1)]],
            device uint *meta [[buffer(2)]],
            uint tid [[thread_position_in_grid]]) {
            if (tid != 0u) return;
            uint slots = p.rows * p.k;
            uint mask[16];
            for (uint i = 0u; i < 16u; ++i) mask[i] = 0u;
            uint unique = 0u;
            for (uint s = 0u; s < slots; ++s) {
                uint id = ids[s];
                if (id < 512u) {
                    uint w = id >> 5u;
                    uint b = 1u << (id & 31u);
                    if ((mask[w] & b) == 0u) {
                        mask[w] |= b;
                        unique += 1u;
                    }
                }
            }
            meta[0] = unique;
            meta[1] = slots;
        }

        kernel void adaptive_q4moe_select(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device float *scores [[buffer(2)]],
            device uint *ids [[buffer(3)]],
            device float *mass [[buffer(4)]],
            uint row [[thread_position_in_grid]]) {
            uint base = row * p.experts, start = row * p.k;
            if (p.normTopK == 0u) {
                float maxAll = -INFINITY;
                for (uint e = 0u; e < p.experts; ++e) {
                    maxAll = max(maxAll, scores[base + e]);
                }
                float sumAll = 0.0f;
                for (uint e = 0u; e < p.experts; ++e) {
                    sumAll += exp(scores[base + e] - maxAll);
                }
                for (uint j = 0u; j < p.k; ++j) {
                    uint id = 0u;
                    float best = -INFINITY;
                    for (uint e = 0u; e < p.experts; ++e) {
                        float v = scores[base + e];
                        if (v > best) { id = e; best = v; }
                    }
                    scores[base + id] = -INFINITY;
                    ids[start + j] = id;
                    mass[start + j] = checked(exp(best - maxAll) / sumAll, invalid);
                }
                return;
            }
            float high = 0.0f, total = 0.0f;
            for (uint j = 0u; j < p.k; ++j) {
                uint id = 0u;
                float best = -INFINITY;
                for (uint e = 0u; e < p.experts; ++e) {
                    float v = scores[base + e];
                    if (v > best) { id = e; best = v; }
                }
                scores[base + id] = -INFINITY;
                if (j == 0u) high = best;
                float a = exp(best - high);
                total += a;
                ids[start + j] = id;
                mass[start + j] = a;
            }
            for (uint j = 0u; j < p.k; ++j) {
                mass[start + j] = checked(mass[start + j] / total, invalid);
            }
        }

        kernel void adaptive_q4moe_expand(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const half *xH [[buffer(2)]],
            device const uchar *qb [[buffer(3)]],
            device const float *sc [[buffer(4)]],
            device const QExpert *experts [[buffer(5)]],
            device const uint *ids [[buffer(6)]],
            device half *expandedH [[buffer(7)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint i = tgid * p.sg + simd_id;
            if (i >= p.rows * p.k * p.hidden) return;
            uint slot = i / p.hidden, h = i % p.hidden, row = slot / p.k;
            QExpert b = experts[ids[slot]];
            uint upRowB = b.upBytes + h * (p.width >> 1u);
            uint upRowS = b.upScales + h * p.inGroups;
            uint gateRowB = b.gateBytes + h * (p.width >> 1u);
            uint gateRowS = b.gateScales + h * p.inGroups;
            float u = 0.0f, v = 0.0f;
            if ((p.width & 15u) == 0u && (upRowB & 3u) == 0u && (gateRowB & 3u) == 0u
                && p.group >= 16u && popcount(p.group) == 1u) {
                const half4 scaleX = half4(4.0h, 0.25h, 4.0h, 0.25h);
                uint shift = ctz(p.group >> 4u);
                uint total16 = p.width >> 4u;
                device const half4 *x4 = (device const half4 *)(xH + row * p.width);
                device const uchar4 *u4 = (device const uchar4 *)(qb + upRowB);
                device const uchar4 *g4 = (device const uchar4 *)(qb + gateRowB);
                for (uint bi = lane; bi < total16; bi += p.lanes) {
                    uint xi = bi << 2u;
                    half4 x0 = x4[xi], x1 = x4[xi + 1u], x2 = x4[xi + 2u], x3 = x4[xi + 3u];
                    half4 sm = (x0 + x1) + (x2 + x3);
                    half bias32 = ((sm.x + sm.y) + (sm.z + sm.w)) * 32.0h;
                    x0 *= scaleX; x1 *= scaleX; x2 *= scaleX; x3 *= scaleX;
                    uint qi = bi << 1u;
                    uint g = bi >> shift;
                    u = fma(float(dot16_q4_h4(x0, x1, x2, x3, bias32, u4[qi], u4[qi + 1u])), sc[upRowS + g], u);
                    v = fma(float(dot16_q4_h4(x0, x1, x2, x3, bias32, g4[qi], g4[qi + 1u])), sc[gateRowS + g], v);
                }
                u *= 0.25f;
                v *= 0.25f;
            } else {
                for (uint c = lane; c < p.width; c += p.lanes) {
                    uint g = c / p.group;
                    bool hi = (c & 1u) != 0u;
                    float wu = dequant_nibble(uint(qb[upRowB + (c >> 1u)]), hi, sc[upRowS + g]);
                    float wg = dequant_nibble(uint(qb[gateRowB + (c >> 1u)]), hi, sc[gateRowS + g]);
                    float xt = float(xH[row * p.width + c]);
                    u = fma(xt, wu, u);
                    v = fma(xt, wg, v);
                }
            }
            u = simd_sum(u);
            v = simd_sum(v);
            if (lane == 0u) {
                u = checked(u, invalid);
                v = checked(v, invalid);
                float outVal = checked(u * silu(v), invalid);
                expandedH[i] = half(clamp(outVal, -65504.0f, 65504.0f));
            }
        }

        // 2D grid (ceil(output / (sg * nrDown)), rows) so NR=2 rows always share the same input row.
        kernel void adaptive_q4moe_reduce(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const uchar *qb [[buffer(2)]],
            device const float *sc [[buffer(3)]],
            device const QExpert *experts [[buffer(4)]],
            device const uint *ids [[buffer(5)]],
            device const float *mass [[buffer(6)]],
            device const half *expandedH [[buffer(7)]],
            device float *y [[buffer(8)]],
            uint2 tgPos [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint out0 = (tgPos.x * p.sg + simd_id) * p.nrDown;
            uint row = tgPos.y;
            if (out0 >= p.output || row >= p.rows) return;
            uint out1 = min(out0 + 1u, p.output - 1u);
            bool has1 = (p.nrDown == 2u) && (out0 + 1u < p.output);
            bool canVecBase = ((p.hidden & 15u) == 0u && p.group >= 16u && popcount(p.group) == 1u);
            uint shift = canVecBase ? ctz(p.group >> 4u) : 0u;
            uint total16 = p.hidden >> 4u;
            uint halfRowB = p.hidden >> 1u;
            const half4 scaleX = half4(4.0h, 0.25h, 4.0h, 0.25h);

            float val0 = 0.0f, val1 = 0.0f;
            for (uint j = 0u; j < p.k; ++j) {
                uint slot = row * p.k + j;
                QExpert b = experts[ids[slot]];
                uint d0B = b.downBytes + out0 * halfRowB;
                uint d0S = b.downScales + out0 * p.hidGroups;
                uint d1B = b.downBytes + out1 * halfRowB;
                uint d1S = b.downScales + out1 * p.hidGroups;
                float a0 = 0.0f, a1 = 0.0f;
                if (canVecBase && (d0B & 3u) == 0u && (d1B & 3u) == 0u) {
                    device const half4 *e4 = (device const half4 *)(expandedH + slot * p.hidden);
                    device const uchar4 *w0 = (device const uchar4 *)(qb + d0B);
                    device const uchar4 *w1 = (device const uchar4 *)(qb + d1B);
                    for (uint bi = lane; bi < total16; bi += p.lanes) {
                        uint ei = bi << 2u;
                        half4 e0 = e4[ei], e1 = e4[ei + 1u], e2 = e4[ei + 2u], e3 = e4[ei + 3u];
                        half4 sm = (e0 + e1) + (e2 + e3);
                        half bias32 = ((sm.x + sm.y) + (sm.z + sm.w)) * 32.0h;
                        e0 *= scaleX; e1 *= scaleX; e2 *= scaleX; e3 *= scaleX;
                        uint qi = bi << 1u;
                        uint g = bi >> shift;
                        a0 = fma(float(dot16_q4_h4(e0, e1, e2, e3, bias32, w0[qi], w0[qi + 1u])), sc[d0S + g], a0);
                        if (has1) {
                            a1 = fma(float(dot16_q4_h4(e0, e1, e2, e3, bias32, w1[qi], w1[qi + 1u])), sc[d1S + g], a1);
                        }
                    }
                    a0 *= 0.25f;
                    a1 *= 0.25f;
                } else {
                    for (uint c = lane; c < p.hidden; c += p.lanes) {
                        float act = float(expandedH[slot * p.hidden + c]);
                        float wd0 = dequant_nibble(uint(qb[d0B + (c >> 1u)]), (c & 1u) != 0u, sc[d0S + c / p.group]);
                        a0 = fma(act, wd0, a0);
                        if (has1) {
                            float wd1 = dequant_nibble(uint(qb[d1B + (c >> 1u)]), (c & 1u) != 0u, sc[d1S + c / p.group]);
                            a1 = fma(act, wd1, a1);
                        }
                    }
                }
                float w = mass[slot];
                val0 += simd_sum(a0) * w;
                if (has1) val1 += simd_sum(a1) * w;
            }
            if (lane == 0u) {
                y[row * p.output + out0] = checked(val0, invalid);
                if (has1) y[row * p.output + out1] = checked(val1, invalid);
            }
        }

        kernel void adaptive_q4moe_cluster(
            constant QShape &p [[buffer(0)]],
            device const uint *ids [[buffer(1)]],
            device atomic_uint *counts [[buffer(2)]],
            device uint *offsets [[buffer(3)]],
            device atomic_uint *cursor [[buffer(4)]],
            device uint *sortedSlots [[buffer(5)]],
            device uint *activeExperts [[buffer(6)]],
            device uint *uniqueOut [[buffer(7)]],
            device DispatchArgs *indirect [[buffer(8)]],
            uint tid [[thread_position_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]]) {
            uint slots = p.rows * p.k;
            for (uint e = tid; e < p.experts; e += tcount) {
                atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device);
            for (uint s = tid; s < slots; s += tcount) {
                atomic_fetch_add_explicit(&counts[ids[s]], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device);
            if (tid == 0u) {
                uint prefix = 0u;
                uint unique = 0u;
                for (uint e = 0u; e < p.experts; ++e) {
                    uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                    offsets[e] = prefix;
                    atomic_store_explicit(&cursor[e], prefix, memory_order_relaxed);
                    if (c > 0u) {
                        activeExperts[unique] = e;
                        unique += 1u;
                        prefix += c;
                    }
                }
                offsets[p.experts] = prefix;
                uniqueOut[0] = unique;
                uniqueOut[1] = slots;
                uint downPerTG = p.sg * p.nrDown;
                indirect[0] = DispatchArgs{ (p.hidden + p.sg - 1u) / p.sg, unique, 1u };
                indirect[1] = DispatchArgs{ (p.output + downPerTG - 1u) / downPerTG, unique, 1u };
            }
            threadgroup_barrier(mem_flags::mem_device);
            for (uint s = tid; s < slots; s += tcount) {
                uint e = ids[s];
                uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
                sortedSlots[pos] = s;
            }
        }

        // Branchless XOR 0x88 half4 Q4 expand grouped, TM=4 (low register pressure,
        // weights loaded ONCE per 16-col block and reused across up to 4 coactivated tokens).
        kernel void adaptive_q4moe_expand_grouped(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const half *xH [[buffer(2)]],
            device const uchar *qb [[buffer(3)]],
            device const float *sc [[buffer(4)]],
            device const QExpert *experts [[buffer(5)]],
            device const uint *offsets [[buffer(6)]],
            device const uint *sortedSlots [[buffer(7)]],
            device const uint *activeExperts [[buffer(8)]],
            device half *expandedH [[buffer(9)]],
            uint2 tgPos [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint h = tgPos.x * p.sg + simd_id;
            if (h >= p.hidden) return;
            uint e = activeExperts[tgPos.y];
            QExpert b = experts[e];
            uint off = offsets[e];
            uint m = offsets[e + 1u] - off;
            uint upRowB = b.upBytes + h * (p.width >> 1u);
            uint upRowS = b.upScales + h * p.inGroups;
            uint gateRowB = b.gateBytes + h * (p.width >> 1u);
            uint gateRowS = b.gateScales + h * p.inGroups;
            bool useVec = ((p.width & 15u) == 0u && (upRowB & 3u) == 0u && (gateRowB & 3u) == 0u
                && p.group >= 16u && popcount(p.group) == 1u);
            const half4 scaleX = half4(4.0h, 0.25h, 4.0h, 0.25h);

            for (uint base = 0u; base < m; base += 4u) {
                uint tileM = min(4u, m - base);
                uint s[4];
                uint r[4];
                float u[4];
                float v[4];
                for (uint t = 0u; t < tileM; ++t) {
                    s[t] = sortedSlots[off + base + t];
                    r[t] = s[t] / p.k;
                    u[t] = 0.0f;
                    v[t] = 0.0f;
                }
                if (useVec) {
                    uint shift = ctz(p.group >> 4u);
                    uint total16 = p.width >> 4u;
                    uint rowStride4 = p.width >> 2u;
                    device const half4 *x4 = (device const half4 *)xH;
                    device const uchar4 *u4 = (device const uchar4 *)(qb + upRowB);
                    device const uchar4 *g4 = (device const uchar4 *)(qb + gateRowB);
                    for (uint bi = lane; bi < total16; bi += p.lanes) {
                        uint qi = bi << 1u;
                        uint g = bi >> shift;
                        uchar4 ua = u4[qi], ub = u4[qi + 1u];
                        uchar4 ga = g4[qi], gb = g4[qi + 1u];
                        float su = sc[upRowS + g];
                        float sgv = sc[gateRowS + g];
                        uint xi = bi << 2u;
                        for (uint t = 0u; t < tileM; ++t) {
                            uint rBase = r[t] * rowStride4 + xi;
                            half4 x0 = x4[rBase], x1 = x4[rBase + 1u], x2 = x4[rBase + 2u], x3 = x4[rBase + 3u];
                            half4 sm = (x0 + x1) + (x2 + x3);
                            half bias32 = ((sm.x + sm.y) + (sm.z + sm.w)) * 32.0h;
                            x0 *= scaleX; x1 *= scaleX; x2 *= scaleX; x3 *= scaleX;
                            u[t] = fma(float(dot16_q4_h4(x0, x1, x2, x3, bias32, ua, ub)), su, u[t]);
                            v[t] = fma(float(dot16_q4_h4(x0, x1, x2, x3, bias32, ga, gb)), sgv, v[t]);
                        }
                    }
                    for (uint t = 0u; t < tileM; ++t) {
                        u[t] *= 0.25f;
                        v[t] *= 0.25f;
                    }
                } else {
                    for (uint c = lane; c < p.width; c += p.lanes) {
                        uint g = c / p.group;
                        bool hi = (c & 1u) != 0u;
                        float wu = dequant_nibble(uint(qb[upRowB + (c >> 1u)]), hi, sc[upRowS + g]);
                        float wg = dequant_nibble(uint(qb[gateRowB + (c >> 1u)]), hi, sc[gateRowS + g]);
                        for (uint t = 0u; t < tileM; ++t) {
                            float xt = float(xH[r[t] * p.width + c]);
                            u[t] = fma(xt, wu, u[t]);
                            v[t] = fma(xt, wg, v[t]);
                        }
                    }
                }
                for (uint t = 0u; t < tileM; ++t) {
                    float su = simd_sum(u[t]);
                    float sv = simd_sum(v[t]);
                    if (lane == 0u) {
                        su = checked(su, invalid);
                        sv = checked(sv, invalid);
                        float outVal = checked(su * silu(sv), invalid);
                        expandedH[s[t] * p.hidden + h] = half(clamp(outVal, -65504.0f, 65504.0f));
                    }
                }
            }
        }

        // Branchless XOR 0x88 half4 Q4 down grouped, NR=nrDown, TM=4.
        kernel void adaptive_q4moe_down_grouped(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const uchar *qb [[buffer(2)]],
            device const float *sc [[buffer(3)]],
            device const QExpert *experts [[buffer(4)]],
            device const uint *offsets [[buffer(5)]],
            device const uint *sortedSlots [[buffer(6)]],
            device const uint *activeExperts [[buffer(7)]],
            device const half *expandedH [[buffer(8)]],
            device float *slotOut [[buffer(9)]],
            uint2 tgPos [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint out0 = (tgPos.x * p.sg + simd_id) * p.nrDown;
            if (out0 >= p.output) return;
            uint out1 = min(out0 + 1u, p.output - 1u);
            bool has1 = (p.nrDown == 2u) && (out0 + 1u < p.output);
            uint e = activeExperts[tgPos.y];
            QExpert b = experts[e];
            uint off = offsets[e];
            uint m = offsets[e + 1u] - off;
            uint halfRowB = p.hidden >> 1u;
            uint d0B = b.downBytes + out0 * halfRowB;
            uint d0S = b.downScales + out0 * p.hidGroups;
            uint d1B = b.downBytes + out1 * halfRowB;
            uint d1S = b.downScales + out1 * p.hidGroups;
            bool useVec = ((p.hidden & 15u) == 0u && (d0B & 3u) == 0u && (d1B & 3u) == 0u
                && p.group >= 16u && popcount(p.group) == 1u);
            const half4 scaleX = half4(4.0h, 0.25h, 4.0h, 0.25h);

            for (uint base = 0u; base < m; base += 4u) {
                uint tileM = min(4u, m - base);
                uint s[4];
                float a0[4];
                float a1[4];
                for (uint t = 0u; t < tileM; ++t) {
                    s[t] = sortedSlots[off + base + t];
                    a0[t] = 0.0f;
                    a1[t] = 0.0f;
                }
                if (useVec) {
                    uint shift = ctz(p.group >> 4u);
                    uint total16 = p.hidden >> 4u;
                    uint rowStride4 = p.hidden >> 2u;
                    device const half4 *e4 = (device const half4 *)expandedH;
                    device const uchar4 *w0 = (device const uchar4 *)(qb + d0B);
                    device const uchar4 *w1 = (device const uchar4 *)(qb + d1B);
                    for (uint bi = lane; bi < total16; bi += p.lanes) {
                        uint qi = bi << 1u;
                        uint g = bi >> shift;
                        uchar4 pa0 = w0[qi], pb0 = w0[qi + 1u];
                        uchar4 pa1 = has1 ? w1[qi] : pa0;
                        uchar4 pb1 = has1 ? w1[qi + 1u] : pb0;
                        float s0 = sc[d0S + g];
                        float s1 = has1 ? sc[d1S + g] : 0.0f;
                        uint ei = bi << 2u;
                        for (uint t = 0u; t < tileM; ++t) {
                            uint eBase = s[t] * rowStride4 + ei;
                            half4 e0 = e4[eBase], e1 = e4[eBase + 1u], e2 = e4[eBase + 2u], e3 = e4[eBase + 3u];
                            half4 sm = (e0 + e1) + (e2 + e3);
                            half bias32 = ((sm.x + sm.y) + (sm.z + sm.w)) * 32.0h;
                            e0 *= scaleX; e1 *= scaleX; e2 *= scaleX; e3 *= scaleX;
                            a0[t] = fma(float(dot16_q4_h4(e0, e1, e2, e3, bias32, pa0, pb0)), s0, a0[t]);
                            if (has1) {
                                a1[t] = fma(float(dot16_q4_h4(e0, e1, e2, e3, bias32, pa1, pb1)), s1, a1[t]);
                            }
                        }
                    }
                    for (uint t = 0u; t < tileM; ++t) {
                        a0[t] *= 0.25f;
                        a1[t] *= 0.25f;
                    }
                } else {
                    for (uint c = lane; c < p.hidden; c += p.lanes) {
                        uint g = c / p.group;
                        bool hi = (c & 1u) != 0u;
                        float wd0 = dequant_nibble(uint(qb[d0B + (c >> 1u)]), hi, sc[d0S + g]);
                        float wd1 = has1 ? dequant_nibble(uint(qb[d1B + (c >> 1u)]), hi, sc[d1S + g]) : 0.0f;
                        for (uint t = 0u; t < tileM; ++t) {
                            float act = float(expandedH[s[t] * p.hidden + c]);
                            a0[t] = fma(act, wd0, a0[t]);
                            if (has1) a1[t] = fma(act, wd1, a1[t]);
                        }
                    }
                }
                for (uint t = 0u; t < tileM; ++t) {
                    float s0 = simd_sum(a0[t]);
                    if (lane == 0u) slotOut[s[t] * p.output + out0] = checked(s0, invalid);
                    if (has1) {
                        float s1 = simd_sum(a1[t]);
                        if (lane == 0u) slotOut[s[t] * p.output + out1] = checked(s1, invalid);
                    }
                }
            }
        }

        kernel void adaptive_q4moe_combine(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const float *slotOut [[buffer(2)]],
            device const float *mass [[buffer(3)]],
            device float *y [[buffer(4)]],
            uint i [[thread_position_in_grid]]) {
            uint row = i / p.output;
            uint out = i % p.output;
            float value = 0.0f;
            uint slotBase = row * p.k;
            for (uint j = 0u; j < p.k; ++j) {
                uint slot = slotBase + j;
                value += slotOut[slot * p.output + out] * mass[slot];
            }
            y[i] = checked(value, invalid);
        }

        kernel void adaptive_q4moe_combine_f16(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const float *slotOut [[buffer(2)]],
            device const float *mass [[buffer(3)]],
            device half *yH [[buffer(4)]],
            uint i [[thread_position_in_grid]]) {
            uint row = i / p.output;
            uint out = i % p.output;
            float value = 0.0f;
            uint slotBase = row * p.k;
            for (uint j = 0u; j < p.k; ++j) {
                uint slot = slotBase + j;
                value += slotOut[slot * p.output + out] * mass[slot];
            }
            yH[i] = half(clamp(checked(value, invalid), -65504.0f, 65504.0f));
        }

        kernel void adaptive_q4moe_reduce_f16(
            constant QShape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const uchar *qb [[buffer(2)]],
            device const float *sc [[buffer(3)]],
            device const QExpert *experts [[buffer(4)]],
            device const uint *ids [[buffer(5)]],
            device const float *mass [[buffer(6)]],
            device const half *expandedH [[buffer(7)]],
            device half *yH [[buffer(8)]],
            uint2 tgPos [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint out0 = (tgPos.x * p.sg + simd_id) * p.nrDown;
            uint row = tgPos.y;
            if (out0 >= p.output || row >= p.rows) return;
            uint out1 = min(out0 + 1u, p.output - 1u);
            bool has1 = (p.nrDown == 2u) && (out0 + 1u < p.output);
            bool canVecBase = ((p.hidden & 15u) == 0u && p.group >= 16u && popcount(p.group) == 1u);
            uint shift = canVecBase ? ctz(p.group >> 4u) : 0u;
            uint total16 = p.hidden >> 4u;
            uint halfRowB = p.hidden >> 1u;
            const half4 scaleX = half4(4.0h, 0.25h, 4.0h, 0.25h);

            float val0 = 0.0f, val1 = 0.0f;
            for (uint j = 0u; j < p.k; ++j) {
                uint slot = row * p.k + j;
                QExpert b = experts[ids[slot]];
                uint d0B = b.downBytes + out0 * halfRowB;
                uint d0S = b.downScales + out0 * p.hidGroups;
                uint d1B = b.downBytes + out1 * halfRowB;
                uint d1S = b.downScales + out1 * p.hidGroups;
                float a0 = 0.0f, a1 = 0.0f;
                if (canVecBase && (d0B & 3u) == 0u && (d1B & 3u) == 0u) {
                    device const half4 *e4 = (device const half4 *)(expandedH + slot * p.hidden);
                    device const uchar4 *w0 = (device const uchar4 *)(qb + d0B);
                    device const uchar4 *w1 = (device const uchar4 *)(qb + d1B);
                    for (uint bi = lane; bi < total16; bi += p.lanes) {
                        uint ei = bi << 2u;
                        half4 e0 = e4[ei], e1 = e4[ei + 1u], e2 = e4[ei + 2u], e3 = e4[ei + 3u];
                        half4 sm = (e0 + e1) + (e2 + e3);
                        half bias32 = ((sm.x + sm.y) + (sm.z + sm.w)) * 32.0h;
                        e0 *= scaleX; e1 *= scaleX; e2 *= scaleX; e3 *= scaleX;
                        uint qi = bi << 1u;
                        uint g = bi >> shift;
                        a0 = fma(float(dot16_q4_h4(e0, e1, e2, e3, bias32, w0[qi], w0[qi + 1u])), sc[d0S + g], a0);
                        if (has1) {
                            a1 = fma(float(dot16_q4_h4(e0, e1, e2, e3, bias32, w1[qi], w1[qi + 1u])), sc[d1S + g], a1);
                        }
                    }
                    a0 *= 0.25f;
                    a1 *= 0.25f;
                } else {
                    for (uint c = lane; c < p.hidden; c += p.lanes) {
                        float act = float(expandedH[slot * p.hidden + c]);
                        float wd0 = dequant_nibble(uint(qb[d0B + (c >> 1u)]), (c & 1u) != 0u, sc[d0S + c / p.group]);
                        a0 = fma(act, wd0, a0);
                        if (has1) {
                            float wd1 = dequant_nibble(uint(qb[d1B + (c >> 1u)]), (c & 1u) != 0u, sc[d1S + c / p.group]);
                            a1 = fma(act, wd1, a1);
                        }
                    }
                }
                float w = mass[slot];
                val0 += simd_sum(a0) * w;
                if (has1) val1 += simd_sum(a1) * w;
            }
            if (lane == 0u) {
                yH[row * p.output + out0] = half(clamp(checked(val0, invalid), -65504.0f, 65504.0f));
                if (has1) yH[row * p.output + out1] = half(clamp(checked(val1, invalid), -65504.0f, 65504.0f));
            }
        }

        kernel void adaptive_q4moe_residual_add_f16(
            constant uint4 &p [[buffer(0)]],
            device half *residual [[buffer(1)]],
            device const half *moeOut [[buffer(2)]],
            device const half *sharedOut [[buffer(3)]],
            device const float *gateW [[buffer(4)]],
            device const half *norm2 [[buffer(5)]],
            uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint rows = p.x, width = p.y, flags = p.z;
            if (row >= rows) return;
            bool hasShared = (flags & 1u) != 0u;
            bool hasGate = (flags & 2u) != 0u;
            uint base = row * width;
            float s = 1.0f;
            if (hasShared && hasGate) {
                float z = 0.0f;
                for (uint c = lane; c < width; c += 32u) {
                    z = fma(gateW[c], float(norm2[base + c]), z);
                }
                z = simd_sum(z);
                s = 1.0f / (1.0f + exp(-z));
            }
            for (uint c = lane; c < width; c += 32u) {
                uint idx = base + c;
                float v = float(residual[idx]) + float(moeOut[idx]);
                if (hasShared) v += s * float(sharedOut[idx]);
                residual[idx] = half(clamp(v, -65504.0f, 65504.0f));
            }
        }

        // Single-simdgroup fused residual + optional gated shared expert + next RMSNorm.
        // Safe when `norm2` and `normOut` alias because `norm2` is fully read before barrier.
        kernel void adaptive_q4moe_residual_rmsnorm_f16(
            constant uint4 &p [[buffer(0)]],
            device half *residual [[buffer(1)]],
            device const half *moeOut [[buffer(2)]],
            device const half *sharedOut [[buffer(3)]],
            device const float *gateW [[buffer(4)]],
            device const half *norm2 [[buffer(5)]],
            device const float *nextGain [[buffer(6)]],
            device half *normOut [[buffer(7)]],
            uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint rows = p.x, width = p.y, flags = p.z;
            float eps = as_type<float>(p.w);
            if (row >= rows) return;
            bool hasShared = (flags & 1u) != 0u;
            bool hasGate = (flags & 2u) != 0u;
            uint base = row * width;
            float s = 1.0f;
            if (hasShared && hasGate) {
                float z = 0.0f;
                for (uint c = lane; c < width; c += 32u) {
                    z = fma(gateW[c], float(norm2[base + c]), z);
                }
                z = simd_sum(z);
                s = 1.0f / (1.0f + exp(-z));
            }
            threadgroup_barrier(mem_flags::mem_device);
            float localMax = 0.0f;
            for (uint c = lane; c < width; c += 32u) {
                uint idx = base + c;
                float v = float(residual[idx]) + float(moeOut[idx]);
                if (hasShared) v += s * float(sharedOut[idx]);
                half hv = half(clamp(v, -65504.0f, 65504.0f));
                residual[idx] = hv;
                localMax = max(localMax, fabs(float(hv)));
            }
            float scale = max(simd_max(localMax), sqrt(eps));
            float localSum = 0.0f;
            for (uint c = lane; c < width; c += 32u) {
                float fv = float(residual[base + c]) / scale;
                localSum = fma(fv, fv, localSum);
            }
            float factor = rsqrt(simd_sum(localSum) / float(width) + eps / (scale * scale));
            for (uint c = lane; c < width; c += 32u) {
                uint idx = base + c;
                normOut[idx] = half(clamp((float(residual[idx]) / scale) * factor * nextGain[c], -65504.0f, 65504.0f));
            }
        }
        """
}
