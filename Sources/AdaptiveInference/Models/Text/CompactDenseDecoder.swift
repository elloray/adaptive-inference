import Foundation
import Metal

/// Weight storage mode for `CompactDenseDecoder`, eliminating eager FP32 heap
/// inflation so 3B–8B Safetensors models can load within a 12GB iPhone 18 Pro
/// process budget without swapping.
public enum CompactWeightMode: Equatable, Hashable, Sendable {
    /// Zero-copy `mmap -> MTLBuffer` directly from FP16 Safetensors shards on
    /// disk (falls back to compact FP16 GPU buffer when shards are BF16/FP32 or
    /// unaligned). Zero FP32 weight heap allocation.
    case mappedFP16
    /// Streams one projection tensor at a time inside `autoreleasepool` into
    /// GPU-resident 8-bit `ResidentPackedWeights` (~73% smaller than FP32).
    case quantizedQ8(groupSize: Int = 64)
    /// Streams one projection tensor at a time inside `autoreleasepool` into
    /// GPU-resident 4-bit `ResidentPackedWeights` (~85% smaller than FP32).
    case quantizedQ4(groupSize: Int = 64)

    var budgetBytesPerElement: Double {
        switch self {
        case .mappedFP16:
            return 2.0
        case .quantizedQ8(let g):
            return 1.0 + 4.0 / Double(max(1, g))
        case .quantizedQ4(let g):
            return 0.5 + 4.0 / Double(max(1, g))
        }
    }
}

/// Low-memory, zero-FP32-bloat causal decoder targeting iPhone 18 Pro+ (12GB
/// WMCM, A20 Pro Metal 4 GPU NA) and M-series iPads.
///
/// Key differences from eager FP32 `DenseDecoder`:
/// - Token embeddings are read on demand per requested token directly from a
///   demand-paged `mmap` slice (never inflating `[vocabSize, width]` to FP32).
/// - Every transformer projection is either zero-copy `mmap` FP16 or streamed
///   one tensor at a time into GPU-resident Q4/Q8 `ResidentPackedWeights`.
/// - Production decoding runs device-side `MetalLanguageHead` argmax with FP16
///   or INT8 `PagedKV` and `O(1)` speculative rollback.
public final class CompactDenseDecoder: Sendable {
    private enum CompactLinear: Sendable {
        case fp16(lease: ResidentBufferLease, offset: Int, rows: Int, columns: Int, zeroCopy: Bool)
        case packed(ResidentPackedWeights)

        var rows: Int {
            switch self {
            case .fp16(_, _, let rows, _, _): return rows
            case .packed(let w): return w.rows
            }
        }

        var columns: Int {
            switch self {
            case .fp16(_, _, _, let columns, _): return columns
            case .packed(let w): return w.columns
            }
        }

        var residentBytes: Int {
            switch self {
            case .fp16(_, _, let rows, let columns, let zeroCopy):
                return zeroCopy ? 0 : rows * columns * 2
            case .packed(let w):
                return w.bytesBuffer.length + w.scalesBuffer.length
            }
        }

        var mappedBytes: Int {
            switch self {
            case .fp16(_, _, let rows, let columns, let zeroCopy):
                return zeroCopy ? rows * columns * 2 : 0
            case .packed:
                return 0
            }
        }

        var isZeroCopy: Bool {
            if case .fp16(_, _, _, _, let zeroCopy) = self { return zeroCopy }
            return false
        }

        var batchTarget: Metal4MPPExecutor.BatchTarget {
            switch self {
            case .fp16(let lease, let offset, let rows, let columns, _):
                return .fp16(buffer: lease.buffer, offset: offset, rows: rows, columns: columns)
            case .packed(let weights):
                return .packed(weights)
            }
        }

        func project(_ x: Matrix, using mpp: Metal4MPPExecutor) throws -> Matrix {
            switch self {
            case .fp16(let lease, let offset, let rows, let columns, _):
                return try mpp.projectFP16BufferSync(
                    x, weightBuffer: lease.buffer, weightOffset: offset, rows: rows, columns: columns)
            case .packed(let weights):
                return try mpp.projectQuantizedSync(x, weights: weights)
            }
        }
    }

    private struct Block: Sendable {
        let inputScale, postScale: [Float]
        let inputScaleBuf, postScaleBuf: ResidentBufferLease
        let q, k, v: CompactLinear
        let qBias, kBias, vBias: [Float]?
        let qBiasBuf, kBiasBuf, vBiasBuf: ResidentBufferLease?
        let qNorm, kNorm: [Float]?
        let qNormBuf, kNormBuf: ResidentBufferLease?
        let output, gate, up, down: CompactLinear
        let outputBias, gateBias, upBias, downBias: [Float]?
        let outputBiasBuf, gateBiasBuf, upBiasBuf, downBiasBuf: ResidentBufferLease?
    }

    public let identity: String
    public let family: DenseDecoder.Family
    public let attention: Attention
    public let windows: [Int?]
    public let context, width, vocabSize: Int
    public let weightMode: CompactWeightMode
    /// Heap/GPU-allocated weight bytes (excludes demand-paged zero-copy `mmap` weights).
    public let residentWeightBytes: Int
    /// Zero-copy `mmap`-backed weight bytes (virtual demand-paged directly from disk).
    public let mappedWeightBytes: Int
    /// Number of linear projections bound zero-copy from disk without copying.
    public let zeroCopyProjectionCount: Int
    public var layers: Int { blocks.count }
    public var intermediateWidth: Int { blocks[0].up.rows }
    public let eos: Int?
    public let stopTokens: Set<Int>
    /// True when the single-command-buffer GPU-resident pipeline (fused RMSNorm,
    /// RoPE, GPU FP16/INT8 KV, Split-K FlashDecoding, SwiGLU, and device argmax)
    /// is available for this model on the current Metal device.
    public var supportsGPUResidentPipeline: Bool { gpuKernels != nil && attention.width <= 256 }

    let theta, epsilon: Float
    let metal: MetalExecutor
    private let mpp: Metal4MPPExecutor
    private let gpuKernels: CompactGPUKernels?
    private let vocabulary: Vocabulary
    private let embedding: MappedWeightBuffer
    private let headLinear: CompactLinear
    private let gpuHead: MetalLanguageHead
    private let finalScale: [Float]
    private let finalScaleBuf: ResidentBufferLease
    private let blocks: [Block]

    public init(
        at directory: URL,
        mode: CompactWeightMode = .quantizedQ4(),
        metal: MetalExecutor? = nil,
        trustedDigest: String? = nil,
        budget: Int? = nil
    ) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let (config, layout) = try DenseConfiguration.read(AssetInventory.checkedURL(root, "config.json"))
        let executor = try metal ?? MetalExecutor()
        let mppExecutor = try executor.mpp()
        let resolvedBudget = budget ?? SiliconCapabilities.current(device: executor.device)
            .recommendedBudgets(availableBytes: Resources.current().available).stateBudgetBytes * 2
        let parameters = try Parameters(
            at: root, budget: resolvedBudget, compactBytesPerElement: mode.budgetBytesPerElement)
        try require(trustedDigest == nil || trustedDigest == parameters.identity, "unexpected text model digest")

        self.identity = parameters.identity
        self.weightMode = mode
        self.metal = executor
        self.mpp = mppExecutor
        self.gpuKernels = try? CompactGPUKernels(executor)
        self.vocabulary = try Vocabulary(AssetInventory.checkedURL(root, "tokenizer.json"), prepareEncoding: true)

        let g = layout.attention
        self.family = layout.family
        self.attention = g
        self.windows = layout.windows
        self.theta = layout.theta
        self.epsilon = layout.epsilon
        self.eos = config.eos_token_id?.ids.first
        self.stopTokens = Set(config.eos_token_id?.ids ?? [])
        let w = config.hidden_size, f = config.intermediate_size
        self.width = w
        self.context = config.max_position_embeddings
        self.vocabSize = config.vocab_size

        var consumed = Set<String>()
        var residentBytes = 0
        var mappedBytes = 0
        var zeroCopyCount = 0

        func vector(_ name: String, _ expectedWidth: Int) throws -> [Float] {
            consumed.insert(name)
            return try parameters.read(name, [expectedWidth])
        }

        func loadLinear(_ name: String, _ rows: Int, _ columns: Int) throws -> CompactLinear {
            consumed.insert(name)
            guard let loc = parameters.locations[name], loc.shape == [rows, columns] else {
                throw AdaptiveError("missing or mismatched compact linear weight \(name)")
            }
            let linear: CompactLinear
            switch mode {
            case .mappedFP16:
                if loc.dtype == .float16, loc.fileOffset.isMultiple(of: 4),
                    let mapped = try? parameters.mapWeight(name, device: executor.device),
                    let buf = mapped.metalBuffer, mapped.byteOffset.isMultiple(of: 4)
                {
                    linear = .fp16(
                        lease: executor.leaseResident(buf), offset: mapped.byteOffset,
                        rows: rows, columns: columns, zeroCopy: true)
                } else {
                    linear = try autoreleasepool {
                        let floats = try parameters.read(name, [rows, columns])
                        let halves = floats.map(Float16.init)
                        try require(halves.allSatisfy(\.isFinite), "weight overflowed float16 range for \(name)")
                        let buf = try executor.copy(halves)
                        return .fp16(
                            lease: executor.leaseResident(buf), offset: 0,
                            rows: rows, columns: columns, zeroCopy: false)
                    }
                }
            case .quantizedQ8(let groupSize):
                linear = try autoreleasepool {
                    let mat = try parameters.matrix(name, rows, columns)
                    let packed = try PackedWeights(mat, bits: 8, groupSize: min(max(1, groupSize), columns))
                    return .packed(try packed.prepareResident(on: executor))
                }
            case .quantizedQ4(let groupSize):
                linear = try autoreleasepool {
                    let mat = try parameters.matrix(name, rows, columns)
                    let packed = try PackedWeights(mat, bits: 4, groupSize: min(max(1, groupSize), columns))
                    return .packed(try packed.prepareResident(on: executor))
                }
            }
            residentBytes += linear.residentBytes
            mappedBytes += linear.mappedBytes
            if linear.isZeroCopy { zeroCopyCount += 1 }
            return linear
        }

        // Demand-paged embedding table: 0 bytes of FP32 heap allocation.
        // When `tie_word_embeddings == true` without a separate `lm_head.weight`
        // under `.mappedFP16`, map ONCE with `executor.device` and share the
        // exact mapping across embedding, `headLinear`, and `gpuHead`.
        consumed.insert("model.embed_tokens.weight")
        guard let embLoc = parameters.locations["model.embed_tokens.weight"],
            embLoc.shape == [config.vocab_size, w]
        else { throw AdaptiveError("invalid embedding weight shape") }
        let tiedToEmbeddingOnly = config.tie_word_embeddings == true && !parameters.names.contains("lm_head.weight")
        let canShareTiedFP16 = tiedToEmbeddingOnly && mode == .mappedFP16
            && embLoc.dtype == .float16 && embLoc.fileOffset.isMultiple(of: 4)
        let mappedEmbedding = try parameters.mapWeight(
            "model.embed_tokens.weight", device: canShareTiedFP16 ? executor.device : nil)
        self.embedding = mappedEmbedding
        mappedBytes += mappedEmbedding.byteCount

        let headName: String
        if config.tie_word_embeddings == true {
            if parameters.names.contains("lm_head.weight") {
                consumed.insert("lm_head.weight")
                let tiedMapped = try parameters.mapWeight("lm_head.weight", device: nil)
                try require(
                    tiedMapped.shape == mappedEmbedding.shape && tiedMapped.dtype == mappedEmbedding.dtype,
                    "tied token head shape/dtype differs from embeddings")
                let matches: Bool = tiedMapped.withUnsafeBytes { a in
                    mappedEmbedding.withUnsafeBytes { b in
                        a.count == b.count && memcmp(a.baseAddress!, b.baseAddress!, a.count) == 0
                    }
                }
                try require(matches, "tied token head differs from embeddings")
                headName = "lm_head.weight"
            } else {
                headName = "model.embed_tokens.weight"
            }
        } else {
            headName = "lm_head.weight"
        }

        let normScale = try vector("model.norm.weight", w)
        self.finalScale = normScale
        func residentVector(_ values: [Float]) throws -> ResidentBufferLease {
            executor.leaseResident(try executor.copy(values))
        }
        func optionalResidentVector(_ values: [Float]?) throws -> ResidentBufferLease? {
            guard let values else { return nil }
            return try residentVector(values)
        }
        self.finalScaleBuf = try residentVector(normScale)

        // Load vocabulary head once and share the exact GPU allocation with `MetalLanguageHead`
        // so large vocabularies (e.g., 152K tokens) are never duplicated in unified memory.
        let headLin: CompactLinear
        if canShareTiedFP16, let sharedBuf = mappedEmbedding.metalBuffer,
            mappedEmbedding.byteOffset.isMultiple(of: 4)
        {
            headLin = .fp16(
                lease: executor.leaseResident(sharedBuf), offset: mappedEmbedding.byteOffset,
                rows: config.vocab_size, columns: w, zeroCopy: true)
            zeroCopyCount += 1
        } else {
            headLin = try loadLinear(headName, config.vocab_size, w)
        }
        self.headLinear = headLin
        switch headLin {
        case .fp16(let lease, let offset, let rows, let cols, let zeroCopy):
            self.gpuHead = try MetalLanguageHead(
                residentFP16Lease: lease, offset: offset, vocabSize: rows, width: cols,
                zeroCopyMapped: zeroCopy, finalScale: normScale, epsilon: layout.epsilon, metal: executor)
        case .packed(let packedHead):
            if packedHead.bits == 8 || (packedHead.bits == 4 && w >= 8) {
                self.gpuHead = try MetalLanguageHead(
                    residentPackedHead: packedHead, finalScale: normScale, epsilon: layout.epsilon,
                    metal: executor)
            } else {
                self.gpuHead = try autoreleasepool {
                    let headMat = try parameters.matrix(headName, config.vocab_size, w)
                    return try MetalLanguageHead(
                        head: headMat, finalScale: normScale, epsilon: layout.epsilon,
                        metal: executor, quantized4Bit: false)
                }
            }
        }

        var loadedBlocks = [Block]()
        loadedBlocks.reserveCapacity(config.num_hidden_layers)
        for i in 0..<config.num_hidden_layers {
            let prefix = "model.layers.\(i)."
            func linear(_ id: String, _ rows: Int, _ cols: Int) throws -> CompactLinear {
                try loadLinear(prefix + id + ".weight", rows, cols)
            }
            func bias(_ id: String, _ width: Int, _ enabled: Bool) throws -> [Float]? {
                try enabled ? vector(prefix + id + ".bias", width) : nil
            }
            let inScale = try vector(prefix + "input_layernorm.weight", w)
            let pScale = try vector(prefix + "post_attention_layernorm.weight", w)
            let qW = try linear("self_attn.q_proj", g.queryWidth, w)
            let kW = try linear("self_attn.k_proj", g.kvWidth, w)
            let vW = try linear("self_attn.v_proj", g.kvWidth, w)
            let qB = try bias("self_attn.q_proj", g.queryWidth, layout.qkvBias)
            let kB = try bias("self_attn.k_proj", g.kvWidth, layout.qkvBias)
            let vB = try bias("self_attn.v_proj", g.kvWidth, layout.qkvBias)
            let qN = layout.headNorm ? try vector(prefix + "self_attn.q_norm.weight", g.width) : nil
            let kN = layout.headNorm ? try vector(prefix + "self_attn.k_norm.weight", g.width) : nil
            let oB = try bias("self_attn.o_proj", w, layout.outputBias)
            let gB = try bias("mlp.gate_proj", f, layout.mlpBias)
            let uB = try bias("mlp.up_proj", f, layout.mlpBias)
            let dB = try bias("mlp.down_proj", w, layout.mlpBias)
            loadedBlocks.append(try Block(
                inputScale: inScale,
                postScale: pScale,
                inputScaleBuf: residentVector(inScale),
                postScaleBuf: residentVector(pScale),
                q: qW, k: kW, v: vW,
                qBias: qB, kBias: kB, vBias: vB,
                qBiasBuf: optionalResidentVector(qB),
                kBiasBuf: optionalResidentVector(kB),
                vBiasBuf: optionalResidentVector(vB),
                qNorm: qN, kNorm: kN,
                qNormBuf: optionalResidentVector(qN),
                kNormBuf: optionalResidentVector(kN),
                output: linear("self_attn.o_proj", w, g.queryWidth),
                gate: linear("mlp.gate_proj", f, w),
                up: linear("mlp.up_proj", f, w),
                down: linear("mlp.down_proj", w, f),
                outputBias: oB, gateBias: gB, upBias: uB, downBias: dB,
                outputBiasBuf: optionalResidentVector(oB),
                gateBiasBuf: optionalResidentVector(gB),
                upBiasBuf: optionalResidentVector(uB),
                downBiasBuf: optionalResidentVector(dB)))
        }
        try require(consumed == parameters.names, "unexpected compact dense decoder parameters")
        self.blocks = loadedBlocks
        self.residentWeightBytes = residentBytes
        self.mappedWeightBytes = mappedBytes
        self.zeroCopyProjectionCount = zeroCopyCount
    }

    public func tokenize(_ text: String) throws -> [Int] { try vocabulary.encodeWords(text) }
    public func text(_ ids: [Int]) throws -> String { try vocabulary.decode(ids, skipSpecial: true) }

    /// On-demand embedding lookup reading ONLY the requested token rows directly
    /// from the `mmap`-backed safetensors file (zero full-table heap allocation).
    func embed(_ ids: [Int]) throws -> Matrix {
        try require(
            !ids.isEmpty && ids.count <= context && ids.allSatisfy { (0..<vocabSize).contains($0) },
            "invalid compact embedding indices")
        var out = [Float](repeating: 0, count: try product([ids.count, width]))
        try embedding.withUnsafeBytes { raw in
            for (rowIndex, token) in ids.enumerated() {
                let dstBase = rowIndex * width
                switch embedding.dtype {
                case .float16:
                    let srcByte = token * width * 2
                    for c in 0..<width {
                        out[dstBase + c] = Float(raw.loadUnaligned(fromByteOffset: srcByte + c * 2, as: Float16.self))
                    }
                case .bfloat16:
                    let srcByte = token * width * 2
                    for c in 0..<width {
                        let bits = raw.loadUnaligned(fromByteOffset: srcByte + c * 2, as: UInt16.self)
                        out[dstBase + c] = Float(bitPattern: UInt32(bits) << 16)
                    }
                case .float32:
                    let srcByte = token * width * 4
                    for c in 0..<width {
                        out[dstBase + c] = raw.loadUnaligned(fromByteOffset: srcByte + c * 4, as: Float.self)
                    }
                default:
                    throw AdaptiveError("unsupported compact embedding dtype \(embedding.dtype)")
                }
            }
        }
        return try Matrix(rows: ids.count, columns: width, out)
    }

    func logits(_ x: Matrix) throws -> Matrix {
        let last = try x.taking(x.rows - 1..<x.rows).rmsNorm(gain: finalScale, epsilon: epsilon)
        return try headLinear.project(last, using: mpp)
    }

    func allLogits(_ x: Matrix) throws -> Matrix {
        let normed = try x.rmsNorm(gain: finalScale, epsilon: epsilon)
        return try headLinear.project(normed, using: mpp)
    }

    /// Device-side GPU argmax over the final hidden row with zero vocab-sized CPU readback.
    func nextToken(from hidden: Matrix) async throws -> (token: Int, logit: Float) {
        try await gpuHead.nextToken(from: hidden)
    }

    private func positioned(_ x: Matrix, bias: [Float]?, gain: [Float]?, start: Int) throws -> Matrix {
        var y = bias != nil ? try x.adding(bias!) : x
        if let gain { y = try y.normalize(.headRMSNorm, scale: gain, offset: nil, epsilon: epsilon) }
        return try y.rotated(start: start, width: attention.width, theta: theta)
    }

    private func addOptionalBias(_ x: Matrix, _ bias: [Float]?) throws -> Matrix {
        guard let bias else { return x }
        return try x.adding(bias)
    }

    /// Encodes and runs all transformer layers completely GPU-resident (zero
    /// per-layer CPU↔GPU round-trips). When `includeArgmax` is true, also encodes
    /// final RMSNorm + `lm_head` + parallel GPU argmax inside the exact same
    /// `MTLCommandBuffer`, reading back only 8 bytes `(token, logit)`.
    private func runGPUResident(
        _ ids: [Int], at start: Int, kv: [CompactGPUKVLayer], includeArgmax: Bool
    ) async throws -> (hidden: Matrix?, argmax: (token: Int, logit: Float)?, commandBuffers: Int) {
        guard let kernels = gpuKernels, attention.width <= 256 else {
            throw AdmissionFailure.unavailable
        }
        try require(
            !ids.isEmpty && start >= 0 && ids.count <= context - start
                && ids.allSatisfy { (0..<vocabSize).contains($0) }
                && kv.count == blocks.count,
            "invalid GPU-resident compact request")
        for layerKV in kv {
            try require(layerKV.length == start, "inconsistent GPU KV layer position")
            try layerKV.ensureCapacity(for: start + ids.count)
        }
        // If a sliding-window layer has span < ids.count, chunk prefill by minSpan so
        // attention never reads overwritten history slots.
        let minSpan = kv.map(\.span).min() ?? ids.count
        if ids.count > minSpan {
            var offset = 0
            var totalCB = 0
            var collectedHidden = [Float]()
            var finalArgmax: (token: Int, logit: Float)? = nil
            while offset < ids.count {
                let end = min(ids.count, offset + minSpan)
                let slice = Array(ids[offset..<end])
                let isLast = end == ids.count
                let sub = try await runGPUResident(
                    slice, at: start + offset, kv: kv, includeArgmax: includeArgmax && isLast)
                totalCB += sub.commandBuffers
                if !includeArgmax, let h = sub.hidden {
                    collectedHidden.append(contentsOf: h.elements)
                }
                if isLast { finalArgmax = sub.argmax }
                offset = end
            }
            let merged = includeArgmax ? nil : try Matrix(rows: ids.count, columns: width, collectedHidden)
            return (merged, finalArgmax, totalCB)
        }

        let rows = ids.count
        let hiddenElems = try product([rows, width])
        let qElems = try product([rows, attention.queryWidth])
        let kvElems = try product([rows, attention.kvWidth])
        let ffnElems = try product([rows, intermediateWidth])

        let xPool = try metal.acquirePooledBuffer(bytes: try product([hiddenElems, 2]))
        let embedded = try embed(ids)
        let xHalfPtr = xPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<hiddenElems { xHalfPtr[i] = Metal4MPPExecutor.clampHalf(embedded.elements[i]) }

        let normPool = try metal.acquirePooledBuffer(bytes: try product([hiddenElems, 2]))
        let qPool = try metal.acquirePooledBuffer(bytes: try product([qElems, 2]))
        let kPool = try metal.acquirePooledBuffer(bytes: try product([kvElems, 2]))
        let vPool = try metal.acquirePooledBuffer(bytes: try product([kvElems, 2]))
        let attnPool = try metal.acquirePooledBuffer(bytes: try product([qElems, 2]))
        let projPool = try metal.acquirePooledBuffer(bytes: try product([hiddenElems, 2]))
        let gatePool = try metal.acquirePooledBuffer(bytes: try product([ffnElems, 2]))
        let upPool = try metal.acquirePooledBuffer(bytes: try product([ffnElems, 2]))
        let ffnPool = try metal.acquirePooledBuffer(bytes: try product([ffnElems, 2]))
        let scratch = [xPool, normPool, qPool, kPool, vPool, attnPool, projPool, gatePool, upPool, ffnPool]

        let finalValPool = includeArgmax ? try metal.acquirePooledBuffer(bytes: 4) : nil
        let finalIdPool = includeArgmax ? try metal.acquirePooledBuffer(bytes: 4) : nil

        // Under 120Hz ProMotion UI GPU contention, chunk layers into smaller command
        // buffers so WindowServer / SpringBoard can preempt without dropping frames.
        let chunkLayers = GPUContentionMonitor.shared.isContended() ? 8 : blocks.count
        var layerIndex = 0
        var cbCount = 0

        while layerIndex < blocks.count {
            try Task.checkCancellation()
            let chunkEnd = min(blocks.count, layerIndex + max(1, chunkLayers))
            let isFinalChunk = chunkEnd == blocks.count
            let command = try metal.commandBuffer()
            var chunkInFlight = scratch
            if let finalValPool { chunkInFlight.append(finalValPool) }
            if let finalIdPool { chunkInFlight.append(finalIdPool) }

            for idx in layerIndex..<chunkEnd {
                let layer = blocks[idx]
                // 1. Input RMSNorm -> normPool
                try kernels.encodeRMSNorm(
                    on: command, input: xPool.buffer, gain: layer.inputScaleBuf.buffer,
                    output: normPool.buffer, rows: rows, width: width, epsilon: epsilon)
                // 2. Q / K / V projections
                try mpp.encodeProjection(
                    on: command, input: normPool.buffer, rows: rows, target: layer.q.batchTarget,
                    output: qPool.buffer, inFlight: &chunkInFlight)
                try mpp.encodeProjection(
                    on: command, input: normPool.buffer, rows: rows, target: layer.k.batchTarget,
                    output: kPool.buffer, inFlight: &chunkInFlight)
                try mpp.encodeProjection(
                    on: command, input: normPool.buffer, rows: rows, target: layer.v.batchTarget,
                    output: vPool.buffer, inFlight: &chunkInFlight)
                // 3. Fused Bias + Head-RMSNorm + RoPE (Q/K) & optional V bias
                try kernels.encodeBiasHeadNormRope(
                    on: command, buffer: qPool.buffer, bias: layer.qBiasBuf?.buffer,
                    headGain: layer.qNormBuf?.buffer, rows: rows, heads: attention.heads,
                    headDim: attention.width, start: start, theta: theta, epsilon: epsilon,
                    applyRope: true)
                try kernels.encodeBiasHeadNormRope(
                    on: command, buffer: kPool.buffer, bias: layer.kBiasBuf?.buffer,
                    headGain: layer.kNormBuf?.buffer, rows: rows, heads: attention.kvHeads,
                    headDim: attention.width, start: start, theta: theta, epsilon: epsilon,
                    applyRope: true)
                if let vBiasBuf = layer.vBiasBuf?.buffer {
                    try kernels.encodeBiasHeadNormRope(
                        on: command, buffer: vPool.buffer, bias: vBiasBuf, headGain: nil,
                        rows: rows, heads: attention.kvHeads, headDim: attention.width,
                        start: start, theta: theta, epsilon: epsilon, applyRope: false)
                }
                // 4. Causal Attention (or Split-K FlashDecoding for long contexts) + KV Append
                try kernels.encodeAttentionAndAppend(
                    on: command, metal: metal, q: qPool.buffer, k: kPool.buffer, v: vPool.buffer,
                    out: attnPool.buffer, layerKV: kv[idx], attention: attention,
                    start: start, rows: rows, inFlight: &chunkInFlight)
                // 5. Output projection + bias + residual add into xPool
                try mpp.encodeProjection(
                    on: command, input: attnPool.buffer, rows: rows, target: layer.output.batchTarget,
                    output: projPool.buffer, inFlight: &chunkInFlight)
                try kernels.encodeBiasResidual(
                    on: command, residual: xPool.buffer, delta: projPool.buffer,
                    bias: layer.outputBiasBuf?.buffer, rows: rows, width: width)
                // 6. Post-attention RMSNorm -> normPool
                try kernels.encodeRMSNorm(
                    on: command, input: xPool.buffer, gain: layer.postScaleBuf.buffer,
                    output: normPool.buffer, rows: rows, width: width, epsilon: epsilon)
                // 7. Gate & Up projections + fused SwiGLU
                try mpp.encodeProjection(
                    on: command, input: normPool.buffer, rows: rows, target: layer.gate.batchTarget,
                    output: gatePool.buffer, inFlight: &chunkInFlight)
                try mpp.encodeProjection(
                    on: command, input: normPool.buffer, rows: rows, target: layer.up.batchTarget,
                    output: upPool.buffer, inFlight: &chunkInFlight)
                try kernels.encodeSwiGLU(
                    on: command, gate: gatePool.buffer, up: upPool.buffer,
                    gateBias: layer.gateBiasBuf?.buffer, upBias: layer.upBiasBuf?.buffer,
                    output: ffnPool.buffer, rows: rows, width: intermediateWidth)
                // 8. Down projection + bias + residual add into xPool
                try mpp.encodeProjection(
                    on: command, input: ffnPool.buffer, rows: rows, target: layer.down.batchTarget,
                    output: projPool.buffer, inFlight: &chunkInFlight)
                try kernels.encodeBiasResidual(
                    on: command, residual: xPool.buffer, delta: projPool.buffer,
                    bias: layer.downBiasBuf?.buffer, rows: rows, width: width)
            }

            if isFinalChunk && includeArgmax, let outVal = finalValPool, let outId = finalIdPool {
                // Fuse final RMSNorm + lm_head + device-side parallel argmax into the SAME command buffer!
                let lastRowOffset = (rows - 1) * width * 2
                try kernels.encodeRMSNorm(
                    on: command, input: xPool.buffer, inputOffset: lastRowOffset,
                    gain: finalScaleBuf.buffer, output: normPool.buffer, outputOffset: 0,
                    rows: 1, width: width, epsilon: epsilon)
                try mpp.encodeLMHeadArgmax(
                    on: command, hidden: normPool.buffer, hiddenOffset: 0,
                    target: headLinear.batchTarget, outVal: outVal.buffer, outId: outId.buffer,
                    inFlight: &chunkInFlight)
            }

            for pool in chunkInFlight { pool.markInFlight(on: command) }
            try await metal.finishAsync(command)
            cbCount += 1
            for idx in layerIndex..<chunkEnd {
                kv[idx].commitLength(start + rows)
            }
            layerIndex = chunkEnd
        }

        if includeArgmax, let outVal = finalValPool, let outId = finalIdPool {
            let token = Int(outId.buffer.contents().load(as: UInt32.self))
            let logit = outVal.buffer.contents().load(as: Float.self)
            return withExtendedLifetime((scratch, outVal, outId)) { (nil, (token, logit), cbCount) }
        }

        let outPtr = xPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        var out = [Float](repeating: 0, count: hiddenElems)
        for i in 0..<hiddenElems { out[i] = Float(outPtr[i]) }
        let matrix = try withExtendedLifetime(scratch) { try Matrix(rows: rows, columns: width, out) }
        return (matrix, nil, cbCount)
    }

    func stepGPU(_ ids: [Int], at start: Int, kv: [CompactGPUKVLayer]) async throws -> (hidden: Matrix, commandBuffers: Int) {
        let res = try await runGPUResident(ids, at: start, kv: kv, includeArgmax: false)
        guard let hidden = res.hidden else { throw AdaptiveError("missing GPU hidden output") }
        return (hidden, res.commandBuffers)
    }

    func stepNextTokenGPU(_ ids: [Int], at start: Int, kv: [CompactGPUKVLayer]) async throws -> (token: Int, logit: Float, commandBuffers: Int) {
        let res = try await runGPUResident(ids, at: start, kv: kv, includeArgmax: true)
        guard let hit = res.argmax else { throw AdaptiveError("missing GPU argmax output") }
        return (hit.token, hit.logit, res.commandBuffers)
    }

    func stepHidden(_ ids: [Int], at start: Int, pages: [PagedKV]) throws -> Matrix {
        try require(
            !ids.isEmpty && start >= 0 && ids.count <= context - start
                && ids.allSatisfy { (0..<vocabSize).contains($0) }, "invalid compact text request")
        var x = try embed(ids)
        for (index, layer) in blocks.enumerated() {
            try Task.checkCancellation()
            let norm = try x.rmsNorm(gain: layer.inputScale, epsilon: epsilon)
            // Batch Q/K/V into ONE FP16 upload and ONE GPU command buffer.
            let qkv = try mpp.projectBatchSync(
                norm, targets: [layer.q.batchTarget, layer.k.batchTarget, layer.v.batchTarget])
            let q = try positioned(qkv[0], bias: layer.qBias, gain: layer.qNorm, start: start)
            let k = try positioned(qkv[1], bias: layer.kBias, gain: layer.kNorm, start: start)
            let v = try addOptionalBias(qkv[2], layer.vBias)

            let layerState = pages[index]
            try require(layerState.length == start, "inconsistent compact layer position")
            let attended =
                try start == 0
                ? layerState.prefill(query: q, key: k, value: v)
                : layerState.decode(query: q, key: k, value: v)

            let oProj = try addOptionalBias(layer.output.project(attended, using: mpp), layer.outputBias)
            x = try x.combine(oProj, +)

            let post = try x.rmsNorm(gain: layer.postScale, epsilon: epsilon)
            // Batch gate/up into ONE FP16 upload and ONE GPU command buffer.
            let gateUp = try mpp.projectBatchSync(post, targets: [layer.gate.batchTarget, layer.up.batchTarget])
            let gate = try addOptionalBias(gateUp[0], layer.gateBias).silu()
            let up = try addOptionalBias(gateUp[1], layer.upBias)
            let hidden = try gate.combine(up, *)
            let down = try addOptionalBias(layer.down.project(hidden, using: mpp), layer.downBias)
            x = try x.combine(down, +)
        }
        return x
    }

    public func session(
        precision: KVStoragePrecision = .float16, pageSize: Int = 16, budget: MemoryBudget? = nil,
        gpuResident: Bool = true
    ) throws -> CompactTextSession {
        try CompactTextSession(
            model: self, pageSize: pageSize,
            budget: budget ?? MemoryBudget(bytes: Resources.current().available / 2),
            precision: precision,
            gpuResident: gpuResident && supportsGPUResidentPipeline)
    }

    /// End-to-end greedy generation using zero-FP32-bloat weights, FP16/INT8
    /// KV cache, and single-command-buffer GPU-resident execution + argmax.
    public func generate(
        _ prompt: Prompt, kvPrecision: KVStoragePrecision = .float16, budget: MemoryBudget? = nil,
        gpuResident: Bool = true
    ) async throws -> Generation {
        try require(
            !prompt.tokens.isEmpty && prompt.maximum > 0
                && prompt.tokens.count <= context
                && prompt.maximum - 1 <= context - prompt.tokens.count
                && prompt.tokens.allSatisfy { (0..<vocabSize).contains($0) },
            "invalid compact generation prompt")
        let useGPU = gpuResident && supportsGPUResidentPipeline
        let session = try self.session(precision: kvPrecision, budget: budget, gpuResident: useGPU)
        let prefillStart = ContinuousClock.now
        var token: Int
        if useGPU {
            (token, _) = try await session.prefillNextToken(prompt.tokens)
        } else {
            let firstHidden = try await session.prefillHidden(prompt.tokens)
            (token, _) = try await nextToken(from: firstHidden)
        }
        let prefillMS = milliseconds(.now - prefillStart)

        var output = [Int]()
        output.reserveCapacity(prompt.maximum)
        var decodeMS = [Double]()
        decodeMS.reserveCapacity(max(0, prompt.maximum - 1))

        for step in 0..<prompt.maximum {
            try Task.checkCancellation()
            output.append(token)
            if stopTokens.contains(token) || step + 1 == prompt.maximum { break }
            let tick = ContinuousClock.now
            if useGPU {
                (token, _) = try await session.decodeNextToken(token)
            } else {
                let hidden = try await session.decodeHidden(token)
                (token, _) = try await nextToken(from: hidden)
            }
            decodeMS.append(milliseconds(.now - tick))
        }
        return Generation(
            tokens: output, text: try text(output), prefillMS: prefillMS, decodeMS: decodeMS,
            residency: nil, transfers: [], continuation: nil, routingMS: 0)
    }
}

/// Stateful KV-cached session for `CompactDenseDecoder` with `O(1)` rollback,
/// single-command-buffer GPU-resident execution, and ANE↔GPU KV handoff.
public actor CompactTextSession {
    private let model: CompactDenseDecoder
    public let precision: KVStoragePrecision
    public let isGPUResident: Bool
    private let cpuCache: [PagedKV]?
    private let gpuCache: [CompactGPUKVLayer]?
    public private(set) var position = 0
    public private(set) var valid = false
    /// Total Metal command buffers submitted by this session's GPU-resident pipeline.
    public private(set) var gpuCommandBuffersSubmitted = 0

    init(
        model: CompactDenseDecoder, pageSize: Int, budget: MemoryBudget,
        precision: KVStoragePrecision = .float16, gpuResident: Bool = true
    ) throws {
        self.model = model
        self.precision = precision
        let useGPU = gpuResident && model.supportsGPUResidentPipeline
        self.isGPUResident = useGPU
        if useGPU {
            self.cpuCache = nil
            self.gpuCache = try model.windows.map { window in
                try CompactGPUKVLayer(
                    attention: model.attention, limit: model.context, window: window,
                    precision: precision, metal: model.metal, budget: budget)
            }
        } else {
            self.gpuCache = nil
            self.cpuCache = try model.windows.map { window in
                try PagedKV(
                    attention: model.attention, pageSize: pageSize, limit: model.context,
                    budget: budget, window: window, precision: precision)
            }
        }
    }

    public func reset() {
        if let cpuCache { for page in cpuCache { page.reset() } }
        if let gpuCache { for layer in gpuCache { layer.reset() } }
        position = 0
        valid = false
    }

    public func canRollback(to targetPosition: Int) -> Bool {
        guard valid && targetPosition >= 0 && targetPosition <= position else { return false }
        if let gpuCache {
            return gpuCache.allSatisfy { $0.canRollback(to: targetPosition) }
        }
        return cpuCache?.allSatisfy { $0.canRollback(to: targetPosition) } ?? false
    }

    public func rollback(to targetPosition: Int) throws {
        try require(valid && targetPosition >= 0 && targetPosition <= position, "invalid compact rollback target")
        if let gpuCache {
            try require(
                gpuCache.allSatisfy { $0.canRollback(to: targetPosition) },
                "sliding-window GPU KV layer wrapped; full prefill required")
            for layer in gpuCache { try layer.rollback(to: targetPosition) }
        } else if let cpuCache {
            try require(
                cpuCache.allSatisfy { $0.canRollback(to: targetPosition) },
                "sliding-window KV layer wrapped; full prefill required")
            for page in cpuCache { try page.rollback(to: targetPosition) }
        }
        position = targetPosition
        if targetPosition == 0 { valid = false }
    }

    /// Imports prefilled per-layer KV tensors (`[length * kvWidth]` each) produced
    /// by an ANE/Core AI prefill engine so decoding continues seamlessly on Metal 4 GPU.
    public func importPrefilledKV(keys: [[Float]], values: [[Float]], length: Int) throws {
        try require(
            keys.count == model.layers && values.count == model.layers
                && length > 0 && length <= model.context,
            "invalid prefilled KV handoff dimensions")
        reset()
        if let gpuCache {
            for idx in 0..<model.layers {
                try gpuCache[idx].importKV(keys: keys[idx], values: values[idx], rows: length)
            }
        } else if let cpuCache {
            let kvWidth = model.attention.kvWidth
            for idx in 0..<model.layers {
                let kMat = try Matrix(rows: length, columns: kvWidth, keys[idx])
                let vMat = try Matrix(rows: length, columns: kvWidth, values[idx])
                let dummyQ = try Matrix(
                    rows: length, columns: model.attention.queryWidth,
                    [Float](repeating: 0, count: try product([length, model.attention.queryWidth])))
                _ = try cpuCache[idx].prefill(query: dummyQ, key: kMat, value: vMat)
            }
        }
        position = length
        valid = true
    }

    /// Exports retained per-layer KV tensors (`[retainedRows * kvWidth]` each)
    /// from GPU KV memory for verification or cross-device migration.
    public func exportGPUKV() throws -> (keys: [[Float]], values: [[Float]], length: Int) {
        guard let gpuCache else { throw AdaptiveError("session is not GPU-resident") }
        var keys = [[Float]]()
        var values = [[Float]]()
        keys.reserveCapacity(gpuCache.count)
        values.reserveCapacity(gpuCache.count)
        for layer in gpuCache {
            let exported = try layer.exportKV()
            keys.append(exported.keys)
            values.append(exported.values)
        }
        return (keys, values, position)
    }

    /// Single-command-buffer GPU prefill + device-side `lm_head` argmax.
    public func prefillNextToken(_ ids: [Int]) async throws -> (token: Int, logit: Float) {
        try require(
            !ids.isEmpty && ids.count <= model.context && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt")
        reset()
        if let gpuCache {
            do {
                let res = try await model.stepNextTokenGPU(ids, at: 0, kv: gpuCache)
                gpuCommandBuffersSubmitted += res.commandBuffers
                position = ids.count
                valid = true
                return (res.token, res.logit)
            } catch {
                reset()
                throw error
            }
        }
        let hidden = try await applyHidden(ids)
        return try await model.nextToken(from: hidden)
    }

    /// Single-command-buffer GPU decode + device-side `lm_head` argmax.
    public func decodeNextToken(_ token: Int) async throws -> (token: Int, logit: Float) {
        try require(
            valid && position < model.context && (0..<model.vocabSize).contains(token), "decode rejected")
        if let gpuCache {
            do {
                let res = try await model.stepNextTokenGPU([token], at: position, kv: gpuCache)
                gpuCommandBuffersSubmitted += res.commandBuffers
                position += 1
                valid = true
                return (res.token, res.logit)
            } catch {
                if gpuCache.contains(where: { $0.length != position }) {
                    valid = false
                    reset()
                    throw AdaptiveError("partial compact GPU KV write, prefill again. \(error)")
                }
                throw error
            }
        }
        let hidden = try await applyHidden([token])
        return try await model.nextToken(from: hidden)
    }

    public func prefillHidden(_ ids: [Int]) async throws -> Matrix {
        try require(
            !ids.isEmpty && ids.count <= model.context && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt")
        reset()
        return try await applyHidden(ids)
    }

    public func decodeHidden(_ token: Int) async throws -> Matrix {
        try require(
            valid && position < model.context && (0..<model.vocabSize).contains(token), "decode rejected")
        return try await applyHidden([token])
    }

    public func decodeBatchHidden(_ ids: [Int]) async throws -> Matrix {
        try require(
            valid && position > 0 && !ids.isEmpty && ids.count <= model.context - position
                && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "batch decode rejected")
        return try await applyHidden(ids)
    }

    public func prefill(_ ids: [Int]) async throws -> Matrix {
        try model.logits(await prefillHidden(ids))
    }

    public func decode(_ token: Int) async throws -> Matrix {
        try model.logits(await decodeHidden(token))
    }

    public func decodeBatch(_ ids: [Int]) async throws -> Matrix {
        try model.logits(await decodeBatchHidden(ids))
    }

    public func prefillAllLogits(_ ids: [Int]) async throws -> Matrix {
        try model.allLogits(await prefillHidden(ids))
    }

    public func decodeBatchAllLogits(_ ids: [Int]) async throws -> Matrix {
        try model.allLogits(await decodeBatchHidden(ids))
    }

    private func applyHidden(_ ids: [Int]) async throws -> Matrix {
        if let gpuCache {
            do {
                let res = try await model.stepGPU(ids, at: position, kv: gpuCache)
                gpuCommandBuffersSubmitted += res.commandBuffers
                position += ids.count
                valid = true
                return res.hidden
            } catch {
                if gpuCache.contains(where: { $0.length != position }) {
                    valid = false
                    reset()
                    throw AdaptiveError("partial compact GPU KV write, prefill again. \(error)")
                }
                throw error
            }
        }
        guard let cpuCache else { throw AdaptiveError("missing compact KV cache") }
        do {
            let hidden = try model.stepHidden(ids, at: position, pages: cpuCache)
            position += ids.count
            valid = true
            return hidden
        } catch {
            if cpuCache.contains(where: { $0.length != position }) {
                valid = false
                for page in cpuCache { page.invalidate() }
                throw AdaptiveError("partial compact KV write, prefill again. \(error)")
            }
            throw error
        }
    }
}

/// Stateful KV-cached speculative draft adapter backed by `CompactDenseDecoder`.
public actor CompactSpeculativeDraft: SpeculativeDraftModel {
    public nonisolated let backend: Backend
    private let model: CompactDenseDecoder
    private let session: CompactTextSession
    private var cachedTokens = [Int]()
    private var lastLogits: [Float]?
    public private(set) var totalTokensComputed = 0
    public private(set) var rollbackCount = 0

    public init(
        model: CompactDenseDecoder, precision: KVStoragePrecision = .float16,
        pageSize: Int = 16, budget: MemoryBudget? = nil, backend: Backend = .metal
    ) throws {
        self.model = model
        self.backend = backend
        self.session = try model.session(precision: precision, pageSize: pageSize, budget: budget)
    }

    public func reset() async {
        await session.reset()
        cachedTokens.removeAll()
        lastLogits = nil
    }

    private static func argmax(_ row: [Float]) throws -> Int {
        guard let best = row.indices.max(by: {
            row[$0] == row[$1] ? $0 > $1 : row[$0] < row[$1]
        }) else { throw AdaptiveError("empty compact draft logits") }
        return best
    }

    public func propose(prefix: [Int], count: Int) async throws -> [Int] {
        try require(!prefix.isEmpty && count >= 0, "invalid compact draft request")
        guard count > 0, prefix.count < model.context else { return [] }

        var lcp = 0
        let limit = min(cachedTokens.count, prefix.count)
        while lcp < limit && cachedTokens[lcp] == prefix[lcp] { lcp += 1 }

        var currentLogits: [Float]
        if lcp == prefix.count && cachedTokens.count == prefix.count, let saved = lastLogits {
            currentLogits = saved
        } else {
            do {
                let keep = min(lcp, prefix.count - 1)
                if keep > 0, await session.canRollback(to: keep) {
                    if keep < cachedTokens.count { rollbackCount += 1 }
                    try await session.rollback(to: keep)
                    cachedTokens = Array(cachedTokens.prefix(keep))
                    lastLogits = nil
                    let suffix = Array(prefix[keep...])
                    let mat = try await session.decodeBatch(suffix)
                    totalTokensComputed += suffix.count
                    currentLogits = mat.elements
                } else {
                    cachedTokens.removeAll()
                    lastLogits = nil
                    let mat = try await session.prefill(prefix)
                    totalTokensComputed += prefix.count
                    currentLogits = mat.elements
                }
                cachedTokens = prefix
                lastLogits = currentLogits
            } catch {
                cachedTokens.removeAll()
                lastLogits = nil
                await session.reset()
                throw error
            }
        }

        var proposals = [Int]()
        proposals.reserveCapacity(count)
        let maxSteps = min(count, model.context - cachedTokens.count)
        do {
            for step in 0..<maxSteps {
                try Task.checkCancellation()
                let next = try Self.argmax(currentLogits)
                proposals.append(next)
                if step + 1 < maxSteps && cachedTokens.count < model.context {
                    let mat = try await session.decode(next)
                    totalTokensComputed += 1
                    cachedTokens.append(next)
                    currentLogits = mat.elements
                    lastLogits = currentLogits
                }
            }
        } catch {
            cachedTokens.removeAll()
            lastLogits = nil
            await session.reset()
            throw error
        }
        return proposals
    }
}

/// Stateful KV-cached speculative target verifier backed by `CompactDenseDecoder`.
public actor CompactSpeculativeTarget: SpeculativeTargetModel {
    public nonisolated let backend: Backend
    public nonisolated let stopTokens: Set<Int>
    private let model: CompactDenseDecoder
    private let session: CompactTextSession
    private var cachedTokens = [Int]()
    public private(set) var totalTokensComputed = 0
    public private(set) var rollbackCount = 0

    public init(
        model: CompactDenseDecoder, precision: KVStoragePrecision = .float16,
        pageSize: Int = 16, budget: MemoryBudget? = nil, backend: Backend = .metal
    ) throws {
        self.model = model
        self.stopTokens = model.stopTokens
        self.backend = backend
        self.session = try model.session(precision: precision, pageSize: pageSize, budget: budget)
    }

    public func reset() async {
        await session.reset()
        cachedTokens.removeAll()
    }

    public func verifyBatch(prefix: [Int], draftTokens: [Int]) async throws -> [[Float]] {
        try require(!prefix.isEmpty, "empty compact speculative prefix")
        let full = prefix + draftTokens
        try require(full.count <= model.context, "compact speculative verification exceeds context limit")

        var lcp = 0
        let commonLimit = min(cachedTokens.count, prefix.count)
        while lcp < commonLimit && cachedTokens[lcp] == prefix[lcp] { lcp += 1 }

        let keep = min(lcp, prefix.count - 1)
        let neededCount = draftTokens.count + 1
        let vocab = model.vocabSize
        let logitsMatrix: Matrix
        do {
            if keep > 0, await session.canRollback(to: keep) {
                if keep < cachedTokens.count { rollbackCount += 1 }
                try await session.rollback(to: keep)
                cachedTokens = Array(cachedTokens.prefix(keep))
                let suffix = Array(full[keep...])
                logitsMatrix = try await session.decodeBatchAllLogits(suffix)
                totalTokensComputed += suffix.count
            } else {
                cachedTokens.removeAll()
                logitsMatrix = try await session.prefillAllLogits(full)
                totalTokensComputed += full.count
            }
            cachedTokens = full
        } catch {
            cachedTokens.removeAll()
            await session.reset()
            throw error
        }

        let startRow = logitsMatrix.rows - neededCount
        try require(startRow >= 0 && logitsMatrix.columns == vocab, "unexpected compact batch logits shape")
        var rows = [[Float]]()
        rows.reserveCapacity(neededCount)
        for r in startRow..<logitsMatrix.rows {
            let offset = r * vocab
            rows.append(Array(logitsMatrix.elements[offset..<(offset + vocab)]))
        }
        return rows
    }
}

public extension DenseDecoder {
    /// Opens a low-memory `CompactDenseDecoder` (zero-copy `mmap` FP16 or
    /// streaming Q4/Q8 GPU quantization) without inflating all layers to FP32.
    static func openCompact(
        at directory: URL,
        mode: CompactWeightMode = .quantizedQ4(),
        metal: MetalExecutor? = nil,
        trustedDigest: String? = nil,
        budget: Int? = nil
    ) throws -> CompactDenseDecoder {
        try CompactDenseDecoder(
            at: directory, mode: mode, metal: metal, trustedDigest: trustedDigest, budget: budget)
    }
}

public extension CompactDenseDecoder {
    static func makeSpeculativeDecoder(
        draft: CompactDenseDecoder,
        target: CompactDenseDecoder,
        kvPrecision: KVStoragePrecision = .float16,
        maxDraftTokens: Int = 5,
        resources: @escaping @Sendable () -> Resources = { .current() }
    ) throws -> HeterogeneousSpeculativeDecoder<CompactSpeculativeDraft, CompactSpeculativeTarget> {
        let draftAdapter = try CompactSpeculativeDraft(model: draft, precision: kvPrecision)
        let targetAdapter = try CompactSpeculativeTarget(model: target, precision: kvPrecision)
        return try HeterogeneousSpeculativeDecoder(
            draft: draftAdapter, target: targetAdapter,
            maxDraftTokens: maxDraftTokens, resources: resources)
    }
}
