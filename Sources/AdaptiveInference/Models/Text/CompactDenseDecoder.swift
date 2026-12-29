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
    enum CompactLinear: Sendable {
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
                return w.zeroCopyMapped ? 0 : (w.bytesLength + w.scalesLength)
            }
        }

        var mappedBytes: Int {
            switch self {
            case .fp16(_, _, let rows, let columns, let zeroCopy):
                return zeroCopy ? rows * columns * 2 : 0
            case .packed(let w):
                return w.zeroCopyMapped ? (w.bytesLength + w.scalesLength) : 0
            }
        }

        var isZeroCopy: Bool {
            switch self {
            case .fp16(_, _, _, _, let zeroCopy): return zeroCopy
            case .packed(let w): return w.zeroCopyMapped
            }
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

    enum QKVLinear: Sendable {
        case separate(q: CompactLinear, k: CompactLinear, v: CompactLinear)
        case fused(CompactLinear)
    }

    enum GateUpLinear: Sendable {
        case separate(gate: CompactLinear, up: CompactLinear)
        case fused(CompactLinear)
    }

    struct Block: Sendable {
        let inputScale, postScale: [Float]
        let inputScaleBuf, postScaleBuf: ResidentBufferLease
        let qkv: QKVLinear
        let qBias, kBias, vBias: [Float]?
        let qBiasBuf, kBiasBuf, vBiasBuf: ResidentBufferLease?
        let qNorm, kNorm: [Float]?
        let qNormBuf, kNormBuf: ResidentBufferLease?
        let output: CompactLinear
        let gateUp: GateUpLinear
        let down: CompactLinear
        let outputBias, gateBias, upBias, downBias: [Float]?
        let outputBiasBuf, gateBiasBuf, upBiasBuf, downBiasBuf: ResidentBufferLease?
    }

    public let identity: String
    public let family: DenseDecoder.Family
    public let attention: Attention
    public let windows: [Int?]
    public let context, width, vocabSize: Int
    public let intermediateWidth: Int
    public let weightMode: CompactWeightMode
    /// Heap/GPU-allocated weight bytes (excludes demand-paged zero-copy `mmap` weights).
    public let residentWeightBytes: Int
    /// Zero-copy `mmap`-backed weight bytes (virtual demand-paged directly from disk).
    public let mappedWeightBytes: Int
    /// Number of linear projections bound zero-copy from disk without copying.
    public let zeroCopyProjectionCount: Int
    /// True when quantized Q4/Q8 weights were loaded zero-copy directly from an on-disk `.aqpack` cache.
    public let loadedFromWeightCache: Bool
    public var layers: Int { blocks.count }
    public let eos: Int?
    public let stopTokens: Set<Int>
    /// True when the single-encoder GPU-resident pipeline (fused RMSNorm,
    /// fused QKV/GateUp, RoPE, GPU FP16/INT8 KV, Split-K FlashDecoding, SwiGLU,
    /// and device argmax) is available for this model on the current Metal device.
    public var supportsGPUResidentPipeline: Bool { gpuKernels != nil && attention.width <= 256 }

    let theta, epsilon: Float
    let metal: MetalExecutor
    let mpp: Metal4MPPExecutor
    let gpuKernels: CompactGPUKernels?
    let vocabulary: Vocabulary
    let embedding: MappedWeightBuffer
    let headLinear: CompactLinear
    private let gpuHead: MetalLanguageHead
    private let finalScale: [Float]
    let finalScaleBuf: ResidentBufferLease
    let blocks: [Block]

    /// True when the zero-copy `mmap` embedding table is GPU-mapped so multiple
    /// greedy decode steps can execute autonomously inside ONE `MTLCommandBuffer`.
    public var supportsAutonomousGPUDecode: Bool {
        supportsGPUResidentPipeline
            && embedding.metalBuffer != nil
            && embedding.byteOffset.isMultiple(of: 4)
            && (embedding.dtype == .float16 || embedding.dtype == .bfloat16 || embedding.dtype == .float32)
    }

    public init(
        at directory: URL,
        mode: CompactWeightMode = .quantizedQ4(),
        metal: MetalExecutor? = nil,
        trustedDigest: String? = nil,
        budget: Int? = nil,
        weightCache: CompactWeightCache? = .shared
    ) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let (config, layout) = try DenseConfiguration.read(AssetInventory.checkedURL(root, "config.json"))
        let executor = try metal ?? MetalExecutor()
        let mppExecutor = try executor.mpp()
        let resolvedBudget = budget ?? SiliconCapabilities.current(device: executor.device)
            .recommendedBudgets(availableBytes: Resources.current().available).stateBudgetBytes * 2
        let parameters = try Parameters(
            at: root, budget: resolvedBudget, compactBytesPerElement: mode.budgetBytesPerElement,
            fileDigestCache: trustedDigest == nil ? weightCache : nil)
        try require(trustedDigest == nil || trustedDigest == parameters.identity, "unexpected text model digest")

        self.identity = parameters.identity
        self.weightMode = mode
        self.metal = executor
        self.mpp = mppExecutor
        self.gpuKernels = try? executor.compactKernels()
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
        self.intermediateWidth = f
        self.context = config.max_position_embeddings
        self.vocabSize = config.vocab_size

        var consumed = Set<String>()
        var residentBytes = 0
        var mappedBytes = 0
        var zeroCopyCount = 0

        func account(_ linear: CompactLinear) -> CompactLinear {
            residentBytes += linear.residentBytes
            mappedBytes += linear.mappedBytes
            if linear.isZeroCopy { zeroCopyCount += 1 }
            return linear
        }

        func vector(_ name: String, _ expectedWidth: Int) throws -> [Float] {
            consumed.insert(name)
            return try parameters.read(name, [expectedWidth])
        }

        func checkLocation(_ name: String, _ rows: Int, _ cols: Int) throws {
            consumed.insert(name)
            guard let loc = parameters.locations[name], loc.shape == [rows, cols] else {
                throw AdaptiveError("missing or mismatched compact linear weight \(name)")
            }
        }

        // Demand-paged embedding table: 0 bytes of FP32 heap allocation.
        consumed.insert("model.embed_tokens.weight")
        guard let embLoc = parameters.locations["model.embed_tokens.weight"],
            embLoc.shape == [config.vocab_size, w]
        else { throw AdaptiveError("invalid embedding weight shape") }
        let tiedToEmbeddingOnly = config.tie_word_embeddings == true && !parameters.names.contains("lm_head.weight")
        let canShareTiedFP16 = tiedToEmbeddingOnly && mode == .mappedFP16
            && embLoc.dtype == .float16 && embLoc.fileOffset.isMultiple(of: 4)
        // Always wrap the zero-copy `mmap` embedding slice in an `MTLBuffer` when
        // 4-byte aligned (0 extra RAM) so GPU-autonomous multi-token decode can
        // fetch token embeddings directly on GPU with zero CPU round-trips.
        let canMapEmbeddingToGPU = embLoc.fileOffset.isMultiple(of: 4)
            && (embLoc.dtype == .float16 || embLoc.dtype == .bfloat16 || embLoc.dtype == .float32)
        let mappedEmbedding = try parameters.mapWeight(
            "model.embed_tokens.weight", device: (canShareTiedFP16 || canMapEmbeddingToGPU) ? executor.device : nil)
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

        // Quantization mode & `.aqpack` zero-copy weight cache setup.
        let quantSpec: (bits: Int, groupSize: Int, fuse: Bool, modeKey: String)?
        switch mode {
        case .mappedFP16:
            quantSpec = nil
        case .quantizedQ8(let groupSize):
            let gs = min(max(1, groupSize), min(w, min(g.queryWidth, f)))
            quantSpec = (8, gs, true, "q8-g\(groupSize)-fused-v1")
        case .quantizedQ4(let groupSize):
            let gs = min(max(1, groupSize), min(w, min(g.queryWidth, f)))
            let fuse = w.isMultiple(of: 2)
            quantSpec = (4, gs, fuse, "q4-g\(groupSize)-\(fuse ? "fused" : "sep")-v1")
        }

        var cachedWeights: [String: ResidentPackedWeights]? = nil
        var cacheHit = false

        if let spec = quantSpec {
            let requestedGroup: Int
            switch mode {
            case .quantizedQ8(let gs), .quantizedQ4(let gs): requestedGroup = max(1, gs)
            case .mappedFP16: requestedGroup = 64
            }
            func groupFor(_ cols: Int) -> Int { min(requestedGroup, cols) }

            var descriptors = [CompactWeightCache.TensorDescriptor]()
            descriptors.reserveCapacity(1 + config.num_hidden_layers * (spec.fuse ? 4 : 7))
            descriptors.append(.init(
                name: "lm_head", rows: config.vocab_size, columns: w,
                bits: spec.bits, groupSize: groupFor(w)))
            for i in 0..<config.num_hidden_layers {
                let p = "L\(i)."
                if spec.fuse {
                    descriptors.append(.init(
                        name: p + "qkv", rows: g.queryWidth + 2 * g.kvWidth, columns: w,
                        bits: spec.bits, groupSize: groupFor(w)))
                    descriptors.append(.init(
                        name: p + "o", rows: w, columns: g.queryWidth,
                        bits: spec.bits, groupSize: groupFor(g.queryWidth)))
                    descriptors.append(.init(
                        name: p + "gateUp", rows: 2 * f, columns: w,
                        bits: spec.bits, groupSize: groupFor(w)))
                    descriptors.append(.init(
                        name: p + "down", rows: w, columns: f,
                        bits: spec.bits, groupSize: groupFor(f)))
                } else {
                    descriptors.append(.init(name: p + "q", rows: g.queryWidth, columns: w, bits: spec.bits, groupSize: groupFor(w)))
                    descriptors.append(.init(name: p + "k", rows: g.kvWidth, columns: w, bits: spec.bits, groupSize: groupFor(w)))
                    descriptors.append(.init(name: p + "v", rows: g.kvWidth, columns: w, bits: spec.bits, groupSize: groupFor(w)))
                    descriptors.append(.init(name: p + "o", rows: w, columns: g.queryWidth, bits: spec.bits, groupSize: groupFor(g.queryWidth)))
                    descriptors.append(.init(name: p + "gate", rows: f, columns: w, bits: spec.bits, groupSize: groupFor(w)))
                    descriptors.append(.init(name: p + "up", rows: f, columns: w, bits: spec.bits, groupSize: groupFor(w)))
                    descriptors.append(.init(name: p + "down", rows: w, columns: f, bits: spec.bits, groupSize: groupFor(f)))
                }
            }

            func validateCached(_ map: [String: ResidentPackedWeights]) -> Bool {
                guard map.count == descriptors.count else { return false }
                for d in descriptors {
                    guard let entry = map[d.name],
                        entry.rows == d.rows, entry.columns == d.columns,
                        entry.bits == d.bits, entry.groupSize == d.groupSize
                    else { return false }
                }
                return true
            }

            if let cache = weightCache,
                let loaded = cache.loadZeroCopy(identity: parameters.identity, modeKey: spec.modeKey, on: executor),
                validateCached(loaded)
            {
                cachedWeights = loaded
                cacheHit = true
            } else if let cache = weightCache {
                // Validate source safetensors shapes before streaming into `.aqpack`.
                try checkLocation(headName, config.vocab_size, w)
                for i in 0..<config.num_hidden_layers {
                    let prefix = "model.layers.\(i)."
                    try checkLocation(prefix + "self_attn.q_proj.weight", g.queryWidth, w)
                    try checkLocation(prefix + "self_attn.k_proj.weight", g.kvWidth, w)
                    try checkLocation(prefix + "self_attn.v_proj.weight", g.kvWidth, w)
                    try checkLocation(prefix + "self_attn.o_proj.weight", w, g.queryWidth)
                    try checkLocation(prefix + "mlp.gate_proj.weight", f, w)
                    try checkLocation(prefix + "mlp.up_proj.weight", f, w)
                    try checkLocation(prefix + "mlp.down_proj.weight", w, f)
                }
                // Stream-quantize one tensor at a time directly into the zero-copy `.aqpack` archive.
                let producedOK: Bool = (try? {
                    try cache.saveStreaming(
                        identity: parameters.identity, modeKey: spec.modeKey, descriptors: descriptors
                    ) { desc in
                        if desc.name == "lm_head" {
                            let mat = try parameters.matrix(headName, config.vocab_size, w)
                            return try PackedWeights(mat, bits: desc.bits, groupSize: desc.groupSize)
                        }
                        let parts = desc.name.split(separator: ".", maxSplits: 1)
                        let layerIdx = Int(parts[0].dropFirst())!
                        let kind = String(parts[1])
                        let prefix = "model.layers.\(layerIdx)."
                        switch kind {
                        case "qkv":
                            let qP = try PackedWeights(
                                try parameters.matrix(prefix + "self_attn.q_proj.weight", g.queryWidth, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                            let kP = try PackedWeights(
                                try parameters.matrix(prefix + "self_attn.k_proj.weight", g.kvWidth, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                            let vP = try PackedWeights(
                                try parameters.matrix(prefix + "self_attn.v_proj.weight", g.kvWidth, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                            return try PackedWeights.concatenateRowWise([qP, kP, vP])
                        case "gateUp":
                            let gP = try PackedWeights(
                                try parameters.matrix(prefix + "mlp.gate_proj.weight", f, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                            let uP = try PackedWeights(
                                try parameters.matrix(prefix + "mlp.up_proj.weight", f, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                            return try PackedWeights.concatenateRowWise([gP, uP])
                        case "q":
                            return try PackedWeights(
                                try parameters.matrix(prefix + "self_attn.q_proj.weight", g.queryWidth, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                        case "k":
                            return try PackedWeights(
                                try parameters.matrix(prefix + "self_attn.k_proj.weight", g.kvWidth, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                        case "v":
                            return try PackedWeights(
                                try parameters.matrix(prefix + "self_attn.v_proj.weight", g.kvWidth, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                        case "o":
                            return try PackedWeights(
                                try parameters.matrix(prefix + "self_attn.o_proj.weight", w, g.queryWidth),
                                bits: desc.bits, groupSize: desc.groupSize)
                        case "gate":
                            return try PackedWeights(
                                try parameters.matrix(prefix + "mlp.gate_proj.weight", f, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                        case "up":
                            return try PackedWeights(
                                try parameters.matrix(prefix + "mlp.up_proj.weight", f, w),
                                bits: desc.bits, groupSize: desc.groupSize)
                        case "down":
                            return try PackedWeights(
                                try parameters.matrix(prefix + "mlp.down_proj.weight", w, f),
                                bits: desc.bits, groupSize: desc.groupSize)
                        default:
                            throw AdaptiveError("unknown .aqpack tensor \(desc.name)")
                        }
                    }
                    return true
                }()) ?? false
                if producedOK,
                    let loaded = cache.loadZeroCopy(identity: parameters.identity, modeKey: spec.modeKey, on: executor),
                    validateCached(loaded)
                {
                    cachedWeights = loaded
                }
            }
        }
        self.loadedFromWeightCache = cacheHit

        func loadLinear(_ name: String, _ rows: Int, _ columns: Int) throws -> CompactLinear {
            try checkLocation(name, rows, columns)
            guard let loc = parameters.locations[name] else {
                throw AdaptiveError("missing compact linear weight \(name)")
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
            return account(linear)
        }

        func loadFusedQuantized(
            names: [(String, Int)], columns: Int, bits: Int, requestedGroup: Int
        ) throws -> CompactLinear {
            for (n, r) in names { try checkLocation(n, r, columns) }
            let linear: CompactLinear = try autoreleasepool {
                let gs = min(max(1, requestedGroup), columns)
                let parts = try names.map { (n, r) in
                    try PackedWeights(try parameters.matrix(n, r, columns), bits: bits, groupSize: gs)
                }
                return .packed(try ResidentPackedWeights.concatenateRowWise(parts, on: executor))
            }
            return account(linear)
        }

        // Load vocabulary head once and share the exact GPU allocation with `MetalLanguageHead`
        // so large vocabularies (e.g., 152K tokens) are never duplicated in unified memory.
        let headLin: CompactLinear
        if let cachedHead = cachedWeights?["lm_head"] {
            try checkLocation(headName, config.vocab_size, w)
            headLin = account(.packed(cachedHead))
        } else if canShareTiedFP16, let sharedBuf = mappedEmbedding.metalBuffer,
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
            let cp = "L\(i)."
            func linear(_ id: String, _ rows: Int, _ cols: Int, cacheKey: String? = nil) throws -> CompactLinear {
                if let key = cacheKey, let hit = cachedWeights?[key] {
                    try checkLocation(prefix + id + ".weight", rows, cols)
                    return account(.packed(hit))
                }
                return try loadLinear(prefix + id + ".weight", rows, cols)
            }
            func bias(_ id: String, _ width: Int, _ enabled: Bool) throws -> [Float]? {
                try enabled ? vector(prefix + id + ".bias", width) : nil
            }
            let inScale = try vector(prefix + "input_layernorm.weight", w)
            let pScale = try vector(prefix + "post_attention_layernorm.weight", w)

            let qkvLin: QKVLinear
            if let hit = cachedWeights?[cp + "qkv"] {
                try checkLocation(prefix + "self_attn.q_proj.weight", g.queryWidth, w)
                try checkLocation(prefix + "self_attn.k_proj.weight", g.kvWidth, w)
                try checkLocation(prefix + "self_attn.v_proj.weight", g.kvWidth, w)
                qkvLin = .fused(account(.packed(hit)))
            } else if let spec = quantSpec, spec.fuse {
                let reqGroup: Int
                switch mode {
                case .quantizedQ8(let gs), .quantizedQ4(let gs): reqGroup = gs
                case .mappedFP16: reqGroup = 64
                }
                qkvLin = .fused(try loadFusedQuantized(
                    names: [
                        (prefix + "self_attn.q_proj.weight", g.queryWidth),
                        (prefix + "self_attn.k_proj.weight", g.kvWidth),
                        (prefix + "self_attn.v_proj.weight", g.kvWidth),
                    ],
                    columns: w, bits: spec.bits, requestedGroup: reqGroup))
            } else {
                qkvLin = .separate(
                    q: try linear("self_attn.q_proj", g.queryWidth, w, cacheKey: cp + "q"),
                    k: try linear("self_attn.k_proj", g.kvWidth, w, cacheKey: cp + "k"),
                    v: try linear("self_attn.v_proj", g.kvWidth, w, cacheKey: cp + "v"))
            }

            let gateUpLin: GateUpLinear
            if let hit = cachedWeights?[cp + "gateUp"] {
                try checkLocation(prefix + "mlp.gate_proj.weight", f, w)
                try checkLocation(prefix + "mlp.up_proj.weight", f, w)
                gateUpLin = .fused(account(.packed(hit)))
            } else if let spec = quantSpec, spec.fuse {
                let reqGroup: Int
                switch mode {
                case .quantizedQ8(let gs), .quantizedQ4(let gs): reqGroup = gs
                case .mappedFP16: reqGroup = 64
                }
                gateUpLin = .fused(try loadFusedQuantized(
                    names: [
                        (prefix + "mlp.gate_proj.weight", f),
                        (prefix + "mlp.up_proj.weight", f),
                    ],
                    columns: w, bits: spec.bits, requestedGroup: reqGroup))
            } else {
                gateUpLin = .separate(
                    gate: try linear("mlp.gate_proj", f, w, cacheKey: cp + "gate"),
                    up: try linear("mlp.up_proj", f, w, cacheKey: cp + "up"))
            }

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
                qkv: qkvLin,
                qBias: qB, kBias: kB, vBias: vB,
                qBiasBuf: optionalResidentVector(qB),
                kBiasBuf: optionalResidentVector(kB),
                vBiasBuf: optionalResidentVector(vB),
                qNorm: qN, kNorm: kN,
                qNormBuf: optionalResidentVector(qN),
                kNormBuf: optionalResidentVector(kN),
                output: linear("self_attn.o_proj", w, g.queryWidth, cacheKey: cp + "o"),
                gateUp: gateUpLin,
                down: linear("mlp.down_proj", w, f, cacheKey: cp + "down"),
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

    func makeGPUScratch() throws -> CompactGPUScratch {
        let groups = mpp.lmHeadArgmaxGroups(vocabSize: vocabSize, target: headLinear.batchTarget)
        return try CompactGPUScratch(
            metal: metal, width: width, attention: attention,
            intermediateWidth: intermediateWidth, argmaxGroups: groups)
    }

    public func tokenize(_ text: String) throws -> [Int] { try vocabulary.encodeWords(text) }
    public func text(_ ids: [Int]) throws -> String { try vocabulary.decode(ids, skipSpecial: true) }

    /// Zero-intermediate-allocation embedding lookup reading requested token rows
    /// directly from the `mmap`-backed safetensors table into GPU FP16 memory.
    func embedIntoFP16(_ ids: [Int], destination: UnsafeMutablePointer<Float16>) throws {
        try require(
            !ids.isEmpty && ids.count <= context && ids.allSatisfy { (0..<vocabSize).contains($0) },
            "invalid compact embedding indices")
        try embedding.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { throw AdaptiveError("empty compact embedding") }
            for (rowIndex, token) in ids.enumerated() {
                let dst = destination + rowIndex * width
                switch embedding.dtype {
                case .float16:
                    memcpy(dst, base.advanced(by: token * width * 2), width * 2)
                case .bfloat16:
                    let srcByte = token * width * 2
                    for c in 0..<width {
                        let bits = raw.loadUnaligned(fromByteOffset: srcByte + c * 2, as: UInt16.self)
                        dst[c] = Metal4MPPExecutor.clampHalf(Float(bitPattern: UInt32(bits) << 16))
                    }
                case .float32:
                    let srcByte = token * width * 4
                    for c in 0..<width {
                        dst[c] = Metal4MPPExecutor.clampHalf(
                            raw.loadUnaligned(fromByteOffset: srcByte + c * 4, as: Float.self))
                    }
                default:
                    throw AdaptiveError("unsupported compact embedding dtype \(embedding.dtype)")
                }
            }
        }
    }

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

    private enum GPUResidentOutput {
        case hidden
        case argmax
        case lastLogits
        case allArgmax
    }

    /// Encodes and runs all transformer layers completely GPU-resident onto ONE
    /// SINGLE `MTLComputeCommandEncoder` per `MTLCommandBuffer` using persistent
    /// `CompactGPUScratch` (zero per-token allocations, zero pool mutex locks,
    /// zero per-layer encoder switches).
    private func runGPUResident(
        _ ids: [Int], at start: Int, kv: [CompactGPUKVLayer],
        scratch: CompactGPUScratch, output: GPUResidentOutput
    ) async throws -> (
        hidden: Matrix?, argmax: (token: Int, logit: Float)?, lastLogits: [Float]?,
        allArgmax: [Int]?, commandBuffers: Int
    ) {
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
            var collectedArgmax = [Int]()
            var finalArgmax: (token: Int, logit: Float)? = nil
            var finalLogits: [Float]? = nil
            while offset < ids.count {
                let end = min(ids.count, offset + minSpan)
                let slice = Array(ids[offset..<end])
                let isLast = end == ids.count
                let subOutput: GPUResidentOutput = output == .allArgmax ? .allArgmax : (isLast ? output : .hidden)
                let sub = try await runGPUResident(
                    slice, at: start + offset, kv: kv, scratch: scratch, output: subOutput)
                totalCB += sub.commandBuffers
                if output == .hidden, let h = sub.hidden {
                    collectedHidden.append(contentsOf: h.elements)
                }
                if output == .allArgmax, let a = sub.allArgmax {
                    collectedArgmax.append(contentsOf: a)
                }
                if isLast {
                    finalArgmax = sub.argmax
                    finalLogits = sub.lastLogits
                }
                offset = end
            }
            let merged = output == .hidden ? try Matrix(rows: ids.count, columns: width, collectedHidden) : nil
            return (merged, finalArgmax, finalLogits, output == .allArgmax ? collectedArgmax : nil, totalCB)
        }

        let rows = ids.count
        let hiddenElems = try product([rows, width])
        scratch.waitIfInFlight()
        try scratch.ensureCapacity(rows: rows)
        if output == .allArgmax { try scratch.ensureBatchArgmaxCapacity(rows: rows) }
        let logitsBuf = output == .lastLogits ? try scratch.ensureLogitsBuffer(vocabSize: vocabSize) : nil

        let xHalfPtr = scratch.xBuf.contents().assumingMemoryBound(to: Float16.self)
        try embedIntoFP16(ids, destination: xHalfPtr)

        let qBytes = attention.queryWidth * 2
        let kvBytes = attention.kvWidth * 2
        let chunkLayers = GPUContentionMonitor.shared.isContended() ? 8 : blocks.count
        var layerIndex = 0
        var cbCount = 0

        while layerIndex < blocks.count {
            try Task.checkCancellation()
            let chunkEnd = min(blocks.count, layerIndex + max(1, chunkLayers))
            let isFinalChunk = chunkEnd == blocks.count
            let command = try metal.commandBuffer()
            guard let encoder = command.makeComputeCommandEncoder() else {
                throw AdaptiveError("no single-encoder GPU compute encoder")
            }

            do {
                if layerIndex == 0 {
                    try kernels.encodeRMSNorm(
                        on: encoder, input: scratch.xBuf, gain: blocks[0].inputScaleBuf.buffer,
                        output: scratch.normBuf, rows: rows, width: width, epsilon: epsilon)
                }

                for idx in layerIndex..<chunkEnd {
                    try encodeLayer(
                        on: encoder, kernels: kernels, idx: idx, rows: rows, start: start,
                        kvLayer: kv[idx], scratch: scratch, qBytes: qBytes, kvBytes: kvBytes,
                        fuseFinalNorm: (idx + 1 == blocks.count && output != .hidden))
                }

                if isFinalChunk {
                    let lastRowOffset = (rows - 1) * width * 2
                    switch output {
                    case .hidden:
                        break
                    case .argmax:
                        try mpp.encodeLMHeadArgmax(
                            on: encoder, hidden: scratch.normBuf, hiddenOffset: lastRowOffset,
                            target: headLinear.batchTarget,
                            partialVals: scratch.partialValsBuf, partialIds: scratch.partialIdsBuf,
                            outVal: scratch.finalValBuf, outId: scratch.finalIdBuf)
                    case .lastLogits:
                        if let logitsBuf {
                            try mpp.encodeProjection(
                                on: encoder, input: scratch.normBuf, inputOffset: lastRowOffset, rows: 1,
                                target: headLinear.batchTarget, output: logitsBuf, outputOffset: 0)
                        }
                    case .allArgmax:
                        try mpp.encodeLMHeadArgmaxBatch(
                            on: encoder, hidden: scratch.normBuf, hiddenOffset: 0, rows: rows,
                            target: headLinear.batchTarget,
                            partialVals: scratch.batchPartialValsBuf, partialIds: scratch.batchPartialIdsBuf,
                            outIds: scratch.batchOutIdsBuf)
                    }
                }
                encoder.endEncoding()
            } catch {
                encoder.endEncoding()
                throw error
            }

            scratch.lastSubmittedCommand = command
            try await metal.finishAsync(command)
            scratch.lastSubmittedCommand = nil
            cbCount += 1
            for idx in layerIndex..<chunkEnd {
                kv[idx].commitLength(start + rows)
            }
            layerIndex = chunkEnd
        }

        switch output {
        case .argmax:
            let token = Int(scratch.finalIdBuf.contents().load(as: UInt32.self))
            let logit = scratch.finalValBuf.contents().load(as: Float.self)
            return (nil, (token, logit), nil, nil, cbCount)
        case .lastLogits:
            guard let logitsBuf else { throw AdaptiveError("missing GPU logits buffer") }
            let ptr = logitsBuf.contents().assumingMemoryBound(to: Float16.self)
            var out = [Float](repeating: 0, count: vocabSize)
            for i in 0..<vocabSize { out[i] = Float(ptr[i]) }
            return (nil, nil, out, nil, cbCount)
        case .allArgmax:
            let ptr = scratch.batchOutIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
            var idsOut = [Int]()
            idsOut.reserveCapacity(rows)
            for r in 0..<rows { idsOut.append(Int(ptr[r])) }
            return (nil, nil, nil, idsOut, cbCount)
        case .hidden:
            let outPtr = scratch.xBuf.contents().assumingMemoryBound(to: Float16.self)
            var out = [Float](repeating: 0, count: hiddenElems)
            for i in 0..<hiddenElems { out[i] = Float(outPtr[i]) }
            return (try Matrix(rows: rows, columns: width, out), nil, nil, nil, cbCount)
        }
    }

    private func encodeLayer(
        on encoder: any MTLComputeCommandEncoder,
        kernels: CompactGPUKernels,
        idx: Int,
        rows: Int,
        start: Int,
        kvLayer: CompactGPUKVLayer,
        scratch: CompactGPUScratch,
        qBytes: Int,
        kvBytes: Int,
        fuseFinalNorm: Bool
    ) throws {
        let layer = blocks[idx]

        // 1. Q / K / V projection + fused Bias / Head-RMSNorm / RoPE
        let qBuf: any MTLBuffer
        let qOff: Int
        let kBuf: any MTLBuffer
        let kOff: Int
        let vBuf: any MTLBuffer
        let vOff: Int
        switch layer.qkv {
        case .fused(let fusedQKV):
            try mpp.encodeProjection(
                on: encoder, input: scratch.normBuf, rows: rows,
                target: fusedQKV.batchTarget, output: scratch.qkvBuf)
            if rows == 1 {
                qBuf = scratch.qkvBuf; qOff = 0
                kBuf = scratch.qkvBuf; kOff = qBytes
                vBuf = scratch.qkvBuf; vOff = qBytes + kvBytes
                try kernels.encodeFusedQKVRope(
                    on: encoder, qkv: scratch.qkvBuf,
                    qBias: layer.qBiasBuf?.buffer, kBias: layer.kBiasBuf?.buffer,
                    vBias: layer.vBiasBuf?.buffer, qNorm: layer.qNormBuf?.buffer,
                    kNorm: layer.kNormBuf?.buffer, attention: attention,
                    start: start, theta: theta, epsilon: epsilon)
            } else {
                kernels.encodeSplitQKV(
                    on: encoder, qkv: scratch.qkvBuf,
                    q: scratch.qBuf, k: scratch.kBuf, v: scratch.vBuf,
                    rows: rows, qWidth: attention.queryWidth, kvWidth: attention.kvWidth)
                qBuf = scratch.qBuf; qOff = 0
                kBuf = scratch.kBuf; kOff = 0
                vBuf = scratch.vBuf; vOff = 0
                try kernels.encodeBiasHeadNormRope(
                    on: encoder, buffer: qBuf, bufferOffset: 0,
                    bias: layer.qBiasBuf?.buffer, headGain: layer.qNormBuf?.buffer,
                    rows: rows, heads: attention.heads, headDim: attention.width,
                    start: start, theta: theta, epsilon: epsilon, applyRope: true)
                try kernels.encodeBiasHeadNormRope(
                    on: encoder, buffer: kBuf, bufferOffset: 0,
                    bias: layer.kBiasBuf?.buffer, headGain: layer.kNormBuf?.buffer,
                    rows: rows, heads: attention.kvHeads, headDim: attention.width,
                    start: start, theta: theta, epsilon: epsilon, applyRope: true)
                if let vBiasBuf = layer.vBiasBuf?.buffer {
                    try kernels.encodeBiasHeadNormRope(
                        on: encoder, buffer: vBuf, bufferOffset: 0,
                        bias: vBiasBuf, headGain: nil,
                        rows: rows, heads: attention.kvHeads, headDim: attention.width,
                        start: start, theta: theta, epsilon: epsilon, applyRope: false)
                }
            }
        case .separate(let qW, let kW, let vW):
            try mpp.encodeProjection(
                on: encoder, input: scratch.normBuf, rows: rows,
                target: qW.batchTarget, output: scratch.qBuf)
            try mpp.encodeProjection(
                on: encoder, input: scratch.normBuf, rows: rows,
                target: kW.batchTarget, output: scratch.kBuf)
            try mpp.encodeProjection(
                on: encoder, input: scratch.normBuf, rows: rows,
                target: vW.batchTarget, output: scratch.vBuf)
            qBuf = scratch.qBuf; qOff = 0
            kBuf = scratch.kBuf; kOff = 0
            vBuf = scratch.vBuf; vOff = 0
            try kernels.encodeBiasHeadNormRope(
                on: encoder, buffer: qBuf, bufferOffset: 0,
                bias: layer.qBiasBuf?.buffer, headGain: layer.qNormBuf?.buffer,
                rows: rows, heads: attention.heads, headDim: attention.width,
                start: start, theta: theta, epsilon: epsilon, applyRope: true)
            try kernels.encodeBiasHeadNormRope(
                on: encoder, buffer: kBuf, bufferOffset: 0,
                bias: layer.kBiasBuf?.buffer, headGain: layer.kNormBuf?.buffer,
                rows: rows, heads: attention.kvHeads, headDim: attention.width,
                start: start, theta: theta, epsilon: epsilon, applyRope: true)
            if let vBiasBuf = layer.vBiasBuf?.buffer {
                try kernels.encodeBiasHeadNormRope(
                    on: encoder, buffer: vBuf, bufferOffset: 0,
                    bias: vBiasBuf, headGain: nil,
                    rows: rows, heads: attention.kvHeads, headDim: attention.width,
                    start: start, theta: theta, epsilon: epsilon, applyRope: false)
            }
        }

        // 2. Causal Attention / FlashPrefill / Split-K FlashDecoding + Fused KV Append
        try kernels.encodeAttentionAndAppend(
            on: encoder, q: qBuf, qOffset: qOff, k: kBuf, kOffset: kOff, v: vBuf, vOffset: vOff,
            out: scratch.attnBuf, layerKV: kvLayer, attention: attention,
            start: start, rows: rows,
            splitKOut: scratch.splitKOutBuf, splitKStats: scratch.splitKStatsBuf)

        // 3. Output projection + FUSED Bias + Residual Add + Post-Attention RMSNorm
        try mpp.encodeProjection(
            on: encoder, input: scratch.attnBuf, rows: rows,
            target: layer.output.batchTarget, output: scratch.projBuf)
        try kernels.encodeBiasResidualRMSNorm(
            on: encoder, residual: scratch.xBuf, delta: scratch.projBuf,
            bias: layer.outputBiasBuf?.buffer, gain: layer.postScaleBuf.buffer,
            normOut: scratch.normBuf, rows: rows, width: width, epsilon: epsilon)

        // 4. Gate & Up projections + fused SwiGLU (single fused register-level kernel on Q4/Q8 decode!)
        switch layer.gateUp {
        case .fused(let fusedGU):
            var didFusedSwiGLU = false
            if rows == 1, case .packed(let packedGU) = fusedGU {
                didFusedSwiGLU = mpp.encodeFusedGateUpSwiGLU(
                    on: encoder, input: scratch.normBuf, weights: packedGU,
                    gateBias: layer.gateBiasBuf?.buffer, upBias: layer.upBiasBuf?.buffer,
                    output: scratch.ffnBuf, intermediateWidth: intermediateWidth)
            }
            if !didFusedSwiGLU {
                try mpp.encodeProjection(
                    on: encoder, input: scratch.normBuf, rows: rows,
                    target: fusedGU.batchTarget, output: scratch.gateUpBuf)
                kernels.encodeSwiGLUConcat(
                    on: encoder, gateUp: scratch.gateUpBuf,
                    gateBias: layer.gateBiasBuf?.buffer, upBias: layer.upBiasBuf?.buffer,
                    output: scratch.ffnBuf, rows: rows, width: intermediateWidth)
            }
        case .separate(let gateW, let upW):
            let ffnBytes = try product([rows, intermediateWidth, 2])
            try mpp.encodeProjection(
                on: encoder, input: scratch.normBuf, rows: rows,
                target: gateW.batchTarget, output: scratch.gateUpBuf, outputOffset: 0)
            try mpp.encodeProjection(
                on: encoder, input: scratch.normBuf, rows: rows,
                target: upW.batchTarget, output: scratch.gateUpBuf, outputOffset: ffnBytes)
            kernels.encodeSwiGLU(
                on: encoder, gate: scratch.gateUpBuf, gateOffset: 0,
                up: scratch.gateUpBuf, upOffset: ffnBytes,
                gateBias: layer.gateBiasBuf?.buffer, upBias: layer.upBiasBuf?.buffer,
                output: scratch.ffnBuf, rows: rows, width: intermediateWidth)
        }

        // 5. Down projection + FUSED Bias + Residual Add + Next-Layer (or Final) RMSNorm
        try mpp.encodeProjection(
            on: encoder, input: scratch.ffnBuf, rows: rows,
            target: layer.down.batchTarget, output: scratch.projBuf)
        if idx + 1 < blocks.count {
            try kernels.encodeBiasResidualRMSNorm(
                on: encoder, residual: scratch.xBuf, delta: scratch.projBuf,
                bias: layer.downBiasBuf?.buffer, gain: blocks[idx + 1].inputScaleBuf.buffer,
                normOut: scratch.normBuf, rows: rows, width: width, epsilon: epsilon)
        } else if fuseFinalNorm {
            try kernels.encodeBiasResidualRMSNorm(
                on: encoder, residual: scratch.xBuf, delta: scratch.projBuf,
                bias: layer.downBiasBuf?.buffer, gain: finalScaleBuf.buffer,
                normOut: scratch.normBuf, rows: rows, width: width, epsilon: epsilon)
        } else {
            kernels.encodeBiasResidual(
                on: encoder, residual: scratch.xBuf, delta: scratch.projBuf,
                bias: layer.downBiasBuf?.buffer, rows: rows, width: width)
        }
    }

    /// Runs up to `maxAdditional` autoregressive greedy decode steps completely
    /// autonomously on GPU inside ONE `MTLCommandBuffer` + ONE `MTLComputeCommandEncoder`
    /// per chunk (up to 64 tokens/CB, zero CPU↔GPU round-trips between tokens!).
    func runAutonomousDecodeGPU(
        firstToken: Int,
        maxAdditional: Int,
        at start: Int,
        kv: [CompactGPUKVLayer],
        scratch: CompactGPUScratch,
        stopTokens: Set<Int>
    ) async throws -> (tokens: [Int], commandBuffers: Int) {
        guard maxAdditional > 0 else { return ([], 0) }
        guard let kernels = gpuKernels,
            let embBuf = embedding.metalBuffer,
            embedding.byteOffset.isMultiple(of: 4),
            attention.width <= 256,
            stopTokens.count <= 4
        else { throw AdmissionFailure.unavailable }
        let dtypeCode: UInt32
        switch embedding.dtype {
        case .float16: dtypeCode = 0
        case .bfloat16: dtypeCode = 1
        case .float32: dtypeCode = 2
        default: throw AdmissionFailure.unavailable
        }
        try require(
            start >= 0 && maxAdditional <= context - start
                && (0..<vocabSize).contains(firstToken)
                && kv.count == blocks.count,
            "invalid autonomous GPU decode bounds")

        // Ensure sliding-window layers never overwrite live history on early EOS.
        let unwrappedRoom = kv.compactMap { $0.window != nil ? max(0, $0.retainedMax - start) : nil }.min()
        if let room = unwrappedRoom, room < 2 {
            throw AdmissionFailure.unavailable
        }

        var stopList = Array(stopTokens).sorted().map(UInt32.init)
        while stopList.count < 4 { stopList.append(UInt32.max) }
        let stop4 = SIMD4<UInt32>(stopList[0], stopList[1], stopList[2], stopList[3])

        let qBytes = attention.queryWidth * 2
        let kvBytes = attention.kvWidth * 2
        var allGenerated = [Int]()
        allGenerated.reserveCapacity(maxAdditional)
        var curPos = start
        var seedToken = firstToken
        var remaining = maxAdditional
        var cbCount = 0

        while remaining > 0 {
            try Task.checkCancellation()
            let maxChunk = GPUContentionMonitor.shared.isContended() ? 8 : 64
            let swaCap = kv.compactMap { $0.window != nil ? max(1, $0.retainedMax - curPos) : nil }.min()
            let steps = min(remaining, min(maxChunk, swaCap ?? maxChunk))
            for layerKV in kv {
                try require(layerKV.length == curPos, "inconsistent autonomous GPU KV position")
                try layerKV.ensureCapacity(for: curPos + steps)
            }
            scratch.waitIfInFlight()
            try scratch.ensureCapacity(rows: 1)
            try scratch.ensureAutonomousCapacity(steps: steps)

            scratch.curTokenBuf.contents().storeBytes(of: UInt32(seedToken), as: UInt32.self)
            scratch.generatedCountBuf.contents().storeBytes(of: UInt32(0), as: UInt32.self)
            scratch.stoppedFlagBuf.contents().storeBytes(of: UInt32(0), as: UInt32.self)

            let command = try metal.commandBuffer()
            guard let encoder = command.makeComputeCommandEncoder() else {
                throw AdaptiveError("no autonomous GPU decode encoder")
            }
            do {
                for s in 0..<steps {
                    try kernels.encodeEmbedAndRMSNorm(
                        on: encoder, embedding: embBuf, embeddingOffset: embedding.byteOffset,
                        dtypeCode: dtypeCode, curToken: scratch.curTokenBuf,
                        stoppedFlag: scratch.stoppedFlagBuf, gain: blocks[0].inputScaleBuf.buffer,
                        xOut: scratch.xBuf, normOut: scratch.normBuf, width: width, epsilon: epsilon)
                    for idx in 0..<blocks.count {
                        try encodeLayer(
                            on: encoder, kernels: kernels, idx: idx, rows: 1, start: curPos + s,
                            kvLayer: kv[idx], scratch: scratch, qBytes: qBytes, kvBytes: kvBytes,
                            fuseFinalNorm: idx + 1 == blocks.count)
                    }
                    try mpp.encodeLMHeadArgmaxAutonomousStep(
                        on: encoder, hidden: scratch.normBuf, hiddenOffset: 0,
                        target: headLinear.batchTarget,
                        partialVals: scratch.partialValsBuf, partialIds: scratch.partialIdsBuf,
                        curToken: scratch.curTokenBuf, outTokens: scratch.autonomousOutTokensBuf,
                        generatedCount: scratch.generatedCountBuf, stoppedFlag: scratch.stoppedFlagBuf,
                        stepIndex: s, stopTokens4: stop4)
                }
                encoder.endEncoding()
            } catch {
                encoder.endEncoding()
                throw error
            }

            scratch.lastSubmittedCommand = command
            try await metal.finishAsync(command)
            scratch.lastSubmittedCommand = nil
            cbCount += 1

            let produced = min(steps, Int(scratch.generatedCountBuf.contents().load(as: UInt32.self)))
            let stopped = scratch.stoppedFlagBuf.contents().load(as: UInt32.self) != 0
            let tokPtr = scratch.autonomousOutTokensBuf.contents().assumingMemoryBound(to: UInt32.self)
            for s in 0..<produced {
                allGenerated.append(Int(tokPtr[s]))
            }
            for layerKV in kv {
                layerKV.commitLength(curPos + produced)
            }
            curPos += produced
            remaining -= produced
            if produced > 0 { seedToken = allGenerated[allGenerated.count - 1] }
            if stopped || produced < steps { break }
        }
        return (allGenerated, cbCount)
    }

    func stepGPU(
        _ ids: [Int], at start: Int, kv: [CompactGPUKVLayer], scratch: CompactGPUScratch
    ) async throws -> (hidden: Matrix, commandBuffers: Int) {
        let res = try await runGPUResident(ids, at: start, kv: kv, scratch: scratch, output: .hidden)
        guard let hidden = res.hidden else { throw AdaptiveError("missing GPU hidden output") }
        return (hidden, res.commandBuffers)
    }

    func stepNextTokenGPU(
        _ ids: [Int], at start: Int, kv: [CompactGPUKVLayer], scratch: CompactGPUScratch
    ) async throws -> (token: Int, logit: Float, commandBuffers: Int) {
        let res = try await runGPUResident(ids, at: start, kv: kv, scratch: scratch, output: .argmax)
        guard let hit = res.argmax else { throw AdaptiveError("missing GPU argmax output") }
        return (hit.token, hit.logit, res.commandBuffers)
    }

    func stepBatchArgmaxGPU(
        _ ids: [Int], at start: Int, kv: [CompactGPUKVLayer], scratch: CompactGPUScratch
    ) async throws -> (tokens: [Int], commandBuffers: Int) {
        let res = try await runGPUResident(ids, at: start, kv: kv, scratch: scratch, output: .allArgmax)
        guard let tokens = res.allArgmax else { throw AdaptiveError("missing GPU batch argmax output") }
        return (tokens, res.commandBuffers)
    }

    func stepLastLogitsGPU(
        _ ids: [Int], at start: Int, kv: [CompactGPUKVLayer], scratch: CompactGPUScratch
    ) async throws -> (logits: [Float], commandBuffers: Int) {
        let res = try await runGPUResident(ids, at: start, kv: kv, scratch: scratch, output: .lastLogits)
        guard let logits = res.lastLogits else { throw AdaptiveError("missing GPU logits output") }
        return (logits, res.commandBuffers)
    }

    private static func sliceColumns(_ m: Matrix, startCol: Int, width: Int) throws -> Matrix {
        var out = [Float](repeating: 0, count: try product([m.rows, width]))
        for r in 0..<m.rows {
            let srcBase = r * m.columns + startCol
            let dstBase = r * width
            for c in 0..<width { out[dstBase + c] = m.elements[srcBase + c] }
        }
        return try Matrix(rows: m.rows, columns: width, out)
    }

    func stepHidden(_ ids: [Int], at start: Int, pages: [PagedKV]) throws -> Matrix {
        try require(
            !ids.isEmpty && start >= 0 && ids.count <= context - start
                && ids.allSatisfy { (0..<vocabSize).contains($0) }, "invalid compact text request")
        var x = try embed(ids)
        for (index, layer) in blocks.enumerated() {
            try Task.checkCancellation()
            let norm = try x.rmsNorm(gain: layer.inputScale, epsilon: epsilon)
            let rawQ, rawK, rawV: Matrix
            switch layer.qkv {
            case .fused(let fusedQKV):
                let qkv = try fusedQKV.project(norm, using: mpp)
                rawQ = try Self.sliceColumns(qkv, startCol: 0, width: attention.queryWidth)
                rawK = try Self.sliceColumns(qkv, startCol: attention.queryWidth, width: attention.kvWidth)
                rawV = try Self.sliceColumns(qkv, startCol: attention.queryWidth + attention.kvWidth, width: attention.kvWidth)
            case .separate(let qW, let kW, let vW):
                let qkv = try mpp.projectBatchSync(
                    norm, targets: [qW.batchTarget, kW.batchTarget, vW.batchTarget])
                rawQ = qkv[0]; rawK = qkv[1]; rawV = qkv[2]
            }
            let q = try positioned(rawQ, bias: layer.qBias, gain: layer.qNorm, start: start)
            let k = try positioned(rawK, bias: layer.kBias, gain: layer.kNorm, start: start)
            let v = try addOptionalBias(rawV, layer.vBias)

            let layerState = pages[index]
            try require(layerState.length == start, "inconsistent compact layer position")
            let attended =
                try start == 0
                ? layerState.prefill(query: q, key: k, value: v)
                : layerState.decode(query: q, key: k, value: v)

            let oProj = try addOptionalBias(layer.output.project(attended, using: mpp), layer.outputBias)
            x = try x.combine(oProj, +)

            let post = try x.rmsNorm(gain: layer.postScale, epsilon: epsilon)
            let rawGate, rawUp: Matrix
            switch layer.gateUp {
            case .fused(let fusedGU):
                let gu = try fusedGU.project(post, using: mpp)
                rawGate = try Self.sliceColumns(gu, startCol: 0, width: intermediateWidth)
                rawUp = try Self.sliceColumns(gu, startCol: intermediateWidth, width: intermediateWidth)
            case .separate(let gateW, let upW):
                let gu = try mpp.projectBatchSync(post, targets: [gateW.batchTarget, upW.batchTarget])
                rawGate = gu[0]; rawUp = gu[1]
            }
            let gate = try addOptionalBias(rawGate, layer.gateBias).silu()
            let up = try addOptionalBias(rawUp, layer.upBias)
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

    /// End-to-end generation using zero-FP32-bloat weights, FP16/INT8 KV cache,
    /// single-encoder GPU-resident execution, and optional `SamplingConfig`.
    public func generate(
        _ prompt: Prompt, sampling: SamplingConfig? = nil,
        kvPrecision: KVStoragePrecision = .float16, budget: MemoryBudget? = nil,
        gpuResident: Bool = true
    ) async throws -> Generation {
        let sampling = sampling ?? prompt.sampling
        try require(
            !prompt.tokens.isEmpty && prompt.maximum > 0
                && prompt.tokens.count <= context
                && prompt.maximum - 1 <= context - prompt.tokens.count
                && prompt.tokens.allSatisfy { (0..<vocabSize).contains($0) },
            "invalid compact generation prompt")
        let useGPU = gpuResident && supportsGPUResidentPipeline
        let session = try self.session(precision: kvPrecision, budget: budget, gpuResident: useGPU)
        let allStops = stopTokens.union(sampling.stopTokenIDs)
        var sampler = TokenSampler(config: sampling)
        var emitter = IncrementalTextEmitter(stopSequences: sampling.stopSequences)
        var recent = prompt.tokens

        let prefillStart = ContinuousClock.now
        var token: Int
        if sampling.usesFastGPUArgmax {
            if useGPU {
                (token, _) = try await session.prefillNextToken(prompt.tokens)
            } else {
                let firstHidden = try await session.prefillHidden(prompt.tokens)
                (token, _) = try await nextToken(from: firstHidden)
            }
        } else {
            let logits = try await session.prefillLastLogits(prompt.tokens)
            token = try sampler.sample(logits: logits, recentTokens: recent[...])
        }
        let prefillMS = milliseconds(.now - prefillStart)

        var output = [Int]()
        output.reserveCapacity(prompt.maximum)
        var decodeMS = [Double]()
        decodeMS.reserveCapacity(max(0, prompt.maximum - 1))

        // Fast GPU-autonomous multi-token decode: executes all greedy decode steps
        // back-to-back inside ONE `MTLCommandBuffer` per chunk with ZERO CPU↔GPU
        // round-trips between tokens (3x–6x faster on short-to-medium models!).
        if useGPU && sampling.usesFastGPUArgmax && sampling.stopSequences.isEmpty
            && supportsAutonomousGPUDecode && allStops.count <= 4
        {
            output.append(token)
            if !allStops.contains(token) && prompt.maximum > 1 {
                let tick = ContinuousClock.now
                if let more = try? await session.decodeTokensAutonomous(
                    firstToken: token, maxAdditional: prompt.maximum - 1, stopTokens: allStops)
                {
                    let totalDecodeMS = milliseconds(.now - tick)
                    let perStep = more.isEmpty ? 0.0 : totalDecodeMS / Double(more.count)
                    output.append(contentsOf: more)
                    for _ in more { decodeMS.append(perStep) }
                    return Generation(
                        tokens: output, text: try text(output), prefillMS: prefillMS, decodeMS: decodeMS,
                        residency: nil, transfers: [], continuation: nil, routingMS: 0)
                }
            } else {
                return Generation(
                    tokens: output, text: try text(output), prefillMS: prefillMS, decodeMS: decodeMS,
                    residency: nil, transfers: [], continuation: nil, routingMS: 0)
            }
        }

        for step in 0..<prompt.maximum {
            try Task.checkCancellation()
            output.append(token)
            recent.append(token)
            if allStops.contains(token) { break }
            if !sampling.stopSequences.isEmpty {
                let (_, hitStop) = try emitter.push(tokenID: token) { try self.text($0) }
                if hitStop { break }
            }
            if step + 1 == prompt.maximum { break }
            let tick = ContinuousClock.now
            if sampling.usesFastGPUArgmax {
                if useGPU {
                    (token, _) = try await session.decodeNextToken(token)
                } else {
                    let hidden = try await session.decodeHidden(token)
                    (token, _) = try await nextToken(from: hidden)
                }
            } else {
                let logits = try await session.decodeLastLogits(token)
                token = try sampler.sample(logits: logits, recentTokens: recent[...])
            }
            decodeMS.append(milliseconds(.now - tick))
        }
        let finalText: String
        if !sampling.stopSequences.isEmpty {
            _ = try emitter.finish { try self.text($0) }
            finalText = emitter.fullEmittedText
        } else {
            finalText = try text(output)
        }
        return Generation(
            tokens: output, text: finalText, prefillMS: prefillMS, decodeMS: decodeMS,
            residency: nil, transfers: [], continuation: nil, routingMS: 0)
    }

    /// One-line string generation API — tokenizes, generates with `sampling`, and decodes automatically.
    public func generate(
        _ prompt: String, maxTokens: Int = 128, sampling: SamplingConfig = .greedy,
        kvPrecision: KVStoragePrecision = .float16, budget: MemoryBudget? = nil,
        gpuResident: Bool = true
    ) async throws -> Generation {
        let ids = try tokenize(prompt)
        return try await generate(
            Prompt(ids, maximum: maxTokens), sampling: sampling,
            kvPrecision: kvPrecision, budget: budget, gpuResident: gpuResident)
    }

    /// Real-time UTF-8-safe token streaming API (`AsyncThrowingStream<TokenEvent, Error>`).
    public func stream(
        _ prompt: Prompt, sampling: SamplingConfig? = nil,
        kvPrecision: KVStoragePrecision = .float16, budget: MemoryBudget? = nil,
        gpuResident: Bool = true
    ) -> AsyncThrowingStream<TokenEvent, Error> {
        let sampling = sampling ?? prompt.sampling
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try require(
                        !prompt.tokens.isEmpty && prompt.maximum > 0
                            && prompt.tokens.count <= self.context
                            && prompt.maximum - 1 <= self.context - prompt.tokens.count
                            && prompt.tokens.allSatisfy { (0..<self.vocabSize).contains($0) },
                        "invalid compact stream prompt")
                    let useGPU = gpuResident && self.supportsGPUResidentPipeline
                    let session = try self.session(precision: kvPrecision, budget: budget, gpuResident: useGPU)
                    let allStops = self.stopTokens.union(sampling.stopTokenIDs)
                    var sampler = TokenSampler(config: sampling)
                    var emitter = IncrementalTextEmitter(stopSequences: sampling.stopSequences)
                    var recent = prompt.tokens

                    let prefillStart = ContinuousClock.now
                    var token: Int
                    if sampling.usesFastGPUArgmax {
                        if useGPU {
                            (token, _) = try await session.prefillNextToken(prompt.tokens)
                        } else {
                            let h = try await session.prefillHidden(prompt.tokens)
                            (token, _) = try await self.nextToken(from: h)
                        }
                    } else {
                        let logits = try await session.prefillLastLogits(prompt.tokens)
                        token = try sampler.sample(logits: logits, recentTokens: recent[...])
                    }
                    let prefillMS = milliseconds(.now - prefillStart)

                    var decodeMS = 0.0
                    var decodeSteps = 0
                    for step in 0..<prompt.maximum {
                        try Task.checkCancellation()
                        let stepMS: Double
                        if step == 0 {
                            stepMS = prefillMS
                        } else {
                            let tick = ContinuousClock.now
                            if sampling.usesFastGPUArgmax {
                                if useGPU {
                                    (token, _) = try await session.decodeNextToken(recent[recent.count - 1])
                                } else {
                                    let h = try await session.decodeHidden(recent[recent.count - 1])
                                    (token, _) = try await self.nextToken(from: h)
                                }
                            } else {
                                let logits = try await session.decodeLastLogits(recent[recent.count - 1])
                                token = try sampler.sample(logits: logits, recentTokens: recent[...])
                            }
                            let elapsed = milliseconds(.now - tick)
                            stepMS = elapsed
                            decodeMS += elapsed
                            decodeSteps += 1
                        }
                        recent.append(token)
                        let tps = decodeSteps > 0 && decodeMS > 0 ? Double(decodeSteps) / (decodeMS / 1000.0) : 0.0

                        if allStops.contains(token) {
                            let tail = try emitter.finish { try self.text($0) }
                            continuation.yield(TokenEvent(
                                tokenID: token, text: tail, step: step,
                                elapsedMS: stepMS, tokensPerSecond: tps, finishReason: .stopToken))
                            break
                        }
                        let (delta, hitStop) = try emitter.push(tokenID: token) { try self.text($0) }
                        if hitStop {
                            continuation.yield(TokenEvent(
                                tokenID: token, text: delta, step: step,
                                elapsedMS: stepMS, tokensPerSecond: tps, finishReason: .stopSequence))
                            break
                        } else if step + 1 == prompt.maximum {
                            let tail = try emitter.finish { try self.text($0) }
                            continuation.yield(TokenEvent(
                                tokenID: token, text: delta + tail, step: step,
                                elapsedMS: stepMS, tokensPerSecond: tps, finishReason: .maxTokens))
                            break
                        } else {
                            continuation.yield(TokenEvent(
                                tokenID: token, text: delta, step: step,
                                elapsedMS: stepMS, tokensPerSecond: tps, finishReason: nil))
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// One-line string streaming API (`for try await event in model.stream("Hello!") { ... }`).
    public func stream(
        _ prompt: String, maxTokens: Int = 128, sampling: SamplingConfig = .greedy,
        kvPrecision: KVStoragePrecision = .float16, budget: MemoryBudget? = nil,
        gpuResident: Bool = true
    ) -> AsyncThrowingStream<TokenEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let ids = try self.tokenize(prompt)
                    for try await event in self.stream(
                        Prompt(ids, maximum: maxTokens), sampling: sampling,
                        kvPrecision: kvPrecision, budget: budget, gpuResident: gpuResident)
                    {
                        continuation.yield(event)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Opens a stateful multi-turn `ChatSession` reusing persistent GPU KV across turns.
    public func chat(
        systemPrompt: String? = nil,
        template: ChatTemplate = .auto,
        kvPrecision: KVStoragePrecision = .float16,
        budget: MemoryBudget? = nil,
        gpuResident: Bool = true
    ) throws -> ChatSession {
        try ChatSession(
            model: self, systemPrompt: systemPrompt, template: template,
            kvPrecision: kvPrecision, budget: budget, gpuResident: gpuResident)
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
    private let scratch: CompactGPUScratch?
    private var busy = false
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
            self.scratch = try model.makeGPUScratch()
        } else {
            self.gpuCache = nil
            self.scratch = nil
            self.cpuCache = try model.windows.map { window in
                try PagedKV(
                    attention: model.attention, pageSize: pageSize, limit: model.context,
                    budget: budget, window: window, precision: precision)
            }
        }
    }

    public func reset() {
        scratch?.waitIfInFlight()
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

    /// Single-encoder GPU prefill + device-side `lm_head` argmax.
    public func prefillNextToken(_ ids: [Int]) async throws -> (token: Int, logit: Float) {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            !ids.isEmpty && ids.count <= model.context && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt")
        reset()
        if let gpuCache, let scratch {
            do {
                let res = try await model.stepNextTokenGPU(ids, at: 0, kv: gpuCache, scratch: scratch)
                gpuCommandBuffersSubmitted += res.commandBuffers
                position = ids.count
                valid = true
                return (res.token, res.logit)
            } catch {
                reset()
                throw error
            }
        }
        let hidden = try await applyHiddenUnlocked(ids)
        return try await model.nextToken(from: hidden)
    }

    /// Runs up to `maxAdditional` autoregressive greedy decode tokens completely
    /// autonomously on GPU inside ONE `MTLCommandBuffer` per chunk (zero per-token
    /// CPU↔GPU round-trips).
    public func decodeTokensAutonomous(
        firstToken: Int, maxAdditional: Int, stopTokens: Set<Int>? = nil
    ) async throws -> [Int] {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        guard let gpuCache, let scratch else { throw AdmissionFailure.unavailable }
        try require(
            valid && position > 0 && maxAdditional > 0 && maxAdditional <= model.context - position
                && (0..<model.vocabSize).contains(firstToken),
            "autonomous decode rejected")
        do {
            let res = try await model.runAutonomousDecodeGPU(
                firstToken: firstToken, maxAdditional: maxAdditional, at: position,
                kv: gpuCache, scratch: scratch, stopTokens: stopTokens ?? model.stopTokens)
            gpuCommandBuffersSubmitted += res.commandBuffers
            position += res.tokens.count
            valid = true
            return res.tokens
        } catch {
            if gpuCache.contains(where: { $0.length != position }) {
                valid = false
                reset()
                throw AdaptiveError("partial autonomous GPU KV write, prefill again. \(error)")
            }
            throw error
        }
    }

    /// Single-encoder GPU batch-decode returning the greedy argmax token ID for
    /// EVERY row in `ids` with zero vocab-sized CPU readback (used by lossless
    /// zero-draft prompt-lookup / suffix n-gram speculative decoding).
    public func decodeBatchArgmax(_ ids: [Int]) async throws -> [Int] {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            valid && position > 0 && !ids.isEmpty && ids.count <= model.context - position
                && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "batch argmax decode rejected")
        if let gpuCache, let scratch {
            do {
                let res = try await model.stepBatchArgmaxGPU(ids, at: position, kv: gpuCache, scratch: scratch)
                gpuCommandBuffersSubmitted += res.commandBuffers
                position += ids.count
                valid = true
                return res.tokens
            } catch {
                if gpuCache.contains(where: { $0.length != position }) {
                    valid = false
                    reset()
                    throw AdaptiveError("partial compact GPU KV write, prefill again. \(error)")
                }
                throw error
            }
        }
        let hidden = try await applyHiddenUnlocked(ids)
        let logitsMat = try model.allLogits(hidden)
        let vocab = model.vocabSize
        var out = [Int]()
        out.reserveCapacity(ids.count)
        for r in 0..<ids.count {
            let base = r * vocab
            var bestI = 0
            var bestV = -Float.infinity
            for v in 0..<vocab {
                let val = logitsMat.elements[base + v]
                if val > bestV { bestV = val; bestI = v }
            }
            out.append(bestI)
        }
        return out
    }

    /// Single-encoder GPU decode + device-side `lm_head` argmax.
    public func decodeNextToken(_ token: Int) async throws -> (token: Int, logit: Float) {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            valid && position < model.context && (0..<model.vocabSize).contains(token), "decode rejected")
        if let gpuCache, let scratch {
            do {
                let res = try await model.stepNextTokenGPU([token], at: position, kv: gpuCache, scratch: scratch)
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
        let hidden = try await applyHiddenUnlocked([token])
        return try await model.nextToken(from: hidden)
    }

    /// Single-encoder GPU prefill returning the final token's `[vocabSize]` logits
    /// directly in ONE command buffer for temperature / top-K / top-P / min-P sampling.
    public func prefillLastLogits(_ ids: [Int]) async throws -> [Float] {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            !ids.isEmpty && ids.count <= model.context && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt")
        reset()
        if let gpuCache, let scratch {
            do {
                let res = try await model.stepLastLogitsGPU(ids, at: 0, kv: gpuCache, scratch: scratch)
                gpuCommandBuffersSubmitted += res.commandBuffers
                position = ids.count
                valid = true
                return res.logits
            } catch {
                reset()
                throw error
            }
        }
        let hidden = try await applyHiddenUnlocked(ids)
        return try model.logits(hidden).elements
    }

    /// Single-encoder GPU batch-decode returning the final token's `[vocabSize]` logits
    /// (used for multi-turn `ChatSession` delta prefill + sampling in ONE command buffer).
    public func decodeBatchLastLogits(_ ids: [Int]) async throws -> [Float] {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            valid && position > 0 && !ids.isEmpty && ids.count <= model.context - position
                && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "batch decode rejected")
        if let gpuCache, let scratch {
            do {
                let res = try await model.stepLastLogitsGPU(ids, at: position, kv: gpuCache, scratch: scratch)
                gpuCommandBuffersSubmitted += res.commandBuffers
                position += ids.count
                valid = true
                return res.logits
            } catch {
                if gpuCache.contains(where: { $0.length != position }) {
                    valid = false
                    reset()
                    throw AdaptiveError("partial compact GPU KV write, prefill again. \(error)")
                }
                throw error
            }
        }
        let hidden = try await applyHiddenUnlocked(ids)
        return try model.logits(hidden).elements
    }

    /// Single-encoder GPU batch-decode + device-side `lm_head` argmax (used for
    /// multi-turn `ChatSession` delta prefill under greedy decoding).
    public func decodeBatchNextToken(_ ids: [Int]) async throws -> (token: Int, logit: Float) {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            valid && position > 0 && !ids.isEmpty && ids.count <= model.context - position
                && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "batch decode rejected")
        if let gpuCache, let scratch {
            do {
                let res = try await model.stepNextTokenGPU(ids, at: position, kv: gpuCache, scratch: scratch)
                gpuCommandBuffersSubmitted += res.commandBuffers
                position += ids.count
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
        let hidden = try await applyHiddenUnlocked(ids)
        return try await model.nextToken(from: hidden)
    }

    /// Single-encoder GPU decode returning the `[vocabSize]` logits directly in ONE
    /// command buffer for temperature / top-K / top-P / min-P sampling.
    public func decodeLastLogits(_ token: Int) async throws -> [Float] {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            valid && position < model.context && (0..<model.vocabSize).contains(token), "decode rejected")
        if let gpuCache, let scratch {
            do {
                let res = try await model.stepLastLogitsGPU([token], at: position, kv: gpuCache, scratch: scratch)
                gpuCommandBuffersSubmitted += res.commandBuffers
                position += 1
                valid = true
                return res.logits
            } catch {
                if gpuCache.contains(where: { $0.length != position }) {
                    valid = false
                    reset()
                    throw AdaptiveError("partial compact GPU KV write, prefill again. \(error)")
                }
                throw error
            }
        }
        let hidden = try await applyHiddenUnlocked([token])
        return try model.logits(hidden).elements
    }

    public func prefillHidden(_ ids: [Int]) async throws -> Matrix {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            !ids.isEmpty && ids.count <= model.context && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt")
        reset()
        return try await applyHiddenUnlocked(ids)
    }

    public func decodeHidden(_ token: Int) async throws -> Matrix {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            valid && position < model.context && (0..<model.vocabSize).contains(token), "decode rejected")
        return try await applyHiddenUnlocked([token])
    }

    public func decodeBatchHidden(_ ids: [Int]) async throws -> Matrix {
        guard !busy else { throw AdmissionFailure.busy }
        busy = true
        defer { busy = false }
        try require(
            valid && position > 0 && !ids.isEmpty && ids.count <= model.context - position
                && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "batch decode rejected")
        return try await applyHiddenUnlocked(ids)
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

    private func applyHiddenUnlocked(_ ids: [Int]) async throws -> Matrix {
        if let gpuCache, let scratch {
            do {
                let res = try await model.stepGPU(ids, at: position, kv: gpuCache, scratch: scratch)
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
    /// streaming Q4/Q8 GPU quantization with automatic `.aqpack` weight caching)
    /// without inflating all layers to FP32.
    static func openCompact(
        at directory: URL,
        mode: CompactWeightMode = .quantizedQ4(),
        metal: MetalExecutor? = nil,
        trustedDigest: String? = nil,
        budget: Int? = nil,
        weightCache: CompactWeightCache? = .shared
    ) throws -> CompactDenseDecoder {
        try CompactDenseDecoder(
            at: directory, mode: mode, metal: metal, trustedDigest: trustedDigest,
            budget: budget, weightCache: weightCache)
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
