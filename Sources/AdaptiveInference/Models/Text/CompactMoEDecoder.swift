import Foundation
import Metal

/// Full Q4-quantized causal Mixture-of-Experts Transformer decoder combining:
/// - Fused Q4 `ResidentPackedWeights` for attention `QKV/O`, optional shared expert `GateUp/Down`, and `lm_head`
/// - Branchless `XOR 0x88` `half4` Q4 `QuantizedMetalExperts` for routed sparse experts
/// - Single-command-buffer GPU-resident FP16 pipeline (`CompactGPUKVLayer` + `O(1)` rollback)
/// - Optional zero-copy `.aqpack` (`CompactWeightCache`) disk caching for all Q4 projections & experts
///
/// Guarantees deterministic row-independent computation so single-row AR (`γ=0`)
/// and multi-row SD verification (`W = γ + 1`) match **bit-for-bit token-for-token**.
public final class CompactMoEDecoder: Sendable {
    enum EmbeddingTable: Sendable {
        case matrix(Matrix)
        case mapped(MappedWeightBuffer)

        var rows: Int {
            switch self {
            case .matrix(let m): return m.rows
            case .mapped(let b): return b.shape[0]
            }
        }

        var columns: Int {
            switch self {
            case .matrix(let m): return m.columns
            case .mapped(let b): return b.shape[1]
            }
        }

        var mappedBytes: Int {
            switch self {
            case .matrix: return 0
            case .mapped(let b): return b.byteCount
            }
        }

        func embed(_ tokens: [Int]) throws -> Matrix {
            let d = columns
            let vocab = rows
            switch self {
            case .matrix(let m):
                var out = [Float]()
                out.reserveCapacity(tokens.count * d)
                for tok in tokens {
                    try require((0..<vocab).contains(tok), "token id out of range")
                    let base = tok * d
                    out.append(contentsOf: m.elements[base..<(base + d)])
                }
                return try Matrix(rows: tokens.count, columns: d, out)
            case .mapped(let buf):
                var out = [Float](repeating: 0, count: tokens.count * d)
                try buf.withUnsafeBytes { raw in
                    for (r, tok) in tokens.enumerated() {
                        try require((0..<vocab).contains(tok), "token id out of range")
                        let dstBase = r * d
                        switch buf.dtype {
                        case .float32:
                            let srcBase = tok * d * 4
                            for c in 0..<d {
                                out[dstBase + c] = raw.loadUnaligned(fromByteOffset: srcBase + c * 4, as: Float.self)
                            }
                        case .float16:
                            let srcBase = tok * d * 2
                            for c in 0..<d {
                                out[dstBase + c] = Float(raw.loadUnaligned(fromByteOffset: srcBase + c * 2, as: Float16.self))
                            }
                        case .bfloat16:
                            let srcBase = tok * d * 2
                            for c in 0..<d {
                                let bits = raw.loadUnaligned(fromByteOffset: srcBase + c * 2, as: UInt16.self)
                                out[dstBase + c] = Float(bitPattern: UInt32(bits) << 16)
                            }
                        default:
                            throw AdaptiveError("unsupported embedding dtype: \(buf.dtype)")
                        }
                    }
                }
                return try Matrix(rows: tokens.count, columns: d, out)
            }
        }
        func embedIntoFP16(_ tokens: [Int], destination: UnsafeMutablePointer<Float16>) throws {
            let d = columns
            let vocab = rows
            switch self {
            case .matrix(let m):
                for (r, tok) in tokens.enumerated() {
                    try require((0..<vocab).contains(tok), "token id out of range")
                    let srcBase = tok * d
                    let dstBase = r * d
                    for c in 0..<d {
                        destination[dstBase + c] = Metal4MPPExecutor.clampHalf(m.elements[srcBase + c])
                    }
                }
            case .mapped(let buf):
                try buf.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { throw AdaptiveError("empty MoE embedding") }
                    for (r, tok) in tokens.enumerated() {
                        try require((0..<vocab).contains(tok), "token id out of range")
                        let dst = destination + r * d
                        switch buf.dtype {
                        case .float16:
                            memcpy(dst, base.advanced(by: tok * d * 2), d * 2)
                        case .bfloat16:
                            let srcBase = tok * d * 2
                            for c in 0..<d {
                                let bits = raw.loadUnaligned(fromByteOffset: srcBase + c * 2, as: UInt16.self)
                                dst[c] = Metal4MPPExecutor.clampHalf(Float(bitPattern: UInt32(bits) << 16))
                            }
                        case .float32:
                            let srcBase = tok * d * 4
                            for c in 0..<d {
                                dst[c] = Metal4MPPExecutor.clampHalf(
                                    raw.loadUnaligned(fromByteOffset: srcBase + c * 4, as: Float.self))
                            }
                        default:
                            throw AdaptiveError("unsupported embedding dtype: \(buf.dtype)")
                        }
                    }
                }
            }
        }
    }

    public struct Layer: Sendable {
        let inputNorm: [Float]
        let postNorm: [Float]
        let inputNormBuf: ResidentBufferLease
        let postNormBuf: ResidentBufferLease
        let qkvProj: ResidentPackedWeights
        let oProj: ResidentPackedWeights
        let qBias, kBias, vBias: [Float]?
        let qBiasBuf, kBiasBuf, vBiasBuf: ResidentBufferLease?
        let qNorm, kNorm: [Float]?
        let qNormBuf, kNormBuf: ResidentBufferLease?
        let routed: QuantizedMetalExperts
        let sharedGateUp: ResidentPackedWeights?
        let sharedDown: ResidentPackedWeights?
        let sharedHiddenWidth: Int
        let sharedExpertGate: [Float]?
        let sharedExpertGateBuf: ResidentBufferLease?

        init(
            inputNorm: [Float],
            postNorm: [Float],
            qkvProj: ResidentPackedWeights,
            oProj: ResidentPackedWeights,
            qBias: [Float]? = nil,
            kBias: [Float]? = nil,
            vBias: [Float]? = nil,
            qNorm: [Float]? = nil,
            kNorm: [Float]? = nil,
            routed: QuantizedMetalExperts,
            sharedGateUp: ResidentPackedWeights? = nil,
            sharedDown: ResidentPackedWeights? = nil,
            sharedExpertGate: [Float]? = nil,
            metal: MetalExecutor
        ) throws {
            self.inputNorm = inputNorm
            self.postNorm = postNorm
            self.inputNormBuf = metal.leaseResident(try metal.copy(inputNorm))
            self.postNormBuf = metal.leaseResident(try metal.copy(postNorm))
            self.qkvProj = qkvProj
            self.oProj = oProj
            self.qBias = qBias
            self.kBias = kBias
            self.vBias = vBias
            self.qBiasBuf = try qBias.map { metal.leaseResident(try metal.copy($0)) }
            self.kBiasBuf = try kBias.map { metal.leaseResident(try metal.copy($0)) }
            self.vBiasBuf = try vBias.map { metal.leaseResident(try metal.copy($0)) }
            self.qNorm = qNorm
            self.kNorm = kNorm
            self.qNormBuf = try qNorm.map { metal.leaseResident(try metal.copy($0)) }
            self.kNormBuf = try kNorm.map { metal.leaseResident(try metal.copy($0)) }
            self.routed = routed
            self.sharedGateUp = sharedGateUp
            self.sharedDown = sharedDown
            self.sharedHiddenWidth = sharedDown?.columns ?? 0
            self.sharedExpertGate = sharedExpertGate
            self.sharedExpertGateBuf = try sharedExpertGate.map { metal.leaseResident(try metal.copy($0)) }
        }
    }

    /// Reusable GPU scratch enabling zero-allocation single-command-buffer MoE forward passes.
    final class GPUScratch: @unchecked Sendable {
        private let metal: MetalExecutor
        let width: Int
        let queryWidth: Int
        let kvWidth: Int
        let maxSharedHidden: Int
        let vocabSize: Int
        let argmaxGroups: Int
        let moeScratch: QuantizedMetalExperts.GPUScratch

        private(set) var capacityRows: Int = 0
        private(set) var argmaxCapacityRows: Int = 0
        private(set) var logitsCapacityRows: Int = 0
        private(set) var xBuf: any MTLBuffer
        private(set) var normBuf: any MTLBuffer
        private(set) var qkvBuf: any MTLBuffer
        private(set) var qBuf: any MTLBuffer
        private(set) var kBuf: any MTLBuffer
        private(set) var vBuf: any MTLBuffer
        private(set) var attnBuf: any MTLBuffer
        private(set) var projBuf: any MTLBuffer
        private(set) var moeOutBuf: any MTLBuffer
        private(set) var sharedGateUpBuf: any MTLBuffer
        private(set) var sharedActBuf: any MTLBuffer
        private(set) var sharedOutBuf: any MTLBuffer
        private(set) var partialValsBuf: any MTLBuffer
        private(set) var partialIdsBuf: any MTLBuffer
        private(set) var outIdsBuf: any MTLBuffer
        private var _logitsBuf: (any MTLBuffer)?
        let splitKOutBuf: any MTLBuffer
        let splitKStatsBuf: any MTLBuffer

        init(model: CompactMoEDecoder, initialRows: Int = 16) throws {
            let m = model.metal
            self.metal = m
            self.width = model.modelWidth
            self.queryWidth = model.attention.queryWidth
            self.kvWidth = model.attention.kvWidth
            self.maxSharedHidden = model.layers.map(\.sharedHiddenWidth).max() ?? 0
            self.vocabSize = model.vocabSize
            self.argmaxGroups = model.mpp.lmHeadArgmaxGroups(
                vocabSize: model.vocabSize, target: .packed(model.lmHead))
            let first = model.layers[0].routed
            self.moeScratch = try QuantizedMetalExperts.GPUScratch(
                metal: m, layerCount: model.layers.count,
                expertCount: model.expertCount, topK: model.topK,
                inputWidth: first.inputWidth, outputWidth: first.outputWidth,
                hiddenWidth: first.hiddenWidth, initialRows: initialRows)

            func makeBuf(_ bytes: Int) throws -> any MTLBuffer {
                guard let b = m.device.makeBuffer(length: max(16, bytes), options: .storageModeShared) else {
                    throw AdmissionFailure.insufficientMemory
                }
                return b
            }
            let rows = max(1, initialRows)
            let sh = max(1, maxSharedHidden)
            self.capacityRows = rows
            self.argmaxCapacityRows = rows
            self.logitsCapacityRows = 0
            self.xBuf = try makeBuf(try product([rows, width, 2]))
            self.normBuf = try makeBuf(try product([rows, width, 2]))
            self.qkvBuf = try makeBuf(try product([rows, queryWidth + 2 * kvWidth, 2]))
            self.qBuf = try makeBuf(try product([rows, queryWidth, 2]))
            self.kBuf = try makeBuf(try product([rows, kvWidth, 2]))
            self.vBuf = try makeBuf(try product([rows, kvWidth, 2]))
            self.attnBuf = try makeBuf(try product([rows, queryWidth, 2]))
            self.projBuf = try makeBuf(try product([rows, width, 2]))
            self.moeOutBuf = try makeBuf(try product([rows, width, 2]))
            self.sharedGateUpBuf = try makeBuf(try product([rows, 2 * sh, 2]))
            self.sharedActBuf = try makeBuf(try product([rows, sh, 2]))
            self.sharedOutBuf = try makeBuf(try product([rows, width, 2]))
            self.partialValsBuf = try makeBuf(try product([rows, argmaxGroups, 4]))
            self.partialIdsBuf = try makeBuf(try product([rows, argmaxGroups, 4]))
            self.outIdsBuf = try makeBuf(try product([rows, 4]))
            self._logitsBuf = nil
            self.splitKOutBuf = try makeBuf(try product([model.attention.heads, 32, model.attention.width, 4]))
            self.splitKStatsBuf = try makeBuf(try product([model.attention.heads, 32, 2, 4]))
        }

        func ensureRowsCapacity(_ rows: Int) throws {
            if rows > capacityRows {
                func makeBuf(_ bytes: Int) throws -> any MTLBuffer {
                    guard let b = metal.device.makeBuffer(length: max(16, bytes), options: .storageModeShared) else {
                        throw AdmissionFailure.insufficientMemory
                    }
                    return b
                }
                let sh = max(1, maxSharedHidden)
                self.xBuf = try makeBuf(try product([rows, width, 2]))
                self.normBuf = try makeBuf(try product([rows, width, 2]))
                self.qkvBuf = try makeBuf(try product([rows, queryWidth + 2 * kvWidth, 2]))
                self.qBuf = try makeBuf(try product([rows, queryWidth, 2]))
                self.kBuf = try makeBuf(try product([rows, kvWidth, 2]))
                self.vBuf = try makeBuf(try product([rows, kvWidth, 2]))
                self.attnBuf = try makeBuf(try product([rows, queryWidth, 2]))
                self.projBuf = try makeBuf(try product([rows, width, 2]))
                self.moeOutBuf = try makeBuf(try product([rows, width, 2]))
                self.sharedGateUpBuf = try makeBuf(try product([rows, 2 * sh, 2]))
                self.sharedActBuf = try makeBuf(try product([rows, sh, 2]))
                self.sharedOutBuf = try makeBuf(try product([rows, width, 2]))
                self.capacityRows = rows
            }
            try moeScratch.ensureCapacity(rows: rows)
        }

        func ensureArgmaxCapacity(rows: Int) throws {
            guard rows > argmaxCapacityRows else { return }
            func makeBuf(_ bytes: Int) throws -> any MTLBuffer {
                guard let b = metal.device.makeBuffer(length: max(16, bytes), options: .storageModeShared) else {
                    throw AdmissionFailure.insufficientMemory
                }
                return b
            }
            self.partialValsBuf = try makeBuf(try product([rows, argmaxGroups, 4]))
            self.partialIdsBuf = try makeBuf(try product([rows, argmaxGroups, 4]))
            self.outIdsBuf = try makeBuf(try product([rows, 4]))
            self.argmaxCapacityRows = rows
        }

        func ensureLogitsBuffer(rows: Int) throws -> any MTLBuffer {
            if let existing = _logitsBuf, logitsCapacityRows >= rows {
                return existing
            }
            let bytes = max(16, try product([rows, vocabSize, 2]))
            guard let b = metal.device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw AdmissionFailure.insufficientMemory
            }
            _logitsBuf = b
            logitsCapacityRows = rows
            return b
        }
    }

    public let identity: String?
    public let family: MoEFamily?
    public let layers: [Layer]
    public let attention: Attention
    let embeddingTable: EmbeddingTable
    public let finalNorm: [Float]
    let finalNormBuf: ResidentBufferLease
    public let lmHead: ResidentPackedWeights
    public let vocabSize: Int
    public let modelWidth: Int
    public let expertCount: Int
    public let topK: Int
    public let normTopKProb: Bool
    public let context: Int
    public let ropeTheta: Float
    public let rmsNormEps: Float
    public let stopTokens: Set<Int>
    public let totalQ4WeightBytes: Int
    public let residentWeightBytes: Int
    public let mappedWeightBytes: Int
    public let mappedEmbeddingBytes: Int
    public let loadedFromWeightCache: Bool
    public let metal: MetalExecutor
    let mpp: Metal4MPPExecutor
    let gpuKernels: CompactGPUKernels?
    private let vocabulary: Vocabulary?

    public var supportsGPUResidentPipeline: Bool {
        gpuKernels != nil && attention.width <= 256
    }

    init(
        layers: [Layer],
        attention: Attention,
        embeddingTable: EmbeddingTable,
        finalNorm: [Float],
        lmHead: ResidentPackedWeights,
        context: Int,
        ropeTheta: Float,
        rmsNormEps: Float,
        stopTokens: Set<Int>,
        metal: MetalExecutor,
        identity: String? = nil,
        family: MoEFamily? = nil,
        normTopKProb: Bool = true,
        loadedFromWeightCache: Bool = false,
        vocabulary: Vocabulary? = nil
    ) throws {
        guard let first = layers.first else { throw AdaptiveError("CompactMoEDecoder requires at least one layer") }
        self.identity = identity
        self.family = family
        self.layers = layers
        self.attention = attention
        self.embeddingTable = embeddingTable
        self.finalNorm = finalNorm
        self.finalNormBuf = metal.leaseResident(try metal.copy(finalNorm))
        self.lmHead = lmHead
        self.vocabSize = embeddingTable.rows
        self.modelWidth = embeddingTable.columns
        self.expertCount = first.routed.expertCount
        self.topK = first.routed.topK
        self.normTopKProb = normTopKProb
        self.context = context
        self.ropeTheta = ropeTheta
        self.rmsNormEps = rmsNormEps
        self.stopTokens = stopTokens
        self.mappedEmbeddingBytes = embeddingTable.mappedBytes
        self.loadedFromWeightCache = loadedFromWeightCache
        self.metal = metal
        self.mpp = try metal.mpp()
        self.gpuKernels = try? metal.compactKernels()
        self.vocabulary = vocabulary

        var total = 0
        var resident = 0
        var mapped = embeddingTable.mappedBytes
        func account(_ w: ResidentPackedWeights) {
            let len = w.bytesLength + w.scalesLength
            total += len
            if w.zeroCopyMapped { mapped += len } else { resident += len }
        }
        account(lmHead)
        for l in layers {
            account(l.qkvProj)
            account(l.oProj)
            let routedBytes = l.routed.expertCount * l.routed.bytesPerExpert
            total += routedBytes
            if l.routed.zeroCopyMapped { mapped += routedBytes } else { resident += routedBytes }
            if let sGU = l.sharedGateUp { account(sGU) }
            if let sDn = l.sharedDown { account(sDn) }
        }
        self.totalQ4WeightBytes = total
        self.residentWeightBytes = resident
        self.mappedWeightBytes = mapped
    }

    public func encode(_ text: String) throws -> [Int] {
        guard let vocabulary else {
            throw AdaptiveError("CompactMoEDecoder has no loaded tokenizer vocabulary")
        }
        return try vocabulary.encodeWords(text)
    }

    public func decode(_ tokens: [Int], skipSpecial: Bool = false) throws -> String {
        guard let vocabulary else {
            throw AdaptiveError("CompactMoEDecoder has no loaded tokenizer vocabulary")
        }
        return try vocabulary.decode(tokens, skipSpecial: skipSpecial)
    }

    /// One-line text generation using lossless GPU-resident MoE speculative decoding
    /// (`SuffixNGramDraft` + `MoEHorizonPolicy`) or pure AR greedy decode.
    public func generate(
        _ prompt: String,
        maxTokens: Int = 64,
        speculative: Bool = true,
        maxDraftTokens: Int = 5,
        kvPrecision: KVStoragePrecision = .float16
    ) async throws -> (tokens: [Int], text: String, elapsedMS: Double, acceptedDraftTokens: Int, totalDraftTokens: Int) {
        let promptTokens = try encode(prompt)
        let target = try CompactMoESpeculativeTarget(model: self, kvPrecision: kvPrecision)
        if speculative {
            let dec = try HeterogeneousSpeculativeDecoder(
                draft: SuffixNGramDraft(maxNGramOrder: 4),
                target: target,
                maxDraftTokens: maxDraftTokens,
                moePolicy: MoEHorizonPolicy())
            let gen = try await dec.generate(prompt: promptTokens, maximumTokens: maxTokens)
            return (
                gen.tokens,
                try decode(gen.tokens, skipSpecial: true),
                gen.elapsedMS,
                gen.acceptedDraftTokens,
                gen.totalDraftTokens)
        } else {
            let ar = try await target.generateGreedyAR(prompt: promptTokens, maximumTokens: maxTokens)
            return (
                ar.tokens,
                try decode(ar.tokens, skipSpecial: true),
                ar.elapsedMS,
                0,
                0)
        }
    }

    func withStopTokens(_ stopTokens: Set<Int>) throws -> CompactMoEDecoder {
        try CompactMoEDecoder(
            layers: layers, attention: attention, embeddingTable: embeddingTable,
            finalNorm: finalNorm, lmHead: lmHead, context: context,
            ropeTheta: ropeTheta, rmsNormEps: rmsNormEps, stopTokens: stopTokens,
            metal: metal, identity: identity, family: family,
            normTopKProb: normTopKProb, loadedFromWeightCache: loadedFromWeightCache,
            vocabulary: vocabulary)
    }

    /// Streams a Hugging Face MoE Safetensors checkpoint (`qwen2_moe`, `qwen3_moe`,
    /// or `mixtral`; single-shard or `model.safetensors.index.json` multi-shard)
    /// into Q4 GPU-resident weights with zero-copy `mmap` token embeddings and
    /// optional `.aqpack` zero-copy weight caching (`CompactWeightCache`).
    public convenience init(
        at directory: URL,
        groupSize: Int = 64,
        metal: MetalExecutor? = nil,
        trustedDigest: String? = nil,
        budget: Int? = nil,
        weightCache: CompactWeightCache? = .shared
    ) throws {
        try require(groupSize > 0, "groupSize must be positive")
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let config = try MoEConfiguration.read(AssetInventory.checkedURL(root, "config.json"))
        let executor = try metal ?? MetalExecutor()
        let resolvedBudget = budget ?? SiliconCapabilities.current(device: executor.device)
            .recommendedBudgets(availableBytes: Resources.current().available).stateBudgetBytes * 2
        let mode = CompactWeightMode.quantizedQ4(groupSize: groupSize)
        let parameters = try Parameters(
            at: root, budget: resolvedBudget, compactBytesPerElement: mode.budgetBytesPerElement,
            fileDigestCache: trustedDigest == nil ? weightCache : nil)
        try require(trustedDigest == nil || trustedDigest == parameters.identity, "unexpected MoE model digest")
        let vocab = try Vocabulary(AssetInventory.checkedURL(root, "tokenizer.json"), prepareEncoding: true)

        let d = config.hiddenSize
        let g = config.attention
        let eCount = config.numExperts
        let eHidden = config.moeIntermediateSize
        let expertGS = min(max(1, groupSize), min(d, eHidden))
        let modeKey = "moe-q4-g\(groupSize)-v1"
        var consumed = Set<String>()

        func readVector(_ name: String, _ expectedWidth: Int) throws -> [Float] {
            consumed.insert(name)
            return try parameters.read(name, [expectedWidth])
        }

        func checkLocation(_ name: String, _ rows: Int, _ cols: Int) throws {
            consumed.insert(name)
            guard let loc = parameters.locations[name], loc.shape == [rows, cols] else {
                throw AdaptiveError("missing or mismatched MoE weight \(name)")
            }
        }

        func packQ4(_ name: String, _ rows: Int, _ cols: Int) throws -> PackedWeights {
            consumed.insert(name)
            return try autoreleasepool {
                let mat = try parameters.matrix(name, rows, cols)
                let gs = min(max(1, groupSize), cols)
                return try PackedWeights(mat, bits: 4, groupSize: gs)
            }
        }

        func expertKeys(_ l: Int) -> (router: String, prefix: String, up: String, gate: String, down: String) {
            let p = "model.layers.\(l)."
            switch config.family {
            case .mixtral:
                return (p + "block_sparse_moe.gate.weight", p + "block_sparse_moe.experts.", ".w3.weight", ".w1.weight", ".w2.weight")
            case .qwen2Moe, .qwen3Moe:
                return (p + "mlp.gate.weight", p + "mlp.experts.", ".up_proj.weight", ".gate_proj.weight", ".down_proj.weight")
            }
        }

        // Zero-copy demand-paged embedding table.
        let embName = "model.embed_tokens.weight"
        guard let embLoc = parameters.locations[embName],
            embLoc.shape == [config.vocabSize, d]
        else { throw AdaptiveError("invalid MoE embedding weight shape") }
        try require(
            embLoc.dtype == .float16 || embLoc.dtype == .bfloat16 || embLoc.dtype == .float32,
            "unsupported MoE embedding dtype: \(embLoc.dtype)")
        consumed.insert(embName)
        let mappedEmb = try parameters.mapWeight(embName, device: nil)

        let headName: String
        if config.tieWordEmbeddings {
            if parameters.names.contains("lm_head.weight") {
                consumed.insert("lm_head.weight")
                let tiedMapped = try parameters.mapWeight("lm_head.weight", device: nil)
                try require(
                    tiedMapped.shape == mappedEmb.shape && tiedMapped.dtype == mappedEmb.dtype,
                    "tied MoE token head shape/dtype differs from embeddings")
                let matches: Bool = tiedMapped.withUnsafeBytes { a in
                    mappedEmb.withUnsafeBytes { b in
                        a.count == b.count && memcmp(a.baseAddress!, b.baseAddress!, a.count) == 0
                    }
                }
                try require(matches, "tied MoE token head differs from embeddings")
                headName = "lm_head.weight"
            } else {
                headName = embName
            }
        } else {
            headName = "lm_head.weight"
        }
        try checkLocation(headName, config.vocabSize, d)
        let finalNorm = try readVector("model.norm.weight", d)

        // Build `.aqpack` tensor descriptors for ALL Q4 weights (fused QKV, O, routed banks, shared GateUp/Down, lm_head).
        var descriptors = [CompactWeightCache.TensorDescriptor]()
        descriptors.reserveCapacity(1 + config.layers * (config.sharedExpertIntermediateSize != nil ? 7 : 5))
        descriptors.append(.init(
            name: "lm_head", rows: config.vocabSize, columns: d, bits: 4, groupSize: min(max(1, groupSize), d)))
        for l in 0..<config.layers {
            let lp = "L\(l)."
            descriptors.append(.init(
                name: lp + "qkv", rows: g.queryWidth + 2 * g.kvWidth, columns: d,
                bits: 4, groupSize: min(max(1, groupSize), d)))
            descriptors.append(.init(
                name: lp + "o", rows: d, columns: g.queryWidth,
                bits: 4, groupSize: min(max(1, groupSize), g.queryWidth)))
            descriptors.append(.init(name: lp + "routed.up", rows: eCount * eHidden, columns: d, bits: 4, groupSize: expertGS))
            descriptors.append(.init(name: lp + "routed.gate", rows: eCount * eHidden, columns: d, bits: 4, groupSize: expertGS))
            descriptors.append(.init(name: lp + "routed.down", rows: eCount * d, columns: eHidden, bits: 4, groupSize: expertGS))
            if let sh = config.sharedExpertIntermediateSize {
                descriptors.append(.init(
                    name: lp + "sharedGateUp", rows: 2 * sh, columns: d,
                    bits: 4, groupSize: min(max(1, groupSize), d)))
                descriptors.append(.init(
                    name: lp + "sharedDown", rows: d, columns: sh,
                    bits: 4, groupSize: min(max(1, groupSize), sh)))
            }
        }

        // Validate all source safetensors shapes upfront & mark consumed (even on `.aqpack` cache hit).
        var routers = [Matrix]()
        routers.reserveCapacity(config.layers)
        var inNorms = [[Float]](), postNorms = [[Float]]()
        var qBiases = [[Float]?](), kBiases = [[Float]?](), vBiases = [[Float]?]()
        var qNorms = [[Float]?](), kNorms = [[Float]?]()
        var sharedGates = [[Float]?]()
        for l in 0..<config.layers {
            let p = "model.layers.\(l)."
            inNorms.append(try readVector(p + "input_layernorm.weight", d))
            postNorms.append(try readVector(p + "post_attention_layernorm.weight", d))
            try checkLocation(p + "self_attn.q_proj.weight", g.queryWidth, d)
            try checkLocation(p + "self_attn.k_proj.weight", g.kvWidth, d)
            try checkLocation(p + "self_attn.v_proj.weight", g.kvWidth, d)
            try checkLocation(p + "self_attn.o_proj.weight", d, g.queryWidth)
            qBiases.append(parameters.names.contains(p + "self_attn.q_proj.bias")
                ? try readVector(p + "self_attn.q_proj.bias", g.queryWidth) : nil)
            kBiases.append(parameters.names.contains(p + "self_attn.k_proj.bias")
                ? try readVector(p + "self_attn.k_proj.bias", g.kvWidth) : nil)
            vBiases.append(parameters.names.contains(p + "self_attn.v_proj.bias")
                ? try readVector(p + "self_attn.v_proj.bias", g.kvWidth) : nil)
            qNorms.append(parameters.names.contains(p + "self_attn.q_norm.weight")
                ? try readVector(p + "self_attn.q_norm.weight", g.width) : nil)
            kNorms.append(parameters.names.contains(p + "self_attn.k_norm.weight")
                ? try readVector(p + "self_attn.k_norm.weight", g.width) : nil)

            let ek = expertKeys(l)
            consumed.insert(ek.router)
            routers.append(try parameters.matrix(ek.router, eCount, d))
            for e in 0..<eCount {
                try checkLocation(ek.prefix + "\(e)" + ek.up, eHidden, d)
                try checkLocation(ek.prefix + "\(e)" + ek.gate, eHidden, d)
                try checkLocation(ek.prefix + "\(e)" + ek.down, d, eHidden)
            }
            if let sh = config.sharedExpertIntermediateSize {
                try checkLocation(p + "mlp.shared_expert.up_proj.weight", sh, d)
                try checkLocation(p + "mlp.shared_expert.gate_proj.weight", sh, d)
                try checkLocation(p + "mlp.shared_expert.down_proj.weight", d, sh)
                let segName = p + "mlp.shared_expert_gate.weight"
                if parameters.names.contains(segName) {
                    consumed.insert(segName)
                    guard let loc = parameters.locations[segName],
                        loc.shape == [1, d] || loc.shape == [d]
                    else { throw AdaptiveError("invalid shared_expert_gate shape for \(segName)") }
                    sharedGates.append(try parameters.read(segName, loc.shape))
                } else {
                    sharedGates.append(nil)
                }
            } else {
                sharedGates.append(nil)
            }
        }
        try require(consumed == parameters.names, "unexpected MoE parameters")

        func validateCached(_ map: [String: ResidentPackedWeights]) -> Bool {
            guard map.count == descriptors.count else { return false }
            for desc in descriptors {
                guard let entry = map[desc.name],
                    entry.rows == desc.rows, entry.columns == desc.columns,
                    entry.bits == desc.bits, entry.groupSize == desc.groupSize
                else { return false }
            }
            return true
        }

        var cachedWeights: [String: ResidentPackedWeights]?
        var cacheHit = false
        if let cache = weightCache {
            if let loaded = cache.loadZeroCopy(identity: parameters.identity, modeKey: modeKey, on: executor),
                validateCached(loaded)
            {
                cachedWeights = loaded
                cacheHit = true
            } else {
                let producedOK: Bool = (try? {
                    try cache.saveStreaming(
                        identity: parameters.identity, modeKey: modeKey, descriptors: descriptors
                    ) { desc in
                        if desc.name == "lm_head" {
                            let mat = try parameters.matrix(headName, config.vocabSize, d)
                            return try PackedWeights(mat, bits: 4, groupSize: desc.groupSize)
                        }
                        let parts = desc.name.split(separator: ".", maxSplits: 1)
                        let l = Int(parts[0].dropFirst())!
                        let kind = String(parts[1])
                        let p = "model.layers.\(l)."
                        let ek = expertKeys(l)
                        switch kind {
                        case "qkv":
                            let qP = try PackedWeights(try parameters.matrix(p + "self_attn.q_proj.weight", g.queryWidth, d), bits: 4, groupSize: desc.groupSize)
                            let kP = try PackedWeights(try parameters.matrix(p + "self_attn.k_proj.weight", g.kvWidth, d), bits: 4, groupSize: desc.groupSize)
                            let vP = try PackedWeights(try parameters.matrix(p + "self_attn.v_proj.weight", g.kvWidth, d), bits: 4, groupSize: desc.groupSize)
                            return try PackedWeights.concatenateRowWise([qP, kP, vP])
                        case "o":
                            return try PackedWeights(try parameters.matrix(p + "self_attn.o_proj.weight", d, g.queryWidth), bits: 4, groupSize: desc.groupSize)
                        case "routed.up":
                            var list = [PackedWeights](); list.reserveCapacity(eCount)
                            for e in 0..<eCount {
                                list.append(try autoreleasepool {
                                    try PackedWeights(try parameters.matrix(ek.prefix + "\(e)" + ek.up, eHidden, d), bits: 4, groupSize: expertGS)
                                })
                            }
                            return try PackedWeights.concatenateRowWise(list)
                        case "routed.gate":
                            var list = [PackedWeights](); list.reserveCapacity(eCount)
                            for e in 0..<eCount {
                                list.append(try autoreleasepool {
                                    try PackedWeights(try parameters.matrix(ek.prefix + "\(e)" + ek.gate, eHidden, d), bits: 4, groupSize: expertGS)
                                })
                            }
                            return try PackedWeights.concatenateRowWise(list)
                        case "routed.down":
                            var list = [PackedWeights](); list.reserveCapacity(eCount)
                            for e in 0..<eCount {
                                list.append(try autoreleasepool {
                                    try PackedWeights(try parameters.matrix(ek.prefix + "\(e)" + ek.down, d, eHidden), bits: 4, groupSize: expertGS)
                                })
                            }
                            return try PackedWeights.concatenateRowWise(list)
                        case "sharedGateUp":
                            let sh = config.sharedExpertIntermediateSize!
                            let gP = try PackedWeights(try parameters.matrix(p + "mlp.shared_expert.gate_proj.weight", sh, d), bits: 4, groupSize: desc.groupSize)
                            let uP = try PackedWeights(try parameters.matrix(p + "mlp.shared_expert.up_proj.weight", sh, d), bits: 4, groupSize: desc.groupSize)
                            return try PackedWeights.concatenateRowWise([gP, uP])
                        case "sharedDown":
                            let sh = config.sharedExpertIntermediateSize!
                            return try PackedWeights(try parameters.matrix(p + "mlp.shared_expert.down_proj.weight", d, sh), bits: 4, groupSize: desc.groupSize)
                        default:
                            throw AdaptiveError("unknown MoE .aqpack descriptor \(desc.name)")
                        }
                    }
                    return true
                }()) ?? false
                if producedOK,
                    let loaded = cache.loadZeroCopy(identity: parameters.identity, modeKey: modeKey, on: executor),
                    validateCached(loaded)
                {
                    cachedWeights = loaded
                    cacheHit = true
                }
            }
        }

        let lmHead: ResidentPackedWeights
        var layers = [Layer]()
        layers.reserveCapacity(config.layers)
        if let cw = cachedWeights {
            lmHead = cw["lm_head"]!
            for l in 0..<config.layers {
                let lp = "L\(l)."
                let routed = try QuantizedMetalExperts(
                    router: routers[l],
                    upBank: cw[lp + "routed.up"]!,
                    gateBank: cw[lp + "routed.gate"]!,
                    downBank: cw[lp + "routed.down"]!,
                    expertCount: eCount, topK: config.topK,
                    normTopKProb: config.normTopKProb, metal: executor)
                layers.append(try Layer(
                    inputNorm: inNorms[l], postNorm: postNorms[l],
                    qkvProj: cw[lp + "qkv"]!, oProj: cw[lp + "o"]!,
                    qBias: qBiases[l], kBias: kBiases[l], vBias: vBiases[l],
                    qNorm: qNorms[l], kNorm: kNorms[l],
                    routed: routed,
                    sharedGateUp: cw[lp + "sharedGateUp"],
                    sharedDown: cw[lp + "sharedDown"],
                    sharedExpertGate: sharedGates[l],
                    metal: executor))
            }
        } else {
            lmHead = try packQ4(headName, config.vocabSize, d).prepareResident(on: executor)
            for l in 0..<config.layers {
                try Task.checkCancellation()
                let layer = try autoreleasepool { () throws -> Layer in
                    let p = "model.layers.\(l)."
                    let qP = try packQ4(p + "self_attn.q_proj.weight", g.queryWidth, d)
                    let kP = try packQ4(p + "self_attn.k_proj.weight", g.kvWidth, d)
                    let vP = try packQ4(p + "self_attn.v_proj.weight", g.kvWidth, d)
                    let qkvProj = try PackedWeights.concatenateRowWise([qP, kP, vP]).prepareResident(on: executor)
                    let oProj = try packQ4(p + "self_attn.o_proj.weight", d, g.queryWidth).prepareResident(on: executor)

                    let ek = expertKeys(l)
                    var packedExperts = [(up: PackedWeights, gate: PackedWeights, down: PackedWeights)]()
                    packedExperts.reserveCapacity(eCount)
                    for e in 0..<eCount {
                        try Task.checkCancellation()
                        let packed = try autoreleasepool { () throws -> (up: PackedWeights, gate: PackedWeights, down: PackedWeights) in
                            let u = try PackedWeights(parameters.matrix(ek.prefix + "\(e)" + ek.up, eHidden, d), bits: 4, groupSize: expertGS)
                            let gt = try PackedWeights(parameters.matrix(ek.prefix + "\(e)" + ek.gate, eHidden, d), bits: 4, groupSize: expertGS)
                            let dn = try PackedWeights(parameters.matrix(ek.prefix + "\(e)" + ek.down, d, eHidden), bits: 4, groupSize: expertGS)
                            return (up: u, gate: gt, down: dn)
                        }
                        packedExperts.append(packed)
                    }
                    let routed = try QuantizedMetalExperts(
                        router: routers[l], packedExperts: packedExperts,
                        topK: config.topK, normTopKProb: config.normTopKProb, metal: executor)

                    var sGU: ResidentPackedWeights?, sDown: ResidentPackedWeights?
                    if let sh = config.sharedExpertIntermediateSize {
                        let sg = try packQ4(p + "mlp.shared_expert.gate_proj.weight", sh, d)
                        let su = try packQ4(p + "mlp.shared_expert.up_proj.weight", sh, d)
                        sGU = try PackedWeights.concatenateRowWise([sg, su]).prepareResident(on: executor)
                        sDown = try packQ4(p + "mlp.shared_expert.down_proj.weight", d, sh).prepareResident(on: executor)
                    }
                    return try Layer(
                        inputNorm: inNorms[l], postNorm: postNorms[l],
                        qkvProj: qkvProj, oProj: oProj,
                        qBias: qBiases[l], kBias: kBiases[l], vBias: vBiases[l],
                        qNorm: qNorms[l], kNorm: kNorms[l],
                        routed: routed,
                        sharedGateUp: sGU, sharedDown: sDown,
                        sharedExpertGate: sharedGates[l],
                        metal: executor)
                }
                layers.append(layer)
            }
        }

        try self.init(
            layers: layers,
            attention: g,
            embeddingTable: .mapped(mappedEmb),
            finalNorm: finalNorm,
            lmHead: lmHead,
            context: config.maxPositionEmbeddings,
            ropeTheta: config.ropeTheta,
            rmsNormEps: config.rmsNormEps,
            stopTokens: config.stopTokens,
            metal: executor,
            identity: parameters.identity,
            family: config.family,
            normTopKProb: config.normTopKProb,
            loadedFromWeightCache: cacheHit,
            vocabulary: vocab)
    }

    /// Generates a deterministic in-memory Q4 `CompactMoEDecoder` (no downloads)
    /// for lossless SD parity tests and Apple M4 hardware benchmarking.
    public static func makeSynthetic(
        layers layerCount: Int,
        modelWidth: Int,
        expertHidden: Int,
        expertCount: Int,
        topK: Int,
        sharedHidden: Int? = nil,
        heads: Int,
        kvHeads: Int,
        vocabSize: Int,
        context: Int,
        stopTokens: Set<Int> = [],
        coactivationPool: Int? = nil,
        groupSize: Int = 64,
        seed: UInt64 = 42,
        metal: MetalExecutor
    ) throws -> CompactMoEDecoder {
        try require(
            layerCount > 0 && modelWidth > 0 && modelWidth.isMultiple(of: heads)
                && heads.isMultiple(of: kvHeads) && vocabSize > 0 && context > 0
                && expertCount >= 2 && (1...expertCount).contains(topK),
            "invalid synthetic CompactMoEDecoder configuration")
        let headWidth = modelWidth / heads
        let attention = try Attention(heads: heads, kvHeads: kvHeads, width: headWidth)

        var state = seed &* 6364136223846793005 &+ 1442695040888963407
        func randMatrix(_ rows: Int, _ cols: Int, scale: Float) throws -> Matrix {
            var vals = [Float](repeating: 0, count: rows * cols)
            for i in 0..<vals.count {
                state = state &* 6364136223846793005 &+ 1442695040888963407
                let u = Float(Int64(bitPattern: (state >> 40)) - (1 << 23)) / Float(1 << 23)
                vals[i] = u * scale
            }
            return try Matrix(rows: rows, columns: cols, vals)
        }
        func packQ4(_ rows: Int, _ cols: Int, scale: Float) throws -> ResidentPackedWeights {
            let m = try randMatrix(rows, cols, scale: scale)
            return try PackedWeights(m, bits: 4, groupSize: groupSize).prepareResident(on: metal)
        }

        var emb = try randMatrix(vocabSize, modelWidth, scale: 0.35)
        if let pool = coactivationPool, pool > 0 && pool < expertCount {
            var eVals = emb.elements
            for tok in 0..<vocabSize {
                for c in 0..<min(pool, modelWidth) { eVals[tok * modelWidth + c] = 0 }
                eVals[tok * modelWidth + (tok % modelWidth)] = 2.0
            }
            emb = try Matrix(rows: vocabSize, columns: modelWidth, eVals)
        }
        let lmHead = try packQ4(vocabSize, modelWidth, scale: 0.25)
        let ones = [Float](repeating: 1.0, count: modelWidth)
        let weightScale: Float = 0.12 / sqrtf(Float(max(1, modelWidth / 64)))

        var layers = [Layer]()
        layers.reserveCapacity(layerCount)
        for _ in 0..<layerCount {
            try Task.checkCancellation()
            let qP = try PackedWeights(randMatrix(attention.queryWidth, modelWidth, scale: weightScale), bits: 4, groupSize: groupSize)
            let kP = try PackedWeights(randMatrix(attention.kvWidth, modelWidth, scale: weightScale), bits: 4, groupSize: groupSize)
            let vP = try PackedWeights(randMatrix(attention.kvWidth, modelWidth, scale: weightScale), bits: 4, groupSize: groupSize)
            let qkv = try PackedWeights.concatenateRowWise([qP, kP, vP]).prepareResident(on: metal)
            let o = try packQ4(modelWidth, attention.queryWidth, scale: weightScale)

            let router: Matrix
            if let pool = coactivationPool, pool > 0 && pool < expertCount {
                var rVals = try randMatrix(expertCount, modelWidth, scale: 0.1).elements
                for e in 0..<pool { rVals[e * modelWidth + (e % modelWidth)] += 3.0 }
                router = try Matrix(rows: expertCount, columns: modelWidth, rVals)
            } else {
                router = try randMatrix(expertCount, modelWidth, scale: 0.4)
            }

            var packedExperts = [(up: PackedWeights, gate: PackedWeights, down: PackedWeights)]()
            packedExperts.reserveCapacity(expertCount)
            for _ in 0..<expertCount {
                let u = try PackedWeights(randMatrix(expertHidden, modelWidth, scale: weightScale), bits: 4, groupSize: groupSize)
                let g = try PackedWeights(randMatrix(expertHidden, modelWidth, scale: weightScale), bits: 4, groupSize: groupSize)
                let d = try PackedWeights(randMatrix(modelWidth, expertHidden, scale: weightScale), bits: 4, groupSize: groupSize)
                packedExperts.append((up: u, gate: g, down: d))
            }
            let routed = try QuantizedMetalExperts(
                router: router, packedExperts: packedExperts, topK: topK, metal: metal)

            var sGU: ResidentPackedWeights?, sDown: ResidentPackedWeights?
            if let sh = sharedHidden, sh > 0 {
                let sg = try PackedWeights(randMatrix(sh, modelWidth, scale: weightScale), bits: 4, groupSize: groupSize)
                let su = try PackedWeights(randMatrix(sh, modelWidth, scale: weightScale), bits: 4, groupSize: groupSize)
                sGU = try PackedWeights.concatenateRowWise([sg, su]).prepareResident(on: metal)
                sDown = try packQ4(modelWidth, sh, scale: weightScale)
            }
            layers.append(try Layer(
                inputNorm: ones, postNorm: ones, qkvProj: qkv, oProj: o,
                routed: routed, sharedGateUp: sGU, sharedDown: sDown, metal: metal))
        }

        return try CompactMoEDecoder(
            layers: layers, attention: attention, embeddingTable: .matrix(emb), finalNorm: ones,
            lmHead: lmHead, context: context, ropeTheta: 10_000, rmsNormEps: 1e-6,
            stopTokens: stopTokens, metal: metal)
    }

    private func embed(_ tokens: [Int]) throws -> Matrix {
        try embeddingTable.embed(tokens)
    }

    private static func addRowBias(_ x: Matrix, bias: [Float]) throws -> Matrix {
        let cols = x.columns
        try require(bias.count == cols, "bias length mismatch")
        var out = x.elements
        for r in 0..<x.rows {
            let base = r * cols
            for c in 0..<cols {
                out[base + c] += bias[c]
            }
        }
        return try Matrix(rows: x.rows, columns: cols, out)
    }

    private static func applyHeadRMSNorm(
        _ x: Matrix, heads: Int, headWidth: Int, weight: [Float], eps: Float
    ) throws -> Matrix {
        try require(weight.count == headWidth, "head RMSNorm weight length mismatch")
        let cols = x.columns
        var out = x.elements
        for r in 0..<x.rows {
            let rowBase = r * cols
            for h in 0..<heads {
                let hBase = rowBase + h * headWidth
                var sumSq: Float = 0
                for c in 0..<headWidth {
                    let v = out[hBase + c]
                    sumSq = sumSq.addingProduct(v, v)
                }
                let inv = 1.0 / sqrtf(sumSq / Float(headWidth) + eps)
                for c in 0..<headWidth {
                    out[hBase + c] = out[hBase + c] * inv * weight[c]
                }
            }
        }
        return try Matrix(rows: x.rows, columns: cols, out)
    }

    private static func rmsNorm(_ x: Matrix, weight: [Float], eps: Float) throws -> Matrix {
        let cols = x.columns
        var out = [Float](repeating: 0, count: x.elements.count)
        for r in 0..<x.rows {
            let base = r * cols
            var sumSq: Float = 0
            for c in 0..<cols {
                let v = x.elements[base + c]
                sumSq = sumSq.addingProduct(v, v)
            }
            let inv = 1.0 / sqrtf(sumSq / Float(cols) + eps)
            for c in 0..<cols {
                out[base + c] = x.elements[base + c] * inv * weight[c]
            }
        }
        return try Matrix(rows: x.rows, columns: cols, out)
    }

    private static func applyRoPE(
        _ x: Matrix, heads: Int, headWidth: Int, startPosition: Int, theta: Float
    ) throws -> Matrix {
        let half = headWidth / 2
        let cols = x.columns
        var out = x.elements
        for r in 0..<x.rows {
            let pos = Float(startPosition + r)
            let rowBase = r * cols
            for h in 0..<heads {
                let hBase = rowBase + h * headWidth
                for i in 0..<half {
                    let freq = pos * powf(theta, -Float(2 * i) / Float(headWidth))
                    let c = cosf(freq), s = sinf(freq)
                    let x0 = out[hBase + i]
                    let x1 = out[hBase + i + half]
                    out[hBase + i] = x0 * c - x1 * s
                    out[hBase + i + half] = x0 * s + x1 * c
                }
            }
        }
        return try Matrix(rows: x.rows, columns: cols, out)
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

    private func encodeLayersAndFinalNorm(
        on command: any MTLCommandBuffer,
        encoder: inout (any MTLComputeCommandEncoder)?,
        kernels: CompactGPUKernels,
        tokens: [Int],
        at startPosition: Int,
        kvCaches: [CompactGPUKVLayer],
        scratch: GPUScratch,
        preferExactRowParity: Bool,
        strategy: QuantizedMetalExperts.ExecutionStrategy
    ) throws {
        let rows = tokens.count
        let xHalfPtr = scratch.xBuf.contents().assumingMemoryBound(to: Float16.self)
        try embeddingTable.embedIntoFP16(tokens, destination: xHalfPtr)
        let qBytes = attention.queryWidth * 2
        let kvBytes = attention.kvWidth * 2

        guard let firstEnc = encoder else { throw AdaptiveError("missing CompactMoE initial encoder") }
        try kernels.encodeRMSNorm(
            on: firstEnc, input: scratch.xBuf, gain: layers[0].inputNormBuf.buffer,
            output: scratch.normBuf, rows: rows, width: modelWidth, epsilon: rmsNormEps)

        for (idx, layer) in layers.enumerated() {
            guard let enc = encoder else { throw AdaptiveError("missing CompactMoE encoder") }
            try mpp.encodeProjection(
                on: enc, input: scratch.normBuf, rows: rows,
                target: .packed(layer.qkvProj), output: scratch.qkvBuf,
                preferExactRowParity: preferExactRowParity)

            let qBuf: any MTLBuffer, qOff: Int
            let kBuf: any MTLBuffer, kOff: Int
            let vBuf: any MTLBuffer, vOff: Int
            if rows == 1 {
                qBuf = scratch.qkvBuf; qOff = 0
                kBuf = scratch.qkvBuf; kOff = qBytes
                vBuf = scratch.qkvBuf; vOff = qBytes + kvBytes
                try kernels.encodeFusedQKVRope(
                    on: enc, qkv: scratch.qkvBuf,
                    qBias: layer.qBiasBuf?.buffer, kBias: layer.kBiasBuf?.buffer,
                    vBias: layer.vBiasBuf?.buffer, qNorm: layer.qNormBuf?.buffer,
                    kNorm: layer.kNormBuf?.buffer, attention: attention,
                    start: startPosition, theta: ropeTheta, epsilon: rmsNormEps)
            } else {
                kernels.encodeSplitQKV(
                    on: enc, qkv: scratch.qkvBuf,
                    q: scratch.qBuf, k: scratch.kBuf, v: scratch.vBuf,
                    rows: rows, qWidth: attention.queryWidth, kvWidth: attention.kvWidth)
                qBuf = scratch.qBuf; qOff = 0
                kBuf = scratch.kBuf; kOff = 0
                vBuf = scratch.vBuf; vOff = 0
                try kernels.encodeBiasHeadNormRope(
                    on: enc, buffer: qBuf, bufferOffset: 0,
                    bias: layer.qBiasBuf?.buffer, headGain: layer.qNormBuf?.buffer,
                    rows: rows, heads: attention.heads, headDim: attention.width,
                    start: startPosition, theta: ropeTheta, epsilon: rmsNormEps, applyRope: true)
                try kernels.encodeBiasHeadNormRope(
                    on: enc, buffer: kBuf, bufferOffset: 0,
                    bias: layer.kBiasBuf?.buffer, headGain: layer.kNormBuf?.buffer,
                    rows: rows, heads: attention.kvHeads, headDim: attention.width,
                    start: startPosition, theta: ropeTheta, epsilon: rmsNormEps, applyRope: true)
                if let vBiasBuf = layer.vBiasBuf?.buffer {
                    try kernels.encodeBiasHeadNormRope(
                        on: enc, buffer: vBuf, bufferOffset: 0,
                        bias: vBiasBuf, headGain: nil,
                        rows: rows, heads: attention.kvHeads, headDim: attention.width,
                        start: startPosition, theta: ropeTheta, epsilon: rmsNormEps, applyRope: false)
                }
            }

            try kernels.encodeAttentionAndAppend(
                on: enc, q: qBuf, qOffset: qOff, k: kBuf, kOffset: kOff, v: vBuf, vOffset: vOff,
                out: scratch.attnBuf, layerKV: kvCaches[idx], attention: attention,
                start: startPosition, rows: rows,
                splitKOut: scratch.splitKOutBuf, splitKStats: scratch.splitKStatsBuf,
                preferExactRowParity: preferExactRowParity)
            try mpp.encodeProjection(
                on: enc, input: scratch.attnBuf, rows: rows,
                target: .packed(layer.oProj), output: scratch.projBuf,
                preferExactRowParity: preferExactRowParity)
            try kernels.encodeBiasResidualRMSNorm(
                on: enc, residual: scratch.xBuf, delta: scratch.projBuf, bias: nil,
                gain: layer.postNormBuf.buffer, normOut: scratch.normBuf,
                rows: rows, width: modelWidth, epsilon: rmsNormEps)

            try layer.routed.encodeOnGPU(
                on: command, encoder: &encoder,
                xHBuf: scratch.normBuf, yHBuf: scratch.moeOutBuf,
                rows: rows, layerIndex: idx, scratch: scratch.moeScratch,
                strategy: strategy)

            guard let encAfter = encoder else { throw AdaptiveError("missing CompactMoE post-router encoder") }
            let hasShared = layer.sharedGateUp != nil && layer.sharedDown != nil
            if let sGU = layer.sharedGateUp, let sDn = layer.sharedDown {
                try mpp.encodeProjection(
                    on: encAfter, input: scratch.normBuf, rows: rows,
                    target: .packed(sGU), output: scratch.sharedGateUpBuf,
                    preferExactRowParity: preferExactRowParity)
                kernels.encodeSwiGLUConcat(
                    on: encAfter, gateUp: scratch.sharedGateUpBuf,
                    gateBias: nil, upBias: nil, output: scratch.sharedActBuf,
                    rows: rows, width: layer.sharedHiddenWidth)
                try mpp.encodeProjection(
                    on: encAfter, input: scratch.sharedActBuf, rows: rows,
                    target: .packed(sDn), output: scratch.sharedOutBuf,
                    preferExactRowParity: preferExactRowParity)
            }
            let nextGainBuf = (idx + 1 < layers.count) ? layers[idx + 1].inputNormBuf.buffer : finalNormBuf.buffer
            try layer.routed.encodeResidualRMSNorm(
                on: encAfter, residual: scratch.xBuf, moeOut: scratch.moeOutBuf,
                sharedOut: hasShared ? scratch.sharedOutBuf : nil,
                gateWeight: layer.sharedExpertGateBuf?.buffer,
                norm2: scratch.normBuf, nextGain: nextGainBuf, normOut: scratch.normBuf,
                rows: rows, width: modelWidth, epsilon: rmsNormEps)
        }
    }

    private func readUniqueTelemetry(from scratch: GPUScratch) -> (unique: Int, selections: Int, bytes: Int) {
        let metaPtr = scratch.moeScratch.uniqueMetaBuf.contents().assumingMemoryBound(to: UInt32.self)
        var totalUnique = 0
        var totalSel = 0
        var totalBytes = 0
        for (idx, layer) in layers.enumerated() {
            let u = Int(metaPtr[idx * 2])
            let s = Int(metaPtr[idx * 2 + 1])
            totalUnique += u
            totalSel += s
            totalBytes += u * layer.routed.bytesPerExpert
        }
        return (totalUnique, totalSel, totalBytes)
    }

    /// Single-command-buffer GPU-resident FP16 forward across all layers,
    /// final RMSNorm, and `lm_head` (computing logits ONLY for the last `neededLogitRows` rows).
    func forwardGPU(
        tokens: [Int],
        at startPosition: Int,
        kvCaches: [CompactGPUKVLayer],
        scratch: GPUScratch,
        neededLogitRows: Int? = nil,
        preferExactRowParity: Bool = true,
        strategy: QuantizedMetalExperts.ExecutionStrategy = .automatic
    ) throws -> (logits: [[Float]], uniqueExperts: Int, selections: Int, logicalRoutedWeightBytes: Int) {
        guard let kernels = gpuKernels else {
            throw AdaptiveError("CompactMoEDecoder GPU-resident pipeline unavailable")
        }
        try require(kvCaches.count == layers.count && !tokens.isEmpty, "invalid CompactMoEDecoder forwardGPU args")
        let rows = tokens.count
        let outRows = min(rows, max(1, neededLogitRows ?? rows))
        try require(startPosition >= 0 && startPosition + rows <= context, "CompactMoEDecoder forwardGPU exceeds context")
        for kv in kvCaches {
            try require(kv.length == startPosition, "inconsistent CompactMoEDecoder GPU KV length")
            try kv.ensureCapacity(for: startPosition + rows)
        }
        try scratch.ensureRowsCapacity(rows)
        let logitsBuf = try scratch.ensureLogitsBuffer(rows: outRows)
        scratch.moeScratch.clearMeta()

        let command = try metal.commandBuffer()
        var encoder: (any MTLComputeCommandEncoder)? = command.makeComputeCommandEncoder()
        guard encoder != nil else { throw AdaptiveError("no CompactMoE GPU compute encoder") }

        do {
            try encodeLayersAndFinalNorm(
                on: command, encoder: &encoder, kernels: kernels,
                tokens: tokens, at: startPosition, kvCaches: kvCaches, scratch: scratch,
                preferExactRowParity: preferExactRowParity, strategy: strategy)
            guard let finalEnc = encoder else { throw AdaptiveError("missing CompactMoE final encoder") }
            let logitStartOffset = (rows - outRows) * modelWidth * 2
            try mpp.encodeProjection(
                on: finalEnc, input: scratch.normBuf, inputOffset: logitStartOffset, rows: outRows,
                target: .packed(lmHead), output: logitsBuf, outputOffset: 0,
                preferExactRowParity: preferExactRowParity)
            finalEnc.endEncoding()
            encoder = nil
        } catch {
            encoder?.endEncoding()
            throw error
        }

        try metal.finish(command)
        try require(scratch.moeScratch.invalidBuf.contents().load(as: UInt32.self) == 0, "non-finite CompactMoE GPU output")
        for kv in kvCaches { kv.commitLength(startPosition + rows) }

        let telemetry = readUniqueTelemetry(from: scratch)
        let ptr = logitsBuf.contents().assumingMemoryBound(to: Float16.self)
        var outLogits = [[Float]]()
        outLogits.reserveCapacity(outRows)
        for r in 0..<outRows {
            let base = r * vocabSize
            var row = [Float](repeating: 0, count: vocabSize)
            for c in 0..<vocabSize { row[c] = Float(ptr[base + c]) }
            outLogits.append(row)
        }
        return (outLogits, telemetry.unique, telemetry.selections, telemetry.bytes)
    }

    /// Zero-readback single-command-buffer GPU-resident greedy forward:
    /// runs device-side `lm_head` argmax and reads back ONLY `outRows * 4` bytes
    /// (zero vocab-sized logits buffer allocation or CPU readback).
    func forwardGPUGreedy(
        tokens: [Int],
        at startPosition: Int,
        kvCaches: [CompactGPUKVLayer],
        scratch: GPUScratch,
        neededTokenRows: Int? = nil,
        preferExactRowParity: Bool = true,
        strategy: QuantizedMetalExperts.ExecutionStrategy = .automatic
    ) throws -> (tokens: [Int], uniqueExperts: Int, selections: Int, logicalRoutedWeightBytes: Int) {
        guard let kernels = gpuKernels else {
            throw AdaptiveError("CompactMoEDecoder GPU-resident pipeline unavailable")
        }
        try require(kvCaches.count == layers.count && !tokens.isEmpty, "invalid CompactMoEDecoder forwardGPUGreedy args")
        let rows = tokens.count
        let outRows = min(rows, max(1, neededTokenRows ?? rows))
        try require(startPosition >= 0 && startPosition + rows <= context, "CompactMoEDecoder forwardGPUGreedy exceeds context")
        for kv in kvCaches {
            try require(kv.length == startPosition, "inconsistent CompactMoEDecoder GPU KV length")
            try kv.ensureCapacity(for: startPosition + rows)
        }
        try scratch.ensureRowsCapacity(rows)
        try scratch.ensureArgmaxCapacity(rows: outRows)
        scratch.moeScratch.clearMeta()

        let command = try metal.commandBuffer()
        var encoder: (any MTLComputeCommandEncoder)? = command.makeComputeCommandEncoder()
        guard encoder != nil else { throw AdaptiveError("no CompactMoE GPU compute encoder") }

        do {
            try encodeLayersAndFinalNorm(
                on: command, encoder: &encoder, kernels: kernels,
                tokens: tokens, at: startPosition, kvCaches: kvCaches, scratch: scratch,
                preferExactRowParity: preferExactRowParity, strategy: strategy)
            guard let finalEnc = encoder else { throw AdaptiveError("missing CompactMoE final encoder") }
            let logitStartOffset = (rows - outRows) * modelWidth * 2
            try mpp.encodeLMHeadArgmaxBatch(
                on: finalEnc, hidden: scratch.normBuf, hiddenOffset: logitStartOffset, rows: outRows,
                target: .packed(lmHead),
                partialVals: scratch.partialValsBuf, partialIds: scratch.partialIdsBuf,
                outIds: scratch.outIdsBuf, outIdsOffset: 0,
                preferExactRowParity: preferExactRowParity)
            finalEnc.endEncoding()
            encoder = nil
        } catch {
            encoder?.endEncoding()
            throw error
        }

        try metal.finish(command)
        try require(scratch.moeScratch.invalidBuf.contents().load(as: UInt32.self) == 0, "non-finite CompactMoE GPU output")
        for kv in kvCaches { kv.commitLength(startPosition + rows) }

        let telemetry = readUniqueTelemetry(from: scratch)
        let idPtr = scratch.outIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
        var outTokens = [Int]()
        outTokens.reserveCapacity(outRows)
        for r in 0..<outRows { outTokens.append(Int(idPtr[r])) }
        return (outTokens, telemetry.unique, telemetry.selections, telemetry.bytes)
    }

    func forward(
        tokens: [Int],
        at startPosition: Int,
        kvCaches: [PagedKV],
        strategy: QuantizedMetalExperts.ExecutionStrategy = .automatic
    ) throws -> (logits: Matrix, uniqueExperts: Int, selections: Int, logicalRoutedWeightBytes: Int) {
        try require(kvCaches.count == layers.count && !tokens.isEmpty, "invalid CompactMoEDecoder forward args")
        var h = try embed(tokens)
        var totalUnique = 0
        var totalSel = 0
        var totalBytes = 0

        for (idx, layer) in layers.enumerated() {
            let norm1 = try Self.rmsNorm(h, weight: layer.inputNorm, eps: rmsNormEps)
            let qkv = try layer.qkvProj.project(norm1)
            var qRaw = try Self.sliceColumns(qkv, startCol: 0, width: attention.queryWidth)
            var kRaw = try Self.sliceColumns(qkv, startCol: attention.queryWidth, width: attention.kvWidth)
            var v = try Self.sliceColumns(qkv, startCol: attention.queryWidth + attention.kvWidth, width: attention.kvWidth)
            if let qBias = layer.qBias { qRaw = try Self.addRowBias(qRaw, bias: qBias) }
            if let kBias = layer.kBias { kRaw = try Self.addRowBias(kRaw, bias: kBias) }
            if let vBias = layer.vBias { v = try Self.addRowBias(v, bias: vBias) }
            if let qNorm = layer.qNorm {
                qRaw = try Self.applyHeadRMSNorm(qRaw, heads: attention.heads, headWidth: attention.width, weight: qNorm, eps: rmsNormEps)
            }
            if let kNorm = layer.kNorm {
                kRaw = try Self.applyHeadRMSNorm(kRaw, heads: attention.kvHeads, headWidth: attention.width, weight: kNorm, eps: rmsNormEps)
            }

            let q = try Self.applyRoPE(qRaw, heads: attention.heads, headWidth: attention.width, startPosition: startPosition, theta: ropeTheta)
            let k = try Self.applyRoPE(kRaw, heads: attention.kvHeads, headWidth: attention.width, startPosition: startPosition, theta: ropeTheta)

            let kv = kvCaches[idx]
            let attn = try startPosition == 0
                ? kv.prefill(query: q, key: k, value: v)
                : kv.decode(query: q, key: k, value: v)
            let attnOut = try layer.oProj.project(attn)
            h = try h.combine(attnOut, +)

            let norm2 = try Self.rmsNorm(h, weight: layer.postNorm, eps: rmsNormEps)
            let moeRes = try layer.routed.run(norm2, metal: metal, strategy: strategy)
            totalUnique += moeRes.uniqueExperts
            totalSel += moeRes.selections
            totalBytes += moeRes.logicalRoutedWeightBytes

            var ffn = moeRes.output
            if let sGU = layer.sharedGateUp, let sDown = layer.sharedDown {
                let gu = try sGU.project(norm2)
                let sh = layer.sharedHiddenWidth
                let g = try Self.sliceColumns(gu, startCol: 0, width: sh).silu()
                let u = try Self.sliceColumns(gu, startCol: sh, width: sh)
                var sOut = try sDown.project(g.combine(u, *))
                if let gateW = layer.sharedExpertGate {
                    let cols = sOut.columns
                    let d = norm2.columns
                    var gated = sOut.elements
                    for r in 0..<sOut.rows {
                        let nBase = r * d
                        var z: Float = 0
                        for c in 0..<d {
                            z = z.addingProduct(gateW[c], norm2.elements[nBase + c])
                        }
                        let s = 1.0 / (1.0 + expf(-z))
                        let oBase = r * cols
                        for c in 0..<cols {
                            gated[oBase + c] *= s
                        }
                    }
                    sOut = try Matrix(rows: sOut.rows, columns: cols, gated)
                }
                ffn = try ffn.combine(sOut, +)
            }
            h = try h.combine(ffn, +)
        }

        let normed = try Self.rmsNorm(h, weight: finalNorm, eps: rmsNormEps)
        let logits = try lmHead.project(normed)
        return (logits, totalUnique, totalSel, totalBytes)
    }
}

/// Stateful GPU-resident (single `MTLCommandBuffer` per step) speculative target
/// verifier backed by Q4 `CompactMoEDecoder` with FP16/INT8 KV, `O(1)` rollback,
/// and zero-readback device-side `lm_head` argmax for greedy verification.
/// Falls back cleanly to `PagedKV` if the GPU-resident pipeline is unavailable.
public actor CompactMoESpeculativeTarget: SpeculativeTargetModel {
    public nonisolated let backend: Backend = .metal
    public nonisolated let stopTokens: Set<Int>
    public let model: CompactMoEDecoder
    public let kvPrecision: KVStoragePrecision

    private let budget: MemoryBudget
    private let gpuCaches: [CompactGPUKVLayer]?
    private let gpuScratch: CompactMoEDecoder.GPUScratch?
    private let cpuCaches: [PagedKV]?
    private var cachedTokens = [Int]()

    public private(set) var totalTokensComputed = 0
    public private(set) var rollbackCount = 0
    public private(set) var gpuCommandBuffersSubmitted = 0
    public private(set) var totalUniqueExperts = 0
    public private(set) var totalSelections = 0
    public private(set) var totalLogicalRoutedWeightBytes = 0

    public init(
        model: CompactMoEDecoder,
        kvPrecision: KVStoragePrecision = .float16,
        pageSize: Int = 16,
        budgetBytes: Int = 256 * 1024 * 1024
    ) throws {
        self.model = model
        self.kvPrecision = kvPrecision
        self.stopTokens = model.stopTokens
        let localBudget = try MemoryBudget(bytes: budgetBytes)
        self.budget = localBudget
        if model.supportsGPUResidentPipeline {
            self.gpuCaches = try (0..<model.layers.count).map { _ in
                try CompactGPUKVLayer(
                    attention: model.attention, limit: model.context, window: nil,
                    precision: kvPrecision, metal: model.metal, budget: localBudget)
            }
            self.gpuScratch = try CompactMoEDecoder.GPUScratch(model: model, initialRows: 16)
            self.cpuCaches = nil
        } else {
            self.gpuCaches = nil
            self.gpuScratch = nil
            self.cpuCaches = try (0..<model.layers.count).map { _ in
                try PagedKV(
                    attention: model.attention, pageSize: pageSize,
                    limit: model.context, budget: localBudget, precision: kvPrecision)
            }
        }
    }

    public func reset() {
        if let gpuCaches { for kv in gpuCaches { kv.reset() } }
        if let cpuCaches { for kv in cpuCaches { kv.reset() } }
        cachedTokens.removeAll()
    }

    public func resetCounters() {
        totalTokensComputed = 0
        rollbackCount = 0
        gpuCommandBuffersSubmitted = 0
        totalUniqueExperts = 0
        totalSelections = 0
        totalLogicalRoutedWeightBytes = 0
    }

    private static func argmax(_ row: [Float]) -> Int {
        var bestI = 0
        var bestV = -Float.infinity
        for i in row.indices where row[i] > bestV {
            bestV = row[i]
            bestI = i
        }
        return bestI
    }

    public func verifyBatch(prefix: [Int], draftTokens: [Int]) async throws -> [[Float]] {
        try await verifyBatchDetailed(prefix: prefix, draftTokens: draftTokens).logits
    }

    public func verifyBatchDetailed(
        prefix: [Int], draftTokens: [Int]
    ) async throws -> (logits: [[Float]], telemetry: SpeculativeVerificationTelemetry?) {
        try require(!prefix.isEmpty, "empty CompactMoE speculative prefix")
        let full = prefix + draftTokens
        try require(full.count <= model.context, "CompactMoE verification exceeds context limit")

        var lcp = 0
        let commonLimit = min(cachedTokens.count, prefix.count)
        while lcp < commonLimit && cachedTokens[lcp] == prefix[lcp] { lcp += 1 }
        let keep = min(lcp, prefix.count - 1)
        let neededCount = draftTokens.count + 1

        let rows: [[Float]]
        let uExperts: Int
        let sels: Int
        let lBytes: Int

        do {
            if let gpuCaches, let gpuScratch {
                let res: (logits: [[Float]], uniqueExperts: Int, selections: Int, logicalRoutedWeightBytes: Int)
                if keep > 0 && gpuCaches.allSatisfy({ $0.canRollback(to: keep) }) {
                    if keep < cachedTokens.count { rollbackCount += 1 }
                    for kv in gpuCaches { try kv.rollback(to: keep) }
                    let suffix = Array(full[keep...])
                    res = try model.forwardGPU(
                        tokens: suffix, at: keep, kvCaches: gpuCaches, scratch: gpuScratch,
                        neededLogitRows: neededCount, preferExactRowParity: true)
                    totalTokensComputed += suffix.count
                } else {
                    for kv in gpuCaches { kv.reset() }
                    res = try model.forwardGPU(
                        tokens: full, at: 0, kvCaches: gpuCaches, scratch: gpuScratch,
                        neededLogitRows: neededCount, preferExactRowParity: true)
                    totalTokensComputed += full.count
                }
                gpuCommandBuffersSubmitted += 1
                rows = res.logits
                uExperts = res.uniqueExperts
                sels = res.selections
                lBytes = res.logicalRoutedWeightBytes
            } else if let cpuCaches {
                let res: (logits: Matrix, uniqueExperts: Int, selections: Int, logicalRoutedWeightBytes: Int)
                if keep > 0 && cpuCaches.allSatisfy({ $0.canRollback(to: keep) }) {
                    if keep < cachedTokens.count { rollbackCount += 1 }
                    for kv in cpuCaches { try kv.rollback(to: keep) }
                    let suffix = Array(full[keep...])
                    res = try model.forward(tokens: suffix, at: keep, kvCaches: cpuCaches)
                    totalTokensComputed += suffix.count
                } else {
                    for kv in cpuCaches { kv.reset() }
                    res = try model.forward(tokens: full, at: 0, kvCaches: cpuCaches)
                    totalTokensComputed += full.count
                }
                let vocab = model.vocabSize
                let startRow = res.logits.rows - neededCount
                var extracted = [[Float]]()
                extracted.reserveCapacity(neededCount)
                for r in startRow..<res.logits.rows {
                    let base = r * vocab
                    extracted.append(Array(res.logits.elements[base..<(base + vocab)]))
                }
                rows = extracted
                uExperts = res.uniqueExperts
                sels = res.selections
                lBytes = res.logicalRoutedWeightBytes
            } else {
                throw AdaptiveError("CompactMoESpeculativeTarget has no initialized KV cache")
            }
            cachedTokens = full
        } catch {
            reset()
            throw error
        }

        totalUniqueExperts += uExperts
        totalSelections += sels
        totalLogicalRoutedWeightBytes += lBytes

        let telemetry = SpeculativeVerificationTelemetry(
            uniqueExperts: uExperts,
            selections: sels,
            logicalRoutedWeightBytes: lBytes,
            expertLayers: model.layers.count,
            topK: model.topK,
            totalExperts: model.expertCount)
        return (rows, telemetry)
    }

    public func verifyBatchGreedyDetailed(
        prefix: [Int], draftTokens: [Int]
    ) async throws -> (tokens: [Int], telemetry: SpeculativeVerificationTelemetry?) {
        guard let gpuCaches, let gpuScratch else {
            let (rows, telemetry) = try await verifyBatchDetailed(prefix: prefix, draftTokens: draftTokens)
            return (rows.map(Self.argmax), telemetry)
        }
        try require(!prefix.isEmpty, "empty CompactMoE speculative prefix")
        let full = prefix + draftTokens
        try require(full.count <= model.context, "CompactMoE verification exceeds context limit")

        var lcp = 0
        let commonLimit = min(cachedTokens.count, prefix.count)
        while lcp < commonLimit && cachedTokens[lcp] == prefix[lcp] { lcp += 1 }
        let keep = min(lcp, prefix.count - 1)
        let neededCount = draftTokens.count + 1

        let res: (tokens: [Int], uniqueExperts: Int, selections: Int, logicalRoutedWeightBytes: Int)
        do {
            if keep > 0 && gpuCaches.allSatisfy({ $0.canRollback(to: keep) }) {
                if keep < cachedTokens.count { rollbackCount += 1 }
                for kv in gpuCaches { try kv.rollback(to: keep) }
                let suffix = Array(full[keep...])
                res = try model.forwardGPUGreedy(
                    tokens: suffix, at: keep, kvCaches: gpuCaches, scratch: gpuScratch,
                    neededTokenRows: neededCount, preferExactRowParity: true)
                totalTokensComputed += suffix.count
            } else {
                for kv in gpuCaches { kv.reset() }
                res = try model.forwardGPUGreedy(
                    tokens: full, at: 0, kvCaches: gpuCaches, scratch: gpuScratch,
                    neededTokenRows: neededCount, preferExactRowParity: true)
                totalTokensComputed += full.count
            }
            gpuCommandBuffersSubmitted += 1
            cachedTokens = full
        } catch {
            reset()
            throw error
        }

        totalUniqueExperts += res.uniqueExperts
        totalSelections += res.selections
        totalLogicalRoutedWeightBytes += res.logicalRoutedWeightBytes

        let telemetry = SpeculativeVerificationTelemetry(
            uniqueExperts: res.uniqueExperts,
            selections: res.selections,
            logicalRoutedWeightBytes: res.logicalRoutedWeightBytes,
            expertLayers: model.layers.count,
            topK: model.topK,
            totalExperts: model.expertCount)
        return (res.tokens, telemetry)
    }

    /// Reference single-token autoregressive greedy decode on the exact same
    /// Q4 `CompactMoEDecoder` + GPU-resident FP16/INT8 KV (`γ = 0`, zero-readback GPU argmax).
    public func generateGreedyAR(
        prompt: [Int], maximumTokens: Int
    ) throws -> (tokens: [Int], elapsedMS: Double, uniqueExperts: Int, logicalBytes: Int, layerCalls: Int) {
        try require(
            !prompt.isEmpty && maximumTokens > 0 && prompt.count + maximumTokens <= model.context,
            "invalid CompactMoE AR prompt")
        let arBudget = try MemoryBudget(bytes: budget.limit)
        let start = ContinuousClock.now
        var emitted = [Int]()
        emitted.reserveCapacity(maximumTokens)
        var dUnique = 0
        var dBytes = 0
        var dLayers = 0
        var pos = prompt.count

        if model.supportsGPUResidentPipeline {
            let arCaches = try (0..<model.layers.count).map { _ in
                try CompactGPUKVLayer(
                    attention: model.attention, limit: model.context, window: nil,
                    precision: kvPrecision, metal: model.metal, budget: arBudget)
            }
            let arScratch = try CompactMoEDecoder.GPUScratch(model: model, initialRows: max(16, prompt.count))
            var res = try model.forwardGPUGreedy(
                tokens: prompt, at: 0, kvCaches: arCaches, scratch: arScratch,
                neededTokenRows: 1, preferExactRowParity: true)
            while emitted.count < maximumTokens {
                let next = res.tokens[0]
                emitted.append(next)
                if stopTokens.contains(next) || emitted.count == maximumTokens { break }
                res = try model.forwardGPUGreedy(
                    tokens: [next], at: pos, kvCaches: arCaches, scratch: arScratch,
                    neededTokenRows: 1, preferExactRowParity: true)
                pos += 1
                dUnique += res.uniqueExperts
                dBytes += res.logicalRoutedWeightBytes
                dLayers += model.layers.count
            }
        } else {
            let arCaches = try (0..<model.layers.count).map { _ in
                try PagedKV(
                    attention: model.attention, pageSize: 16,
                    limit: model.context, budget: arBudget, precision: kvPrecision)
            }
            var res = try model.forward(tokens: prompt, at: 0, kvCaches: arCaches)
            let vocab = model.vocabSize
            while emitted.count < maximumTokens {
                let lastBase = (res.logits.rows - 1) * vocab
                let next = Self.argmax(Array(res.logits.elements[lastBase..<(lastBase + vocab)]))
                emitted.append(next)
                if stopTokens.contains(next) || emitted.count == maximumTokens { break }
                res = try model.forward(tokens: [next], at: pos, kvCaches: arCaches)
                pos += 1
                dUnique += res.uniqueExperts
                dBytes += res.logicalRoutedWeightBytes
                dLayers += model.layers.count
            }
        }
        return (emitted, milliseconds(.now - start), dUnique, dBytes, dLayers)
    }
}
