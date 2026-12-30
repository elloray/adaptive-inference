import Foundation
import Metal

/// Full Q4-quantized causal Mixture-of-Experts Transformer decoder combining:
/// - Q4 `ResidentPackedWeights` for attention `Q/K/V/O`, optional shared expert, and `lm_head`
/// - Branchless `XOR 0x88` `half4` Q4 `QuantizedMetalExperts` for routed sparse experts
/// - FP16 `PagedKV` with `O(1)` rollback for lossless speculative verification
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
    }

    public struct Layer: Sendable {
        let inputNorm: [Float]
        let postNorm: [Float]
        let qProj, kProj, vProj, oProj: ResidentPackedWeights
        let qBias, kBias, vBias: [Float]?
        let qNorm, kNorm: [Float]?
        let routed: QuantizedMetalExperts
        let sharedUp, sharedGate, sharedDown: ResidentPackedWeights?
        let sharedExpertGate: [Float]?

        init(
            inputNorm: [Float],
            postNorm: [Float],
            qProj: ResidentPackedWeights,
            kProj: ResidentPackedWeights,
            vProj: ResidentPackedWeights,
            oProj: ResidentPackedWeights,
            qBias: [Float]? = nil,
            kBias: [Float]? = nil,
            vBias: [Float]? = nil,
            qNorm: [Float]? = nil,
            kNorm: [Float]? = nil,
            routed: QuantizedMetalExperts,
            sharedUp: ResidentPackedWeights? = nil,
            sharedGate: ResidentPackedWeights? = nil,
            sharedDown: ResidentPackedWeights? = nil,
            sharedExpertGate: [Float]? = nil
        ) {
            self.inputNorm = inputNorm
            self.postNorm = postNorm
            self.qProj = qProj
            self.kProj = kProj
            self.vProj = vProj
            self.oProj = oProj
            self.qBias = qBias
            self.kBias = kBias
            self.vBias = vBias
            self.qNorm = qNorm
            self.kNorm = kNorm
            self.routed = routed
            self.sharedUp = sharedUp
            self.sharedGate = sharedGate
            self.sharedDown = sharedDown
            self.sharedExpertGate = sharedExpertGate
        }
    }

    public let identity: String?
    public let family: MoEFamily?
    public let layers: [Layer]
    public let attention: Attention
    let embeddingTable: EmbeddingTable
    public let finalNorm: [Float]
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
    public let mappedEmbeddingBytes: Int
    public let metal: MetalExecutor
    private let vocabulary: Vocabulary?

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
        vocabulary: Vocabulary? = nil
    ) throws {
        guard let first = layers.first else { throw AdaptiveError("CompactMoEDecoder requires at least one layer") }
        self.identity = identity
        self.family = family
        self.layers = layers
        self.attention = attention
        self.embeddingTable = embeddingTable
        self.finalNorm = finalNorm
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
        self.metal = metal
        self.vocabulary = vocabulary

        var total = lmHead.bytesLength + lmHead.scalesLength
        for l in layers {
            for w in [l.qProj, l.kProj, l.vProj, l.oProj] {
                total += w.bytesLength + w.scalesLength
            }
            total += l.routed.expertCount * l.routed.bytesPerExpert
            for w in [l.sharedUp, l.sharedGate, l.sharedDown].compactMap({ $0 }) {
                total += w.bytesLength + w.scalesLength
            }
        }
        self.totalQ4WeightBytes = total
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

    func withStopTokens(_ stopTokens: Set<Int>) throws -> CompactMoEDecoder {
        try CompactMoEDecoder(
            layers: layers, attention: attention, embeddingTable: embeddingTable,
            finalNorm: finalNorm, lmHead: lmHead, context: context,
            ropeTheta: ropeTheta, rmsNormEps: rmsNormEps, stopTokens: stopTokens,
            metal: metal, identity: identity, family: family,
            normTopKProb: normTopKProb, vocabulary: vocabulary)
    }

    /// Streams a Hugging Face MoE Safetensors checkpoint (`qwen2_moe`, `qwen3_moe`,
    /// or `mixtral`; single-shard or `model.safetensors.index.json` multi-shard)
    /// into Q4 GPU-resident weights with zero-copy `mmap` token embeddings.
    public convenience init(
        at directory: URL,
        groupSize: Int = 64,
        metal: MetalExecutor? = nil,
        trustedDigest: String? = nil,
        budget: Int? = nil
    ) throws {
        try require(groupSize > 0, "groupSize must be positive")
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let config = try MoEConfiguration.read(AssetInventory.checkedURL(root, "config.json"))
        let executor = try metal ?? MetalExecutor()
        let resolvedBudget = budget ?? SiliconCapabilities.current(device: executor.device)
            .recommendedBudgets(availableBytes: Resources.current().available).stateBudgetBytes * 2
        let mode = CompactWeightMode.quantizedQ4(groupSize: groupSize)
        let parameters = try Parameters(
            at: root, budget: resolvedBudget, compactBytesPerElement: mode.budgetBytesPerElement)
        try require(trustedDigest == nil || trustedDigest == parameters.identity, "unexpected MoE model digest")
        let vocab = try Vocabulary(AssetInventory.checkedURL(root, "tokenizer.json"), prepareEncoding: true)

        let d = config.hiddenSize
        let g = config.attention
        let eCount = config.numExperts
        let eHidden = config.moeIntermediateSize
        var consumed = Set<String>()

        func readVector(_ name: String, _ expectedWidth: Int) throws -> [Float] {
            consumed.insert(name)
            return try parameters.read(name, [expectedWidth])
        }

        func packQ4(_ name: String, _ rows: Int, _ cols: Int) throws -> ResidentPackedWeights {
            consumed.insert(name)
            return try autoreleasepool {
                let mat = try parameters.matrix(name, rows, cols)
                let gs = min(max(1, groupSize), cols)
                return try PackedWeights(mat, bits: 4, groupSize: gs).prepareResident(on: executor)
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
        let lmHead = try packQ4(headName, config.vocabSize, d)
        let finalNorm = try readVector("model.norm.weight", d)

        let expertGS = min(max(1, groupSize), min(d, eHidden))
        var layers = [Layer]()
        layers.reserveCapacity(config.layers)
        for l in 0..<config.layers {
            try Task.checkCancellation()
            let layer = try autoreleasepool { () throws -> Layer in
                let p = "model.layers.\(l)."
                let inNorm = try readVector(p + "input_layernorm.weight", d)
                let postNorm = try readVector(p + "post_attention_layernorm.weight", d)
                let qProj = try packQ4(p + "self_attn.q_proj.weight", g.queryWidth, d)
                let kProj = try packQ4(p + "self_attn.k_proj.weight", g.kvWidth, d)
                let vProj = try packQ4(p + "self_attn.v_proj.weight", g.kvWidth, d)
                let oProj = try packQ4(p + "self_attn.o_proj.weight", d, g.queryWidth)

                let qBias = parameters.names.contains(p + "self_attn.q_proj.bias")
                    ? try readVector(p + "self_attn.q_proj.bias", g.queryWidth) : nil
                let kBias = parameters.names.contains(p + "self_attn.k_proj.bias")
                    ? try readVector(p + "self_attn.k_proj.bias", g.kvWidth) : nil
                let vBias = parameters.names.contains(p + "self_attn.v_proj.bias")
                    ? try readVector(p + "self_attn.v_proj.bias", g.kvWidth) : nil

                let qNorm = parameters.names.contains(p + "self_attn.q_norm.weight")
                    ? try readVector(p + "self_attn.q_norm.weight", g.width) : nil
                let kNorm = parameters.names.contains(p + "self_attn.k_norm.weight")
                    ? try readVector(p + "self_attn.k_norm.weight", g.width) : nil

                let routerName: String
                let expertPrefix: String
                let upSuffix: String, gateSuffix: String, downSuffix: String
                switch config.family {
                case .mixtral:
                    routerName = p + "block_sparse_moe.gate.weight"
                    expertPrefix = p + "block_sparse_moe.experts."
                    upSuffix = ".w3.weight"
                    gateSuffix = ".w1.weight"
                    downSuffix = ".w2.weight"
                case .qwen2Moe, .qwen3Moe:
                    routerName = p + "mlp.gate.weight"
                    expertPrefix = p + "mlp.experts."
                    upSuffix = ".up_proj.weight"
                    gateSuffix = ".gate_proj.weight"
                    downSuffix = ".down_proj.weight"
                }

                consumed.insert(routerName)
                let router = try parameters.matrix(routerName, eCount, d)

                var packedExperts = [(up: PackedWeights, gate: PackedWeights, down: PackedWeights)]()
                packedExperts.reserveCapacity(eCount)
                for e in 0..<eCount {
                    try Task.checkCancellation()
                    let packed = try autoreleasepool { () throws -> (up: PackedWeights, gate: PackedWeights, down: PackedWeights) in
                        let upName = expertPrefix + "\(e)" + upSuffix
                        let gateName = expertPrefix + "\(e)" + gateSuffix
                        let downName = expertPrefix + "\(e)" + downSuffix
                        consumed.insert(upName)
                        consumed.insert(gateName)
                        consumed.insert(downName)
                        let u = try PackedWeights(parameters.matrix(upName, eHidden, d), bits: 4, groupSize: expertGS)
                        let gt = try PackedWeights(parameters.matrix(gateName, eHidden, d), bits: 4, groupSize: expertGS)
                        let dn = try PackedWeights(parameters.matrix(downName, d, eHidden), bits: 4, groupSize: expertGS)
                        return (up: u, gate: gt, down: dn)
                    }
                    packedExperts.append(packed)
                }

                let routed = try QuantizedMetalExperts(
                    router: router, packedExperts: packedExperts,
                    topK: config.topK, normTopKProb: config.normTopKProb, metal: executor)

                var sUp: ResidentPackedWeights?, sGate: ResidentPackedWeights?, sDown: ResidentPackedWeights?
                var sExpertGate: [Float]?
                if let sh = config.sharedExpertIntermediateSize {
                    sUp = try packQ4(p + "mlp.shared_expert.up_proj.weight", sh, d)
                    sGate = try packQ4(p + "mlp.shared_expert.gate_proj.weight", sh, d)
                    sDown = try packQ4(p + "mlp.shared_expert.down_proj.weight", d, sh)
                    let segName = p + "mlp.shared_expert_gate.weight"
                    if parameters.names.contains(segName) {
                        consumed.insert(segName)
                        guard let loc = parameters.locations[segName],
                            loc.shape == [1, d] || loc.shape == [d]
                        else { throw AdaptiveError("invalid shared_expert_gate shape for \(segName)") }
                        sExpertGate = try parameters.read(segName, loc.shape)
                    }
                }

                return Layer(
                    inputNorm: inNorm, postNorm: postNorm,
                    qProj: qProj, kProj: kProj, vProj: vProj, oProj: oProj,
                    qBias: qBias, kBias: kBias, vBias: vBias,
                    qNorm: qNorm, kNorm: kNorm,
                    routed: routed,
                    sharedUp: sUp, sharedGate: sGate, sharedDown: sDown,
                    sharedExpertGate: sExpertGate)
            }
            layers.append(layer)
        }

        try require(consumed == parameters.names, "unexpected MoE parameters")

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
            let q = try packQ4(attention.queryWidth, modelWidth, scale: weightScale)
            let k = try packQ4(attention.kvWidth, modelWidth, scale: weightScale)
            let v = try packQ4(attention.kvWidth, modelWidth, scale: weightScale)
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

            var sUp: ResidentPackedWeights?, sGate: ResidentPackedWeights?, sDown: ResidentPackedWeights?
            if let sh = sharedHidden, sh > 0 {
                sUp = try packQ4(sh, modelWidth, scale: weightScale)
                sGate = try packQ4(sh, modelWidth, scale: weightScale)
                sDown = try packQ4(modelWidth, sh, scale: weightScale)
            }
            layers.append(Layer(
                inputNorm: ones, postNorm: ones, qProj: q, kProj: k, vProj: v, oProj: o,
                routed: routed, sharedUp: sUp, sharedGate: sGate, sharedDown: sDown))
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
            var qRaw = try layer.qProj.project(norm1)
            var kRaw = try layer.kProj.project(norm1)
            var v = try layer.vProj.project(norm1)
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
            if let sUp = layer.sharedUp, let sGate = layer.sharedGate, let sDown = layer.sharedDown {
                let u = try sUp.project(norm2)
                let g = try sGate.project(norm2).silu()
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

/// Stateful FP16 `PagedKV` speculative target verifier backed by Q4 `CompactMoEDecoder`.
public actor CompactMoESpeculativeTarget: SpeculativeTargetModel {
    public nonisolated let backend: Backend = .metal
    public nonisolated let stopTokens: Set<Int>
    public let model: CompactMoEDecoder

    private let budget: MemoryBudget
    private let caches: [PagedKV]
    private var cachedTokens = [Int]()

    public private(set) var totalTokensComputed = 0
    public private(set) var rollbackCount = 0
    public private(set) var totalUniqueExperts = 0
    public private(set) var totalSelections = 0
    public private(set) var totalLogicalRoutedWeightBytes = 0

    public init(
        model: CompactMoEDecoder,
        pageSize: Int = 16,
        budgetBytes: Int = 256 * 1024 * 1024
    ) throws {
        self.model = model
        self.stopTokens = model.stopTokens
        let localBudget = try MemoryBudget(bytes: budgetBytes)
        self.budget = localBudget
        self.caches = try (0..<model.layers.count).map { _ in
            try PagedKV(
                attention: model.attention, pageSize: pageSize,
                limit: model.context, budget: localBudget, precision: .float16)
        }
    }

    public func reset() {
        for kv in caches { kv.reset() }
        cachedTokens.removeAll()
    }

    public func resetCounters() {
        totalTokensComputed = 0
        rollbackCount = 0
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

        let res: (logits: Matrix, uniqueExperts: Int, selections: Int, logicalRoutedWeightBytes: Int)
        do {
            if keep > 0 && caches.allSatisfy({ $0.canRollback(to: keep) }) {
                if keep < cachedTokens.count { rollbackCount += 1 }
                for kv in caches { try kv.rollback(to: keep) }
                let suffix = Array(full[keep...])
                res = try model.forward(tokens: suffix, at: keep, kvCaches: caches)
                totalTokensComputed += suffix.count
            } else {
                for kv in caches { kv.reset() }
                res = try model.forward(tokens: full, at: 0, kvCaches: caches)
                totalTokensComputed += full.count
            }
            cachedTokens = full
        } catch {
            reset()
            throw error
        }

        totalUniqueExperts += res.uniqueExperts
        totalSelections += res.selections
        totalLogicalRoutedWeightBytes += res.logicalRoutedWeightBytes

        let vocab = model.vocabSize
        let startRow = res.logits.rows - neededCount
        var rows = [[Float]]()
        rows.reserveCapacity(neededCount)
        for r in startRow..<res.logits.rows {
            let base = r * vocab
            rows.append(Array(res.logits.elements[base..<(base + vocab)]))
        }
        let telemetry = SpeculativeVerificationTelemetry(
            uniqueExperts: res.uniqueExperts,
            selections: res.selections,
            logicalRoutedWeightBytes: res.logicalRoutedWeightBytes,
            expertLayers: model.layers.count,
            topK: model.topK,
            totalExperts: model.expertCount)
        return (rows, telemetry)
    }

    /// Reference single-token autoregressive greedy decode on the exact same
    /// Q4 `CompactMoEDecoder` + FP16 `PagedKV` (`γ = 0`).
    public func generateGreedyAR(
        prompt: [Int], maximumTokens: Int
    ) throws -> (tokens: [Int], elapsedMS: Double, uniqueExperts: Int, logicalBytes: Int, layerCalls: Int) {
        try require(
            !prompt.isEmpty && maximumTokens > 0 && prompt.count + maximumTokens <= model.context,
            "invalid CompactMoE AR prompt")
        let arBudget = try MemoryBudget(bytes: budget.limit)
        let arCaches = try (0..<model.layers.count).map { _ in
            try PagedKV(
                attention: model.attention, pageSize: 16,
                limit: model.context, budget: arBudget, precision: .float16)
        }
        let start = ContinuousClock.now
        var res = try model.forward(tokens: prompt, at: 0, kvCaches: arCaches)
        var pos = prompt.count
        var emitted = [Int]()
        emitted.reserveCapacity(maximumTokens)
        var dUnique = 0
        var dBytes = 0
        var dLayers = 0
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
        return (emitted, milliseconds(.now - start), dUnique, dBytes, dLayers)
    }
}
