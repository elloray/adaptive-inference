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
    public struct Layer: Sendable {
        let inputNorm: [Float]
        let postNorm: [Float]
        let qProj, kProj, vProj, oProj: ResidentPackedWeights
        let routed: QuantizedMetalExperts
        let sharedUp, sharedGate, sharedDown: ResidentPackedWeights?
    }

    public let layers: [Layer]
    public let attention: Attention
    public let embeddings: Matrix
    public let finalNorm: [Float]
    public let lmHead: ResidentPackedWeights
    public let vocabSize: Int
    public let modelWidth: Int
    public let expertCount: Int
    public let topK: Int
    public let context: Int
    public let ropeTheta: Float
    public let rmsNormEps: Float
    public let stopTokens: Set<Int>
    public let totalQ4WeightBytes: Int
    public let metal: MetalExecutor

    init(
        layers: [Layer],
        attention: Attention,
        embeddings: Matrix,
        finalNorm: [Float],
        lmHead: ResidentPackedWeights,
        context: Int,
        ropeTheta: Float,
        rmsNormEps: Float,
        stopTokens: Set<Int>,
        metal: MetalExecutor
    ) throws {
        guard let first = layers.first else { throw AdaptiveError("CompactMoEDecoder requires at least one layer") }
        self.layers = layers
        self.attention = attention
        self.embeddings = embeddings
        self.finalNorm = finalNorm
        self.lmHead = lmHead
        self.vocabSize = embeddings.rows
        self.modelWidth = embeddings.columns
        self.expertCount = first.routed.expertCount
        self.topK = first.routed.topK
        self.context = context
        self.ropeTheta = ropeTheta
        self.rmsNormEps = rmsNormEps
        self.stopTokens = stopTokens
        self.metal = metal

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
            layers: layers, attention: attention, embeddings: emb, finalNorm: ones,
            lmHead: lmHead, context: context, ropeTheta: 10_000, rmsNormEps: 1e-6,
            stopTokens: stopTokens, metal: metal)
    }

    private func embed(_ tokens: [Int]) throws -> Matrix {
        let d = modelWidth
        var out = [Float]()
        out.reserveCapacity(tokens.count * d)
        for tok in tokens {
            try require((0..<vocabSize).contains(tok), "token id out of range")
            let base = tok * d
            out.append(contentsOf: embeddings.elements[base..<(base + d)])
        }
        return try Matrix(rows: tokens.count, columns: d, out)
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
            let qRaw = try layer.qProj.project(norm1)
            let kRaw = try layer.kProj.project(norm1)
            let v = try layer.vProj.project(norm1)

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
                let sOut = try sDown.project(g.combine(u, *))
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
