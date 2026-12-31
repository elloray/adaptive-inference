import Foundation
import Testing
@testable import AdaptiveInference

private actor CompactScheduledDraft: SpeculativeDraftModel {
    nonisolated let backend: Backend = .accelerate
    private let oracle: [Int]
    private let promptLen: Int
    private let vocab: Int
    private let pattern: [Bool]

    init(oracle: [Int], promptLen: Int, vocab: Int, pattern: [Bool]) {
        self.oracle = oracle
        self.promptLen = promptLen
        self.vocab = vocab
        self.pattern = pattern
    }

    func propose(prefix: [Int], count: Int) async throws -> [Int] {
        let start = prefix.count - promptLen
        return (0..<count).map { step in
            let idx = start + step
            let truth = idx >= 0 && idx < oracle.count ? oracle[idx] : 0
            return pattern[step % pattern.count] ? truth : (truth + 1) % vocab
        }
    }
}

@Test func moeConfigurationParsesQwen2Qwen3MixtralAndRejectsInvalid() throws {
    let qwen2JSON = """
        {
          "model_type": "qwen2_moe",
          "hidden_act": "silu",
          "hidden_size": 2048,
          "num_hidden_layers": 24,
          "num_attention_heads": 16,
          "num_key_value_heads": 16,
          "vocab_size": 151936,
          "max_position_embeddings": 32768,
          "num_experts": 60,
          "num_experts_per_tok": 4,
          "moe_intermediate_size": 1408,
          "shared_expert_intermediate_size": 5632,
          "eos_token_id": [151645, 151643]
        }
        """
    let q2 = try MoEConfiguration.parse(Data(qwen2JSON.utf8))
    #expect(q2.family == .qwen2Moe && q2.numExperts == 60 && q2.topK == 4)
    #expect(q2.sharedExpertIntermediateSize == 5632 && q2.stopTokens == [151645, 151643])
    #expect(q2.attention.width == 128 && !q2.normTopKProb)

    let qwen3JSON = """
        {
          "model_type": "qwen3_moe",
          "hidden_act": "silu",
          "hidden_size": 2048,
          "num_hidden_layers": 48,
          "num_attention_heads": 32,
          "num_key_value_heads": 4,
          "vocab_size": 151936,
          "max_position_embeddings": 40960,
          "num_experts": 128,
          "num_experts_per_tok": 8,
          "moe_intermediate_size": 768,
          "eos_token_id": 151645
        }
        """
    let q3 = try MoEConfiguration.parse(Data(qwen3JSON.utf8))
    #expect(q3.family == .qwen3Moe && q3.attention.width == 128 && q3.attention.kvHeads == 4 && q3.normTopKProb)

    let mixtralJSON = """
        {
          "model_type": "mixtral",
          "hidden_act": "silu",
          "hidden_size": 4096,
          "num_hidden_layers": 32,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "vocab_size": 32000,
          "max_position_embeddings": 32768,
          "num_local_experts": 8,
          "num_experts_per_tok": 2,
          "intermediate_size": 14336
        }
        """
    let mx = try MoEConfiguration.parse(Data(mixtralJSON.utf8))
    #expect(mx.family == .mixtral && mx.numExperts == 8 && mx.topK == 2 && mx.moeIntermediateSize == 14336)

    let badTopK = mixtralJSON.replacingOccurrences(of: "\"num_experts_per_tok\": 2", with: "\"num_experts_per_tok\": 9")
    #expect(throws: AdaptiveError.self) { try MoEConfiguration.parse(Data(badTopK.utf8)) }
    let badAct = mixtralJSON.replacingOccurrences(of: "\"hidden_act\": \"silu\"", with: "\"hidden_act\": \"gelu\"")
    #expect(throws: AdaptiveError.self) { try MoEConfiguration.parse(Data(badAct.utf8)) }
    let badExperts = mixtralJSON.replacingOccurrences(of: "\"num_local_experts\": 8", with: "\"num_local_experts\": 1")
    #expect(throws: AdaptiveError.self) { try MoEConfiguration.parse(Data(badExperts.utf8)) }
}

@Test func compactMoEDecoderQ4SpeculativeBitExactWithAndWithoutSharedExpert() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let prompt = [4, 9, 2, 7, 4, 9, 2, 7]
    let maxGen = 20

    for sharedHidden in [nil as Int?, 64 as Int?] {
        let model = try CompactMoEDecoder.makeSynthetic(
            layers: 2, modelWidth: 64, expertHidden: 64, expertCount: 8, topK: 2,
            sharedHidden: sharedHidden, heads: 4, kvHeads: 2, vocabSize: 64, context: 64,
            groupSize: 64, seed: 707, metal: metal)
        #expect(model.totalQ4WeightBytes > 0)
        let target = try CompactMoESpeculativeTarget(model: model)
        let ar = try await target.generateGreedyAR(prompt: prompt, maximumTokens: maxGen)
        #expect(ar.tokens.count == maxGen)

        for (label, pattern, expectRollback) in [
            ("high", [true, true, true, true, false], true),
            ("low", [false], true),
        ] {
            await target.reset(); await target.resetCounters()
            let dec = try HeterogeneousSpeculativeDecoder(
                draft: CompactScheduledDraft(oracle: ar.tokens, promptLen: prompt.count, vocab: model.vocabSize, pattern: pattern),
                target: target, maxDraftTokens: 5, moePolicy: MoEHorizonPolicy())
            let gen = try await dec.generate(prompt: prompt, maximumTokens: maxGen)
            #expect(gen.tokens == ar.tokens, "Bit-exact mismatch on \(label), shared=\(String(describing: sharedHidden))")
            #expect(gen.totalUniqueExperts > 0 && gen.totalLogicalRoutedWeightBytes > 0)
            if expectRollback {
                #expect(await target.rollbackCount > 0)
            }
        }

        // Real zero-draft SuffixNGramDraft parity.
        await target.reset(); await target.resetCounters()
        let ngDec = try HeterogeneousSpeculativeDecoder(
            draft: SuffixNGramDraft(maxNGramOrder: 4), target: target,
            maxDraftTokens: 5, moePolicy: MoEHorizonPolicy())
        let ngGen = try await ngDec.generate(prompt: prompt, maximumTokens: maxGen)
        #expect(ngGen.tokens == ar.tokens)

        // Mid-window EOS truncation parity.
        let eosTok = ar.tokens[6]
        let eosModel = try model.withStopTokens([eosTok])
        let eosTarget = try CompactMoESpeculativeTarget(model: eosModel)
        let eosAR = try await eosTarget.generateGreedyAR(prompt: prompt, maximumTokens: maxGen)
        let expectedLen = (ar.tokens.firstIndex(of: eosTok) ?? 6) + 1
        #expect(eosAR.tokens.count == expectedLen && eosAR.tokens.last == eosTok)
        let eosDec = try HeterogeneousSpeculativeDecoder(
            draft: CompactScheduledDraft(oracle: ar.tokens, promptLen: prompt.count, vocab: model.vocabSize, pattern: [true]),
            target: eosTarget, maxDraftTokens: 5, moePolicy: MoEHorizonPolicy())
        let eosGen = try await eosDec.generate(prompt: prompt, maximumTokens: maxGen)
        #expect(eosGen.tokens == eosAR.tokens)
    }

    // Verify MoEHorizonPolicy shrinks draft tokens & Q4 MB/tok under low coactivation + low acceptance.
    let bigModel = try CompactMoEDecoder.makeSynthetic(
        layers: 2, modelWidth: 64, expertHidden: 64, expertCount: 16, topK: 2,
        sharedHidden: 64, heads: 4, kvHeads: 2, vocabSize: 64, context: 96,
        coactivationPool: nil, groupSize: 64, seed: 808, metal: metal)
    let refTarget = try CompactMoESpeculativeTarget(model: bigModel)
    let arRef = try await refTarget.generateGreedyAR(prompt: prompt, maximumTokens: 40)
    let denseT = try CompactMoESpeculativeTarget(model: bigModel)
    let moeT = try CompactMoESpeculativeTarget(model: bigModel)
    let pat = [true, false, false, false, false, false, false]
    let dGen = try await HeterogeneousSpeculativeDecoder(
        draft: CompactScheduledDraft(oracle: arRef.tokens, promptLen: prompt.count, vocab: bigModel.vocabSize, pattern: pat),
        target: denseT, maxDraftTokens: 7, moePolicy: nil).generate(prompt: prompt, maximumTokens: 40)
    let mGen = try await HeterogeneousSpeculativeDecoder(
        draft: CompactScheduledDraft(oracle: arRef.tokens, promptLen: prompt.count, vocab: bigModel.vocabSize, pattern: pat),
        target: moeT, maxDraftTokens: 7, moePolicy: MoEHorizonPolicy(ffnBandwidthFraction: 0.70)).generate(prompt: prompt, maximumTokens: 40)
    #expect(dGen.tokens == arRef.tokens && mGen.tokens == arRef.tokens)
    #expect(mGen.totalDraftTokens < dGen.totalDraftTokens)
    #expect(mGen.totalLogicalRoutedWeightBytes < dGen.totalLogicalRoutedWeightBytes)
}

// MARK: - Local Synthetic Safetensors Helpers (no downloads, strictly under /tmp)

private enum SyntheticDType: String {
    case f16 = "F16"
    case bf16 = "BF16"
    case f32 = "F32"
}

private struct SyntheticShardWriter {
    var table = [String: Any]()
    var payload = Data()
    var seed: UInt64

    init(seed: UInt64) { self.seed = seed }

    private mutating func nextVal(scale: Float) -> Float {
        seed = seed &* 6364136223846793005 &+ 1442695040888963407
        let u = Float(Int64(bitPattern: (seed >> 40)) - (1 << 23)) / Float(1 << 23)
        return u * scale
    }

    mutating func add(
        _ name: String,
        shape: [Int],
        dtype: SyntheticDType,
        fillOnes: Bool = false,
        scale: Float = 0.2
    ) {
        let start = payload.count
        let count = shape.reduce(1, *)
        for _ in 0..<count {
            let v: Float = fillOnes ? 1.0 : nextVal(scale: scale)
            switch dtype {
            case .f32:
                withUnsafeBytes(of: v.bitPattern.littleEndian) { payload.append(contentsOf: $0) }
            case .f16:
                withUnsafeBytes(of: Float16(v).bitPattern.littleEndian) { payload.append(contentsOf: $0) }
            case .bf16:
                let hi = UInt16(v.bitPattern >> 16)
                withUnsafeBytes(of: hi.littleEndian) { payload.append(contentsOf: $0) }
            }
        }
        table[name] = ["dtype": dtype.rawValue, "shape": shape, "data_offsets": [start, payload.count]]
    }

    func encode() throws -> Data {
        var header = try JSONSerialization.data(withJSONObject: table, options: [.sortedKeys])
        while !header.count.isMultiple(of: 8) { header.append(32) }
        let prefix = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
        return prefix + header + payload
    }
}

private func writeSyntheticTokenizer(to dir: URL, vocabSize: Int) throws {
    var vocab = [String: Int]()
    for i in 0..<vocabSize { vocab["t\(i)"] = i }
    let json: [String: Any] = [
        "model": ["type": "WordLevel", "vocab": vocab],
        "pre_tokenizer": ["type": "Whitespace"],
        "added_tokens": [],
    ]
    let data = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
    try data.write(to: dir.appending(path: "tokenizer.json"), options: .atomic)
}

private func makeTempMoEDir(_ label: String) throws -> URL {
    let url = URL(fileURLWithPath: "/tmp")
        .appending(path: "adaptive-moe-test-\(label)-\(UUID().uuidString)", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private func cpuMoEReference(
    x: Matrix,
    router: Matrix,
    experts: [(up: Matrix, gate: Matrix, down: Matrix)],
    topK: Int,
    normTopKProb: Bool
) -> [Float] {
    let rows = x.rows, d = x.columns, eCount = experts.count, h = experts[0].up.rows, outD = experts[0].down.rows
    func silu(_ v: Float) -> Float {
        let e = expf(-abs(v))
        return v >= 0 ? v / (1 + e) : v * e / (1 + e)
    }
    var out = [Float](repeating: 0, count: rows * outD)
    for r in 0..<rows {
        let xBase = r * d
        var scores = [Float](repeating: 0, count: eCount)
        for e in 0..<eCount {
            var s: Float = 0
            for c in 0..<d { s = s.addingProduct(x.elements[xBase + c], router.elements[e * d + c]) }
            scores[e] = s
        }
        var maxAll = -Float.infinity
        for v in scores { if v > maxAll { maxAll = v } }
        var sumAll: Float = 0
        for v in scores { sumAll += expf(v - maxAll) }

        var chosen = [(id: Int, score: Float)]()
        var work = scores
        for _ in 0..<topK {
            var bestI = 0, bestV = -Float.infinity
            for e in 0..<eCount where work[e] > bestV { bestV = work[e]; bestI = e }
            work[bestI] = -Float.infinity
            chosen.append((bestI, bestV))
        }
        let weights: [Float]
        if normTopKProb {
            let hi = chosen[0].score
            let exps = chosen.map { expf($0.score - hi) }
            let sum = exps.reduce(0, +)
            weights = exps.map { $0 / sum }
        } else {
            weights = chosen.map { expf($0.score - maxAll) / sumAll }
        }

        for (slotIdx, pick) in chosen.enumerated() {
            let w = weights[slotIdx]
            let exp = experts[pick.id]
            var act = [Float](repeating: 0, count: h)
            for j in 0..<h {
                var u: Float = 0, g: Float = 0
                for c in 0..<d {
                    let xv = x.elements[xBase + c]
                    u = u.addingProduct(xv, exp.up.elements[j * d + c])
                    g = g.addingProduct(xv, exp.gate.elements[j * d + c])
                }
                act[j] = silu(g) * u
            }
            for o in 0..<outD {
                var acc: Float = 0
                for j in 0..<h { acc = acc.addingProduct(act[j], exp.down.elements[o * h + j]) }
                out[r * outD + o] += w * acc
            }
        }
    }
    return out
}

@Test func q4MoEUnnormalizedTopKMatchesCPUReference() throws {
    guard let metal = try? MetalExecutor() else { return }
    let d = 64, h = 64, eCount = 8, topK = 2, rows = 6
    var state: UInt64 = 12345
    func randMat(_ r: Int, _ c: Int, _ scale: Float) throws -> Matrix {
        var vals = [Float](repeating: 0, count: r * c)
        for i in 0..<vals.count {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            vals[i] = (Float(Int64(bitPattern: (state >> 40)) - (1 << 23)) / Float(1 << 23)) * scale
        }
        return try Matrix(rows: r, columns: c, vals)
    }
    let x = try randMat(rows, d, 0.8)
    let router = try randMat(eCount, d, 0.6)
    let experts = try (0..<eCount).map { _ in
        (up: try randMat(h, d, 0.25), gate: try randMat(h, d, 0.25), down: try randMat(d, h, 0.25))
    }

    let qUnnorm = try QuantizedMetalExperts(
        router: router, experts: experts, topK: topK, groupSize: 64, normTopKProb: false, metal: metal)
    let qNorm = try QuantizedMetalExperts(
        router: router, experts: experts, topK: topK, groupSize: 64, normTopKProb: true, metal: metal)

    let unclustered = try qUnnorm.run(x, metal: metal, strategy: .unclustered)
    let clustered = try qUnnorm.run(x, metal: metal, strategy: .clustered)
    let normOut = try qNorm.run(x, metal: metal, strategy: .unclustered)
    let cpuRef = cpuMoEReference(x: x, router: router, experts: experts, topK: topK, normTopKProb: false)

    var maxClusterDiff: Float = 0
    var maxNormDiff: Float = 0
    var maxRefErr: Float = 0
    var maxRefMag: Float = 1e-6
    for i in 0..<cpuRef.count {
        maxClusterDiff = max(maxClusterDiff, abs(unclustered.output.elements[i] - clustered.output.elements[i]))
        maxNormDiff = max(maxNormDiff, abs(unclustered.output.elements[i] - normOut.output.elements[i]))
        maxRefErr = max(maxRefErr, abs(unclustered.output.elements[i] - cpuRef[i]))
        maxRefMag = max(maxRefMag, abs(cpuRef[i]))
    }
    #expect(maxClusterDiff < 1e-4)
    #expect(maxNormDiff > 1e-2)
    #expect(maxRefErr / maxRefMag < 0.25)
}

@Test func safetensorsQwen2MoESingleShardLoaderAndBitExactSDParity() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let dir = try makeTempMoEDir("qwen2moe")
    defer { try? FileManager.default.removeItem(at: dir) }

    let d = 32, eHidden = 32, sHidden = 16, vocab = 32, heads = 4, kvHeads = 4, headDim = 8
    let layers = 2, eCount = 4, topK = 2
    let config: [String: Any] = [
        "model_type": "qwen2_moe", "hidden_act": "silu",
        "hidden_size": d, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kvHeads,
        "vocab_size": vocab, "max_position_embeddings": 64,
        "num_experts": eCount, "num_experts_per_tok": topK,
        "moe_intermediate_size": eHidden,
        "shared_expert_intermediate_size": sHidden,
        "norm_topk_prob": false,
        "tie_word_embeddings": true,
        "eos_token_id": [31],
    ]
    try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
        .write(to: dir.appending(path: "config.json"), options: .atomic)
    try writeSyntheticTokenizer(to: dir, vocabSize: vocab)

    var writer = SyntheticShardWriter(seed: 101)
    writer.add("model.embed_tokens.weight", shape: [vocab, d], dtype: .f16, scale: 0.35)
    writer.add("model.norm.weight", shape: [d], dtype: .f16, fillOnes: true)
    for l in 0..<layers {
        let p = "model.layers.\(l)."
        writer.add(p + "input_layernorm.weight", shape: [d], dtype: .f16, fillOnes: true)
        writer.add(p + "post_attention_layernorm.weight", shape: [d], dtype: .f16, fillOnes: true)
        writer.add(p + "self_attn.q_proj.weight", shape: [heads * headDim, d], dtype: .f16)
        writer.add(p + "self_attn.k_proj.weight", shape: [kvHeads * headDim, d], dtype: .f16)
        writer.add(p + "self_attn.v_proj.weight", shape: [kvHeads * headDim, d], dtype: .f16)
        writer.add(p + "self_attn.o_proj.weight", shape: [d, heads * headDim], dtype: .f16)
        writer.add(p + "self_attn.q_proj.bias", shape: [heads * headDim], dtype: .f16, scale: 0.05)
        writer.add(p + "self_attn.k_proj.bias", shape: [kvHeads * headDim], dtype: .f16, scale: 0.05)
        writer.add(p + "self_attn.v_proj.bias", shape: [kvHeads * headDim], dtype: .f16, scale: 0.05)
        writer.add(p + "mlp.gate.weight", shape: [eCount, d], dtype: .f16, scale: 0.4)
        for e in 0..<eCount {
            writer.add(p + "mlp.experts.\(e).up_proj.weight", shape: [eHidden, d], dtype: .f16)
            writer.add(p + "mlp.experts.\(e).gate_proj.weight", shape: [eHidden, d], dtype: .f16)
            writer.add(p + "mlp.experts.\(e).down_proj.weight", shape: [d, eHidden], dtype: .f16)
        }
        writer.add(p + "mlp.shared_expert.up_proj.weight", shape: [sHidden, d], dtype: .f16)
        writer.add(p + "mlp.shared_expert.gate_proj.weight", shape: [sHidden, d], dtype: .f16)
        writer.add(p + "mlp.shared_expert.down_proj.weight", shape: [d, sHidden], dtype: .f16)
        writer.add(p + "mlp.shared_expert_gate.weight", shape: [1, d], dtype: .f16, scale: 0.2)
    }
    try writer.encode().write(to: dir.appending(path: "model.safetensors"), options: .atomic)

    let model = try CompactMoEDecoder(at: dir, groupSize: 64, metal: metal, weightCache: nil)
    #expect(model.family == .qwen2Moe && !model.normTopKProb && !model.loadedFromWeightCache)
    #expect(model.identity != nil && model.mappedEmbeddingBytes == vocab * d * 2)
    let _ = try CompactMoEDecoder(at: dir, groupSize: 64, metal: metal, trustedDigest: model.identity, weightCache: nil)
    #expect(throws: AdaptiveError.self) {
        _ = try CompactMoEDecoder(at: dir, groupSize: 64, metal: metal, trustedDigest: "0000-wrong-digest", weightCache: nil)
    }

    let encoded = try model.encode("t1 t2 t3 t4 t1 t2")
    #expect(encoded == [1, 2, 3, 4, 1, 2])
    let decoded = try model.decode([1, 2, 3])
    #expect(decoded == "t1 t2 t3")

    let target = try CompactMoESpeculativeTarget(model: model)
    let ar = try await target.generateGreedyAR(prompt: encoded, maximumTokens: 16)
    let dec = try HeterogeneousSpeculativeDecoder(
        draft: SuffixNGramDraft(maxNGramOrder: 4), target: target,
        maxDraftTokens: 4, moePolicy: MoEHorizonPolicy())
    let gen = try await dec.generate(prompt: encoded, maximumTokens: 16)
    #expect(gen.tokens == ar.tokens)
    if model.supportsGPUResidentPipeline {
        #expect(await target.gpuCommandBuffersSubmitted == gen.totalTargetCalls)
    }

    // One-line text generation API parity across FP16 & INT8 GPU KV.
    for kvPrec in [KVStoragePrecision.float16, KVStoragePrecision.int8] {
        let gAR = try await model.generate("t1 t2 t3 t4 t1 t2", maxTokens: 16, speculative: false, kvPrecision: kvPrec)
        let gSD = try await model.generate("t1 t2 t3 t4 t1 t2", maxTokens: 16, speculative: true, maxDraftTokens: 4, kvPrecision: kvPrec)
        #expect(gSD.tokens == gAR.tokens)
        #expect(gSD.text == gAR.text)
    }
}

@Test func safetensorsMixtralMultiShardLoaderAndBitExactSDParity() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let dir = try makeTempMoEDir("mixtral")
    defer { try? FileManager.default.removeItem(at: dir) }

    let d = 32, eHidden = 32, vocab = 32, heads = 4, kvHeads = 2, headDim = 8
    let layers = 2, eCount = 4, topK = 2
    let config: [String: Any] = [
        "model_type": "mixtral", "hidden_act": "silu",
        "hidden_size": d, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kvHeads,
        "head_dim": headDim, "vocab_size": vocab, "max_position_embeddings": 64,
        "num_local_experts": eCount, "num_experts_per_tok": topK,
        "intermediate_size": eHidden,
        "norm_topk_prob": true,
        "tie_word_embeddings": false,
    ]
    try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
        .write(to: dir.appending(path: "config.json"), options: .atomic)
    try writeSyntheticTokenizer(to: dir, vocabSize: vocab)

    let shard1Name = "model-00001-of-00002.safetensors"
    let shard2Name = "model-00002-of-00002.safetensors"
    var s1 = SyntheticShardWriter(seed: 202)
    var s2 = SyntheticShardWriter(seed: 303)
    var weightMap = [String: String]()

    func addTo(_ name: String, shape: [Int], shard: Int, dtype: SyntheticDType, fillOnes: Bool = false, scale: Float = 0.2) {
        if shard == 1 {
            s1.add(name, shape: shape, dtype: dtype, fillOnes: fillOnes, scale: scale)
            weightMap[name] = shard1Name
        } else {
            s2.add(name, shape: shape, dtype: dtype, fillOnes: fillOnes, scale: scale)
            weightMap[name] = shard2Name
        }
    }

    addTo("model.embed_tokens.weight", shape: [vocab, d], shard: 1, dtype: .bf16, scale: 0.35)
    addTo("lm_head.weight", shape: [vocab, d], shard: 2, dtype: .f16, scale: 0.25)
    addTo("model.norm.weight", shape: [d], shard: 2, dtype: .f16, fillOnes: true)
    for l in 0..<layers {
        let p = "model.layers.\(l)."
        let shard = l == 0 ? 1 : 2
        let dt: SyntheticDType = l == 0 ? .bf16 : .f16
        addTo(p + "input_layernorm.weight", shape: [d], shard: shard, dtype: dt, fillOnes: true)
        addTo(p + "post_attention_layernorm.weight", shape: [d], shard: shard, dtype: dt, fillOnes: true)
        addTo(p + "self_attn.q_proj.weight", shape: [heads * headDim, d], shard: shard, dtype: dt)
        addTo(p + "self_attn.k_proj.weight", shape: [kvHeads * headDim, d], shard: shard, dtype: dt)
        addTo(p + "self_attn.v_proj.weight", shape: [kvHeads * headDim, d], shard: shard, dtype: dt)
        addTo(p + "self_attn.o_proj.weight", shape: [d, heads * headDim], shard: shard, dtype: dt)
        addTo(p + "block_sparse_moe.gate.weight", shape: [eCount, d], shard: shard, dtype: dt, scale: 0.4)
        for e in 0..<eCount {
            addTo(p + "block_sparse_moe.experts.\(e).w1.weight", shape: [eHidden, d], shard: shard, dtype: dt)
            addTo(p + "block_sparse_moe.experts.\(e).w2.weight", shape: [d, eHidden], shard: shard, dtype: dt)
            addTo(p + "block_sparse_moe.experts.\(e).w3.weight", shape: [eHidden, d], shard: shard, dtype: dt)
        }
    }
    try s1.encode().write(to: dir.appending(path: shard1Name), options: .atomic)
    try s2.encode().write(to: dir.appending(path: shard2Name), options: .atomic)
    let indexData = try JSONSerialization.data(withJSONObject: ["weight_map": weightMap], options: [.sortedKeys])
    try indexData.write(to: dir.appending(path: "model.safetensors.index.json"), options: .atomic)

    let model = try CompactMoEDecoder(at: dir, groupSize: 64, metal: metal, weightCache: nil)
    #expect(model.family == .mixtral && model.normTopKProb && model.mappedEmbeddingBytes == vocab * d * 2)
    let target = try CompactMoESpeculativeTarget(model: model)
    let prompt = [0, 3, 5, 7, 0, 3]
    let ar = try await target.generateGreedyAR(prompt: prompt, maximumTokens: 16)
    let dec = try HeterogeneousSpeculativeDecoder(
        draft: SuffixNGramDraft(maxNGramOrder: 4), target: target,
        maxDraftTokens: 4, moePolicy: MoEHorizonPolicy())
    let gen = try await dec.generate(prompt: prompt, maximumTokens: 16)
    #expect(gen.tokens == ar.tokens)
    if model.supportsGPUResidentPipeline {
        #expect(await target.gpuCommandBuffersSubmitted == gen.totalTargetCalls)
    }

    // Extra unexpected tensor must be rejected.
    s2.add("model.unexpected_extra.weight", shape: [4], dtype: .f16)
    weightMap["model.unexpected_extra.weight"] = shard2Name
    try s2.encode().write(to: dir.appending(path: shard2Name), options: .atomic)
    let badIndex = try JSONSerialization.data(withJSONObject: ["weight_map": weightMap], options: [.sortedKeys])
    try badIndex.write(to: dir.appending(path: "model.safetensors.index.json"), options: .atomic)
    #expect(throws: AdaptiveError.self) {
        _ = try CompactMoEDecoder(at: dir, groupSize: 64, metal: metal, weightCache: nil)
    }
}

@Test func safetensorsQwen3MoEWithQKNormLoaderAndBitExactSDParity() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let dir = try makeTempMoEDir("qwen3moe")
    defer { try? FileManager.default.removeItem(at: dir) }

    let d = 32, eHidden = 32, vocab = 32, heads = 4, kvHeads = 2, headDim = 8
    let layers = 2, eCount = 4, topK = 2
    let config: [String: Any] = [
        "model_type": "qwen3_moe", "hidden_act": "silu",
        "hidden_size": d, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kvHeads,
        "head_dim": headDim, "vocab_size": vocab, "max_position_embeddings": 64,
        "num_experts": eCount, "num_experts_per_tok": topK,
        "moe_intermediate_size": eHidden,
        "norm_topk_prob": true,
        "tie_word_embeddings": true,
    ]
    try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
        .write(to: dir.appending(path: "config.json"), options: .atomic)
    try writeSyntheticTokenizer(to: dir, vocabSize: vocab)

    var writer = SyntheticShardWriter(seed: 404)
    writer.add("model.embed_tokens.weight", shape: [vocab, d], dtype: .f32, scale: 0.35)
    writer.add("model.norm.weight", shape: [d], dtype: .f32, fillOnes: true)
    for l in 0..<layers {
        let p = "model.layers.\(l)."
        writer.add(p + "input_layernorm.weight", shape: [d], dtype: .f32, fillOnes: true)
        writer.add(p + "post_attention_layernorm.weight", shape: [d], dtype: .f32, fillOnes: true)
        writer.add(p + "self_attn.q_proj.weight", shape: [heads * headDim, d], dtype: .f32)
        writer.add(p + "self_attn.k_proj.weight", shape: [kvHeads * headDim, d], dtype: .f32)
        writer.add(p + "self_attn.v_proj.weight", shape: [kvHeads * headDim, d], dtype: .f32)
        writer.add(p + "self_attn.o_proj.weight", shape: [d, heads * headDim], dtype: .f32)
        writer.add(p + "self_attn.q_norm.weight", shape: [headDim], dtype: .f32, fillOnes: true)
        writer.add(p + "self_attn.k_norm.weight", shape: [headDim], dtype: .f32, fillOnes: true)
        writer.add(p + "mlp.gate.weight", shape: [eCount, d], dtype: .f32, scale: 0.4)
        for e in 0..<eCount {
            writer.add(p + "mlp.experts.\(e).up_proj.weight", shape: [eHidden, d], dtype: .f32)
            writer.add(p + "mlp.experts.\(e).gate_proj.weight", shape: [eHidden, d], dtype: .f32)
            writer.add(p + "mlp.experts.\(e).down_proj.weight", shape: [d, eHidden], dtype: .f32)
        }
    }
    try writer.encode().write(to: dir.appending(path: "model.safetensors"), options: .atomic)

    let model = try CompactMoEDecoder(at: dir, groupSize: 64, metal: metal, weightCache: nil)
    #expect(model.family == .qwen3Moe && model.normTopKProb && model.mappedEmbeddingBytes == vocab * d * 4)
    let target = try CompactMoESpeculativeTarget(model: model)
    let prompt = [2, 5, 8, 11, 2, 5]
    let ar = try await target.generateGreedyAR(prompt: prompt, maximumTokens: 16)
    let dec = try HeterogeneousSpeculativeDecoder(
        draft: SuffixNGramDraft(maxNGramOrder: 4), target: target,
        maxDraftTokens: 4, moePolicy: MoEHorizonPolicy())
    let gen = try await dec.generate(prompt: prompt, maximumTokens: 16)
    #expect(gen.tokens == ar.tokens)
    if model.supportsGPUResidentPipeline {
        #expect(await target.gpuCommandBuffersSubmitted == gen.totalTargetCalls)
    }

    // One-line text generation API parity across FP16 & INT8 GPU KV.
    for kvPrec in [KVStoragePrecision.float16, KVStoragePrecision.int8] {
        let gAR = try await model.generate("t1 t2 t3 t4 t1 t2", maxTokens: 16, speculative: false, kvPrecision: kvPrec)
        let gSD = try await model.generate("t1 t2 t3 t4 t1 t2", maxTokens: 16, speculative: true, maxDraftTokens: 4, kvPrecision: kvPrec)
        #expect(gSD.tokens == gAR.tokens)
        #expect(gSD.text == gAR.text)
    }
}

@Test func safetensorsAqpackCacheColdWarmZeroCopyAndParity() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let dir = try makeTempMoEDir("aqpack-model")
    let cacheDir = try makeTempMoEDir("aqpack-cache")
    defer {
        try? FileManager.default.removeItem(at: dir)
        try? FileManager.default.removeItem(at: cacheDir)
    }

    let d = 32, eHidden = 32, sHidden = 16, vocab = 32, heads = 4, kvHeads = 4, headDim = 8
    let layers = 2, eCount = 4, topK = 2
    let config: [String: Any] = [
        "model_type": "qwen2_moe", "hidden_act": "silu",
        "hidden_size": d, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kvHeads,
        "vocab_size": vocab, "max_position_embeddings": 64,
        "num_experts": eCount, "num_experts_per_tok": topK,
        "moe_intermediate_size": eHidden,
        "shared_expert_intermediate_size": sHidden,
        "norm_topk_prob": false,
        "tie_word_embeddings": true,
    ]
    try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
        .write(to: dir.appending(path: "config.json"), options: .atomic)
    try writeSyntheticTokenizer(to: dir, vocabSize: vocab)

    var writer = SyntheticShardWriter(seed: 505)
    writer.add("model.embed_tokens.weight", shape: [vocab, d], dtype: .f16, scale: 0.35)
    writer.add("model.norm.weight", shape: [d], dtype: .f16, fillOnes: true)
    for l in 0..<layers {
        let p = "model.layers.\(l)."
        writer.add(p + "input_layernorm.weight", shape: [d], dtype: .f16, fillOnes: true)
        writer.add(p + "post_attention_layernorm.weight", shape: [d], dtype: .f16, fillOnes: true)
        writer.add(p + "self_attn.q_proj.weight", shape: [heads * headDim, d], dtype: .f16)
        writer.add(p + "self_attn.k_proj.weight", shape: [kvHeads * headDim, d], dtype: .f16)
        writer.add(p + "self_attn.v_proj.weight", shape: [kvHeads * headDim, d], dtype: .f16)
        writer.add(p + "self_attn.o_proj.weight", shape: [d, heads * headDim], dtype: .f16)
        writer.add(p + "self_attn.q_proj.bias", shape: [heads * headDim], dtype: .f16, scale: 0.05)
        writer.add(p + "self_attn.k_proj.bias", shape: [kvHeads * headDim], dtype: .f16, scale: 0.05)
        writer.add(p + "self_attn.v_proj.bias", shape: [kvHeads * headDim], dtype: .f16, scale: 0.05)
        writer.add(p + "mlp.gate.weight", shape: [eCount, d], dtype: .f16, scale: 0.4)
        for e in 0..<eCount {
            writer.add(p + "mlp.experts.\(e).up_proj.weight", shape: [eHidden, d], dtype: .f16)
            writer.add(p + "mlp.experts.\(e).gate_proj.weight", shape: [eHidden, d], dtype: .f16)
            writer.add(p + "mlp.experts.\(e).down_proj.weight", shape: [d, eHidden], dtype: .f16)
        }
        writer.add(p + "mlp.shared_expert.up_proj.weight", shape: [sHidden, d], dtype: .f16)
        writer.add(p + "mlp.shared_expert.gate_proj.weight", shape: [sHidden, d], dtype: .f16)
        writer.add(p + "mlp.shared_expert.down_proj.weight", shape: [d, sHidden], dtype: .f16)
        writer.add(p + "mlp.shared_expert_gate.weight", shape: [1, d], dtype: .f16, scale: 0.2)
    }
    try writer.encode().write(to: dir.appending(path: "model.safetensors"), options: .atomic)

    let cache = CompactWeightCache(directory: cacheDir)
    let uncached = try CompactMoEDecoder(at: dir, groupSize: 64, metal: metal, weightCache: nil)
    #expect(!uncached.loadedFromWeightCache && uncached.residentWeightBytes == uncached.totalQ4WeightBytes)

    let coldCached = try CompactMoEDecoder(at: dir, groupSize: 64, metal: metal, weightCache: cache)
    #expect(coldCached.loadedFromWeightCache && coldCached.residentWeightBytes == 0)
    #expect(coldCached.mappedWeightBytes == coldCached.totalQ4WeightBytes + coldCached.mappedEmbeddingBytes)

    let cacheFiles = try FileManager.default.contentsOfDirectory(atPath: cacheDir.path)
        .filter { $0.hasSuffix(".aqpack") }
    #expect(cacheFiles.count == 1)

    let warmCached = try CompactMoEDecoder(at: dir, groupSize: 64, metal: metal, weightCache: cache)
    #expect(warmCached.loadedFromWeightCache && warmCached.residentWeightBytes == 0)
    #expect(warmCached.totalQ4WeightBytes == uncached.totalQ4WeightBytes)

    let prompt = [1, 2, 3, 4, 1, 2]
    let tUncached = try CompactMoESpeculativeTarget(model: uncached)
    let tWarm = try CompactMoESpeculativeTarget(model: warmCached)
    let arUncached = try await tUncached.generateGreedyAR(prompt: prompt, maximumTokens: 16)
    let arWarm = try await tWarm.generateGreedyAR(prompt: prompt, maximumTokens: 16)
    #expect(arWarm.tokens == arUncached.tokens)

    let dec = try HeterogeneousSpeculativeDecoder(
        draft: SuffixNGramDraft(maxNGramOrder: 4), target: tWarm,
        maxDraftTokens: 4, moePolicy: MoEHorizonPolicy())
    let gen = try await dec.generate(prompt: prompt, maximumTokens: 16)
    #expect(gen.tokens == arWarm.tokens)
    if warmCached.supportsGPUResidentPipeline {
        #expect(await tWarm.gpuCommandBuffersSubmitted == gen.totalTargetCalls)
    }

    // Verify exact logit parity between uncached and zero-copy `.aqpack` cached model.
    if uncached.supportsGPUResidentPipeline {
        let budget = try MemoryBudget(bytes: 64 * 1024 * 1024)
        let kvA = try (0..<uncached.layers.count).map { _ in
            try CompactGPUKVLayer(attention: uncached.attention, limit: uncached.context, window: nil, precision: .float16, metal: metal, budget: budget)
        }
        let kvB = try (0..<warmCached.layers.count).map { _ in
            try CompactGPUKVLayer(attention: warmCached.attention, limit: warmCached.context, window: nil, precision: .float16, metal: metal, budget: budget)
        }
        let scA = try CompactMoEDecoder.GPUScratch(model: uncached, initialRows: 8)
        let scB = try CompactMoEDecoder.GPUScratch(model: warmCached, initialRows: 8)
        let rA = try uncached.forwardGPU(tokens: prompt, at: 0, kvCaches: kvA, scratch: scA, neededLogitRows: 1, preferExactRowParity: true)
        let rB = try warmCached.forwardGPU(tokens: prompt, at: 0, kvCaches: kvB, scratch: scB, neededLogitRows: 1, preferExactRowParity: true)
        #expect(rA.logits == rB.logits)
    }
}

@Test func compactMoEGPUArgmaxMatchesFullLogitsAndInt8KVParity() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let model = try CompactMoEDecoder.makeSynthetic(
        layers: 2, modelWidth: 64, expertHidden: 64, expertCount: 8, topK: 2,
        sharedHidden: 64, heads: 4, kvHeads: 2, vocabSize: 4096, context: 64,
        groupSize: 64, seed: 999, metal: metal)
    guard model.supportsGPUResidentPipeline else { return }

    let prefix = [3, 17, 42, 100, 3, 17]
    let fullTarget = try CompactMoESpeculativeTarget(model: model, kvPrecision: .float16)
    let greedyTarget = try CompactMoESpeculativeTarget(model: model, kvPrecision: .float16)

    for w in [1, 5, 8] {
        await fullTarget.reset()
        await greedyTarget.reset()
        let draft = (0..<(w - 1)).map { ($0 * 13 + 7) % model.vocabSize }
        let (rows, _) = try await fullTarget.verifyBatchDetailed(prefix: prefix, draftTokens: draft)
        let (gpuIds, _) = try await greedyTarget.verifyBatchGreedyDetailed(prefix: prefix, draftTokens: draft)
        let cpuIds = rows.map { row in
            var bestI = 0
            var bestV = -Float.infinity
            for i in row.indices where row[i] > bestV { bestV = row[i]; bestI = i }
            return bestI
        }
        #expect(gpuIds == cpuIds, "GPU zero-readback argmax diverged at W=\(w)")
    }

    // INT8 GPU KV: 100% bit-exact AR == SD parity with rollbacks & SuffixNGramDraft.
    let i8Target = try CompactMoESpeculativeTarget(model: model, kvPrecision: .int8)
    let arI8 = try await i8Target.generateGreedyAR(prompt: prefix, maximumTokens: 20)
    #expect(arI8.tokens.count == 20)

    await i8Target.reset(); await i8Target.resetCounters()
    let schedDec = try HeterogeneousSpeculativeDecoder(
        draft: CompactScheduledDraft(oracle: arI8.tokens, promptLen: prefix.count, vocab: model.vocabSize, pattern: [true, true, false]),
        target: i8Target, maxDraftTokens: 5, moePolicy: MoEHorizonPolicy())
    let schedGen = try await schedDec.generate(prompt: prefix, maximumTokens: 20)
    #expect(schedGen.tokens == arI8.tokens)
    #expect(await i8Target.rollbackCount > 0)
    #expect(await i8Target.gpuCommandBuffersSubmitted == schedGen.totalTargetCalls)

    await i8Target.reset(); await i8Target.resetCounters()
    let ngDec = try HeterogeneousSpeculativeDecoder(
        draft: SuffixNGramDraft(maxNGramOrder: 4), target: i8Target,
        maxDraftTokens: 5, moePolicy: MoEHorizonPolicy())
    let ngGen = try await ngDec.generate(prompt: prefix, maximumTokens: 20)
    #expect(ngGen.tokens == arI8.tokens)
    #expect(await i8Target.gpuCommandBuffersSubmitted == ngGen.totalTargetCalls)
}
