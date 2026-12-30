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
        let eosModel = try CompactMoEDecoder(
            layers: model.layers, attention: model.attention, embeddings: model.embeddings,
            finalNorm: model.finalNorm, lmHead: model.lmHead, context: model.context,
            ropeTheta: model.ropeTheta, rmsNormEps: model.rmsNormEps, stopTokens: [eosTok], metal: metal)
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
