import Foundation
import Testing
@testable import AdaptiveInference

/// Deterministic synthetic draft actor matching the true greedy sequence with
/// a controllable match schedule (for exact acceptance-rate / rollback testing).
private actor ScheduledDraft: SpeculativeDraftModel {
    nonisolated let backend: Backend = .accelerate
    private let oracle: [Int]
    private let promptLength: Int
    private let vocabSize: Int
    private let acceptEvery: Int   // accepts `acceptEvery` tokens then forces a mismatch
    private let mismatchAt: Int    // when > 0, mismatch on step `pos % period == mismatchAt`
    private let period: Int

    init(oracle: [Int], promptLength: Int, vocabSize: Int, acceptCount: Int, period: Int) {
        self.oracle = oracle
        self.promptLength = promptLength
        self.vocabSize = vocabSize
        self.acceptEvery = acceptCount
        self.mismatchAt = acceptCount
        self.period = max(1, period)
    }

    func propose(prefix: [Int], count: Int) async throws -> [Int] {
        var out = [Int]()
        out.reserveCapacity(count)
        let startIdx = prefix.count - promptLength
        for step in 0..<count {
            let idx = startIdx + step
            let truth = idx >= 0 && idx < oracle.count ? oracle[idx] : 0
            let shouldMismatch = (step % period) >= acceptEvery
            if shouldMismatch {
                out.append((truth + 1) % vocabSize)
            } else {
                out.append(truth)
            }
        }
        return out
    }
}

/// Deterministic draft with an explicit accept-fraction pattern per proposal index.
private actor FixedRateDraft: SpeculativeDraftModel {
    nonisolated let backend: Backend = .accelerate
    private let oracle: [Int]
    private let promptLength: Int
    private let vocabSize: Int
    private let matchPattern: [Bool]

    init(oracle: [Int], promptLength: Int, vocabSize: Int, matchPattern: [Bool]) {
        self.oracle = oracle
        self.promptLength = promptLength
        self.vocabSize = vocabSize
        self.matchPattern = matchPattern
    }

    func propose(prefix: [Int], count: Int) async throws -> [Int] {
        let startIdx = prefix.count - promptLength
        return (0..<count).map { step in
            let idx = startIdx + step
            let truth = idx >= 0 && idx < oracle.count ? oracle[idx] : 0
            let match = matchPattern[step % matchPattern.count]
            return match ? truth : (truth + 1) % vocabSize
        }
    }
}

@Test func streamStateMultiRowBatchAndRollbackMatchesAR() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let model = try CausalMoELanguageModel.makeSynthetic(
        layers: 2, modelWidth: 16, expertHidden: 20, expertCount: 8, topK: 2,
        heads: 2, kvHeads: 1, vocabSize: 32, context: 32, seed: 77)
    let compiler = try StreamCompiler(
        program: model.program, schema: model.schema, maxRows: model.context,
        budget: try MemoryBudget(bytes: 64 * 1024 * 1024), metal: metal, allowANE: false,
        chunkLimit: model.context)

    let tokens = [1, 5, 3, 9, 12, 4, 7, 2, 15]
    let fullEmb = try model.embed(tokens)

    for route in ["host", "sequence/moe/resident-metal"] {
        // Reference single-row AR
        let refKey = RequestClass(StreamCompiler.phase, shape: [4, 16], expectedSteps: 5)
        let refBind = try await compiler.bind(refKey, route: route, capacity: 16, resources: .current(), interface: .closed)
        var refState = try refBind.makeState()
        let _ = try await refState.append(fullEmb.taking(0..<4))
        var arRows = [Float]()
        for pos in 4..<tokens.count {
            let y = try await refState.append(fullEmb.taking(pos..<(pos + 1)))
            arRows.append(contentsOf: y.elements)
        }
        let arSuffix = try Matrix(rows: tokens.count - 4, columns: 16, arRows)

        // Multi-row batch -> rollback -> new batch
        let sdKey = RequestClass(StreamCompiler.phase, shape: [4, 16], expectedSteps: 12)
        let sdBind = try await compiler.bind(sdKey, route: route, capacity: 16, resources: .current(), interface: .closed)
        var sdState = try sdBind.makeState()
        let _ = try await sdState.append(fullEmb.taking(0..<4))
        // Write decoy batch [4, 10, 11, 12, 13] then roll back to 6!
        let decoy = try model.embed([12, 4, 20, 21, 22])
        let _ = try await sdState.appendBatch(decoy)
        #expect(sdState.position == 9)
        #expect(sdState.canRollback(to: 6))
        try sdState.rollback(to: 6)
        #expect(sdState.position == 6)

        let tail = try await sdState.appendBatch(fullEmb.taking(6..<9))
        #expect(sdState.position == 9)
        let expectedTail = try arSuffix.taking(2..<5)
        #expect(try tail.worstRowError(to: expectedTail) < 1e-5)
    }
}

@Test func moeSpeculativeDecodingBitExactAcrossAcceptanceAndRollback() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let model = try CausalMoELanguageModel.makeSynthetic(
        layers: 2, modelWidth: 16, expertHidden: 24, expertCount: 8, topK: 2,
        heads: 2, kvHeads: 1, vocabSize: 32, context: 64, seed: 101)
    let prompt = [2, 7, 11, 4, 19, 8]
    let maxGen = 20

    let target = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")
    let ar = try await target.generateGreedyAR(prompt: prompt, maximumTokens: maxGen)
    #expect(ar.tokens.count == maxGen)

    let cases: [(name: String, acceptCount: Int, period: Int, expectRollback: Bool)] = [
        ("perfect", 8, 8, false),
        ("high", 4, 5, true),
        ("medium", 2, 4, true),
        ("low_always_mismatch", 0, 1, true),
    ]

    for c in cases {
        await target.reset()
        await target.resetCounters()
        let draft = ScheduledDraft(
            oracle: ar.tokens, promptLength: prompt.count, vocabSize: model.vocabSize,
            acceptCount: c.acceptCount, period: c.period)
        let decoder = try HeterogeneousSpeculativeDecoder(
            draft: draft, target: target, maxDraftTokens: 5, moePolicy: MoEHorizonPolicy())
        let gen = try await decoder.generate(prompt: prompt, maximumTokens: maxGen)
        #expect(gen.tokens == ar.tokens, "Bit-exact mismatch on case \(c.name)")
        #expect(gen.totalUniqueExperts > 0)
        #expect(gen.totalLogicalRoutedWeightBytes > 0)
        #expect(gen.expertLayerCalls == gen.totalTargetCalls * model.layers)
        if c.expectRollback {
            #expect(await target.rollbackCount > 0, "Expected rollback on case \(c.name)")
        }
    }

    // Explicit EOS stop token truncation mid-window.
    let eosToken = ar.tokens[7]
    let eosModel = try CausalMoELanguageModel(
        program: model.program, embeddings: model.embeddings, lmHead: model.lmHead,
        layers: model.layers, expertCount: model.expertCount, topK: model.topK,
        context: model.context, stopTokens: [eosToken])
    let eosTarget = try StatefulMoETarget(model: eosModel, metal: metal, route: "sequence/moe/resident-metal")
    let eosAR = try await eosTarget.generateGreedyAR(prompt: prompt, maximumTokens: maxGen)
    #expect(eosAR.tokens.count == 8 && eosAR.tokens.last == eosToken)
    let eosDraft = ScheduledDraft(
        oracle: ar.tokens, promptLength: prompt.count, vocabSize: eosModel.vocabSize, acceptCount: 8, period: 8)
    let eosDecoder = try HeterogeneousSpeculativeDecoder(
        draft: eosDraft, target: eosTarget, maxDraftTokens: 6, moePolicy: MoEHorizonPolicy())
    let eosGen = try await eosDecoder.generate(prompt: prompt, maximumTokens: maxGen)
    #expect(eosGen.tokens == eosAR.tokens)
}

@Test func moeAwareHorizonShrinksWindowOnLowCoactivationWorkload() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let model = try CausalMoELanguageModel.makeSynthetic(
        layers: 2, modelWidth: 32, expertHidden: 32, expertCount: 16, topK: 2,
        heads: 4, kvHeads: 2, vocabSize: 64, context: 96, coactivationPool: nil, seed: 202)
    let prompt = [3, 14, 15, 9, 26, 5, 35, 8]
    let maxGen = 48

    let refTarget = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")
    let ar = try await refTarget.generateGreedyAR(prompt: prompt, maximumTokens: maxGen)

    // Draft gets only ~1 token right before mismatching -> large windows waste unique experts!
    let denseDraft = FixedRateDraft(
        oracle: ar.tokens, promptLength: prompt.count, vocabSize: model.vocabSize,
        matchPattern: [true, false, false, false, false, false, false])
    let moeDraft = FixedRateDraft(
        oracle: ar.tokens, promptLength: prompt.count, vocabSize: model.vocabSize,
        matchPattern: [true, false, false, false, false, false, false])

    let denseTarget = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")
    let moeTarget = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")

    let denseDec = try HeterogeneousSpeculativeDecoder(
        draft: denseDraft, target: denseTarget, maxDraftTokens: 7, moePolicy: nil)
    let moeDec = try HeterogeneousSpeculativeDecoder(
        draft: moeDraft, target: moeTarget, maxDraftTokens: 7,
        moePolicy: MoEHorizonPolicy(ffnBandwidthFraction: 0.70, minUtilityToExpand: 1.4, minUtilityToHold: 1.15))

    let denseGen = try await denseDec.generate(prompt: prompt, maximumTokens: maxGen)
    let moeGen = try await moeDec.generate(prompt: prompt, maximumTokens: maxGen)

    #expect(denseGen.tokens == ar.tokens)
    #expect(moeGen.tokens == ar.tokens)

    let denseBytesPerTok = Double(denseGen.totalLogicalRoutedWeightBytes) / Double(denseGen.tokens.count)
    let moeBytesPerTok = Double(moeGen.totalLogicalRoutedWeightBytes) / Double(moeGen.tokens.count)
    let denseUniquePerTok = Double(denseGen.totalUniqueExperts) / Double(denseGen.tokens.count)
    let moeUniquePerTok = Double(moeGen.totalUniqueExperts) / Double(moeGen.tokens.count)
    print(
        String(
            format: "[CTRL] Dense-Policy: draft=%d calls=%d unique/tok=%.2f MB/tok=%.3f | MoE-Policy: draft=%d calls=%d unique/tok=%.2f MB/tok=%.3f",
            denseGen.totalDraftTokens, denseGen.totalTargetCalls, denseUniquePerTok, denseBytesPerTok / 1e6,
            moeGen.totalDraftTokens, moeGen.totalTargetCalls, moeUniquePerTok, moeBytesPerTok / 1e6))

    #expect(moeGen.totalDraftTokens < denseGen.totalDraftTokens)
    #expect(moeBytesPerTok < denseBytesPerTok)
    #expect(moeUniquePerTok < denseUniquePerTok)
}

@Test func zeroDraftSuffixNGramMoESpeculativeBitExact() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let model = try CausalMoELanguageModel.makeSynthetic(
        layers: 2, modelWidth: 16, expertHidden: 24, expertCount: 8, topK: 2,
        heads: 2, kvHeads: 1, vocabSize: 32, context: 64, seed: 404)
    let target = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")

    // Case 1: Repetitive prompt exercising real suffix n-gram proposals + rollback.
    let repPrompt = [4, 9, 2, 7, 4, 9, 2, 7, 4, 9]
    let repAR = try await target.generateGreedyAR(prompt: repPrompt, maximumTokens: 20)
    await target.reset(); await target.resetCounters()
    let repDec = try HeterogeneousSpeculativeDecoder(
        draft: SuffixNGramDraft(maxNGramOrder: 4), target: target,
        maxDraftTokens: 6, moePolicy: MoEHorizonPolicy())
    let repGen = try await repDec.generate(prompt: repPrompt, maximumTokens: 20)
    #expect(repGen.tokens == repAR.tokens)
    #expect(repGen.totalDraftTokens > 0)

    // Case 2: Non-repetitive prompt exercising graceful zero-draft fallback.
    let uniqPrompt = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    let uniqAR = try await target.generateGreedyAR(prompt: uniqPrompt, maximumTokens: 16)
    await target.reset(); await target.resetCounters()
    let uniqDec = try HeterogeneousSpeculativeDecoder(
        draft: SuffixNGramDraft(maxNGramOrder: 4), target: target,
        maxDraftTokens: 6, moePolicy: MoEHorizonPolicy())
    let uniqGen = try await uniqDec.generate(prompt: uniqPrompt, maximumTokens: 16)
    #expect(uniqGen.tokens == uniqAR.tokens)
}
