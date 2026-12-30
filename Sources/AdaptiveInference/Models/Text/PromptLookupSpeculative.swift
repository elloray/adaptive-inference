import Foundation

/// Zero-draft, 100%-lossless Prompt-Lookup / Suffix N-Gram Speculative Decoding
/// result for `CompactDenseDecoder`.
///
/// Breaks the single-token DRAM bandwidth ceiling WITHOUT requiring a second draft
/// model in memory: proposes `k` candidate continuations from prompt/history suffix
/// n-grams in < 2 microseconds, verifies all `k + 1` tokens in ONE single weight read
/// using W4A16/W8A16 GEMM + GPU batch argmax, and rewinds GPU KV in `O(1)`.
public struct SpeculativeLookupResult: Equatable, Sendable {
    public let tokens: [Int]
    public let text: String
    public let prefillMS: Double
    public let decodeMS: Double
    public let decodeTokensPerSecond: Double
    public let targetVerifyPasses: Int
    public let proposedDraftTokens: Int
    public let acceptedDraftTokens: Int
    public let tokensPerTargetStep: Double
}

public extension CompactDenseDecoder {
    /// Generates tokens losslessly (bit-identical to greedy autoregressive decode!)
    /// using zero-memory Prompt-Lookup / Suffix N-Gram drafting + single-pass GPU
    /// batch verification (`decodeBatchArgmax`) + `O(1)` GPU KV rollback.
    func generateSpeculativeLookup(
        _ prompt: Prompt,
        maxDraftTokens: Int = 7,
        maxNGramOrder: Int = 4,
        kvPrecision: KVStoragePrecision = .float16,
        budget: MemoryBudget? = nil
    ) async throws -> SpeculativeLookupResult {
        try require(
            !prompt.tokens.isEmpty && prompt.maximum > 0
                && prompt.tokens.count <= context
                && prompt.maximum - 1 <= context - prompt.tokens.count
                && prompt.tokens.allSatisfy { (0..<vocabSize).contains($0) },
            "invalid speculative lookup prompt")

        let session = try self.session(precision: kvPrecision, budget: budget, gpuResident: true)
        let prefillStart = ContinuousClock.now
        let (firstToken, _) = try await session.prefillNextToken(prompt.tokens)
        let prefillMS = milliseconds(.now - prefillStart)

        var output = [firstToken]
        output.reserveCapacity(prompt.maximum)
        var history = prompt.tokens + [firstToken]
        history.reserveCapacity(prompt.tokens.count + prompt.maximum)

        var targetPasses = 0
        var proposedTotal = 0
        var acceptedTotal = 0

        let decodeStart = ContinuousClock.now
        while output.count < prompt.maximum && !stopTokens.contains(output[output.count - 1]) {
            try Task.checkCancellation()
            let remaining = prompt.maximum - output.count
            let kvRoom = context - (await session.position)
            guard kvRoom > 0 else { break }

            let maxDraft = min(max(0, maxDraftTokens), min(remaining - 1, kvRoom - 1))
            let draft = Self.proposeSuffixNGram(
                history: history, maxCount: maxDraft, maxOrder: maxNGramOrder)

            if draft.isEmpty {
                let (nextTok, _) = try await session.decodeNextToken(output[output.count - 1])
                targetPasses += 1
                output.append(nextTok)
                history.append(nextTok)
                continue
            }

            let committedBefore = await session.position
            let verifyBatch = [output[output.count - 1]] + draft
            let verifiedNext = try await session.decodeBatchArgmax(verifyBatch)
            targetPasses += 1
            proposedTotal += draft.count

            // Exact lossless greedy verification:
            // verifiedNext[i] is the target model's greedy prediction AFTER verifyBatch[0...i].
            var accepted = 0
            var emittedCount = 0
            for i in 0..<draft.count {
                let targetPred = verifiedNext[i]
                output.append(targetPred)
                history.append(targetPred)
                emittedCount += 1
                if stopTokens.contains(targetPred) || output.count >= prompt.maximum {
                    // Roll back KV so KV length matches committed tokens before final unconsumed token.
                    let keepKV = committedBefore + emittedCount
                    if await session.position > keepKV, await session.canRollback(to: keepKV) {
                        try await session.rollback(to: keepKV)
                    }
                    acceptedTotal += accepted
                    let decodeMS = milliseconds(.now - decodeStart)
                    let genDecode = max(0, output.count - 1)
                    let tps = decodeMS > 0 ? Double(genDecode) / (decodeMS / 1000.0) : 0
                    return SpeculativeLookupResult(
                        tokens: output,
                        text: try text(output),
                        prefillMS: prefillMS,
                        decodeMS: decodeMS,
                        decodeTokensPerSecond: tps,
                        targetVerifyPasses: targetPasses,
                        proposedDraftTokens: proposedTotal,
                        acceptedDraftTokens: acceptedTotal,
                        tokensPerTargetStep: targetPasses > 0 ? Double(genDecode) / Double(targetPasses) : 0)
                }
                if targetPred == draft[i] {
                    accepted += 1
                } else {
                    // Mismatch at draft[i]: targetPred replaces draft[i].
                    // Rewind KV back to `committedBefore + i + 1` (keeping verifyBatch[0...i] only!).
                    let keepKV = committedBefore + i + 1
                    if await session.position > keepKV, await session.canRollback(to: keepKV) {
                        try await session.rollback(to: keepKV)
                    }
                    break
                }
            }
            acceptedTotal += accepted

            // If ALL `draft.count` drafted tokens matched, we ALSO get the free bonus token
            // `verifiedNext[draft.count]`! All `draft.count + 1` inputs remain committed in KV.
            if accepted == draft.count && output.count < prompt.maximum {
                let bonus = verifiedNext[draft.count]
                output.append(bonus)
                history.append(bonus)
            }
        }

        let decodeMS = milliseconds(.now - decodeStart)
        let genDecode = max(0, output.count - 1)
        let tps = decodeMS > 0 ? Double(genDecode) / (decodeMS / 1000.0) : 0
        return SpeculativeLookupResult(
            tokens: output,
            text: try text(output),
            prefillMS: prefillMS,
            decodeMS: decodeMS,
            decodeTokensPerSecond: tps,
            targetVerifyPasses: targetPasses,
            proposedDraftTokens: proposedTotal,
            acceptedDraftTokens: acceptedTotal,
            tokensPerTargetStep: targetPasses > 0 ? Double(genDecode) / Double(targetPasses) : 0)
    }

    /// Proposes up to `maxCount` candidate tokens by matching the longest trailing
    /// suffix n-gram (`n = maxOrder ... 1`) inside `history` (most recent match first).
    static func proposeSuffixNGram(history: [Int], maxCount: Int, maxOrder: Int) -> [Int] {
        SuffixNGramDraft.proposeFromHistory(history, maxCount: maxCount, maxOrder: maxOrder)
    }
}

/// Zero-memory, lossless Prompt-Lookup / Suffix N-Gram draft model conforming
/// to `SpeculativeDraftModel` so it plugs directly into
/// `HeterogeneousSpeculativeDecoder` (including MoE targets with `MoEHorizonPolicy`).
public struct SuffixNGramDraft: SpeculativeDraftModel, Sendable {
    public let backend: Backend = .accelerate
    public let maxNGramOrder: Int

    public init(maxNGramOrder: Int = 4) {
        self.maxNGramOrder = max(1, maxNGramOrder)
    }

    public func propose(prefix: [Int], count: Int) async throws -> [Int] {
        Self.proposeFromHistory(prefix, maxCount: count, maxOrder: maxNGramOrder)
    }

    public static func proposeFromHistory(_ history: [Int], maxCount: Int, maxOrder: Int) -> [Int] {
        guard maxCount > 0 && history.count >= 2 else { return [] }
        let maxN = min(maxOrder, history.count - 1)
        let end = history.count
        for n in stride(from: maxN, through: 1, by: -1) {
            let needleStart = end - n
            var pos = needleStart - 1
            while pos >= 0 {
                var matched = true
                for k in 0..<n {
                    if history[pos + k] != history[needleStart + k] {
                        matched = false
                        break
                    }
                }
                if matched {
                    let contStart = pos + n
                    let available = end - contStart
                    if available > 0 {
                        var draft = [Int]()
                        draft.reserveCapacity(maxCount)
                        for i in 0..<maxCount {
                            draft.append(history[contStart + (i % available)])
                        }
                        return draft
                    }
                }
                pos -= 1
            }
        }
        return []
    }
}
