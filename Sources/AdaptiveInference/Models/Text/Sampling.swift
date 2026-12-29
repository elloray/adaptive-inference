import Foundation

/// Token sampling configuration for autoregressive text generation.
/// Set `temperature <= 0` and `repetitionPenalty <= 1.0` to take the zero-readback
/// device-side GPU argmax fast path (only 8 bytes read back from Metal per token).
public struct SamplingConfig: Codable, Equatable, Hashable, Sendable {
    /// Softmax temperature. `<= 0` selects deterministic greedy argmax.
    public var temperature: Float
    /// Top-K truncation (`0` disables top-K).
    public var topK: Int
    /// Nucleus (top-P) cumulative probability cutoff (`1.0` disables top-P).
    public var topP: Float
    /// Min-P relative probability floor (`0.0` disables min-P).
    public var minP: Float
    /// Multiplicative repetition penalty (`1.0` disables penalty; typical: `1.05...1.2`).
    public var repetitionPenalty: Float
    /// Trailing token window scanned by `repetitionPenalty`.
    public var repetitionWindow: Int
    /// Optional fixed seed for reproducible stochastic sampling.
    public var seed: UInt64?
    /// Text stop sequences (matched cleanly across multi-token boundaries).
    public var stopSequences: [String]
    /// Additional token IDs that immediately end generation.
    public var stopTokenIDs: Set<Int>

    public init(
        temperature: Float = 0.0,
        topK: Int = 0,
        topP: Float = 1.0,
        minP: Float = 0.0,
        repetitionPenalty: Float = 1.0,
        repetitionWindow: Int = 64,
        seed: UInt64? = nil,
        stopSequences: [String] = [],
        stopTokenIDs: Set<Int> = []
    ) {
        self.temperature = temperature
        self.topK = max(0, topK)
        self.topP = min(1.0, max(0.0, topP))
        self.minP = min(1.0, max(0.0, minP))
        self.repetitionPenalty = max(1.0, repetitionPenalty)
        self.repetitionWindow = max(0, repetitionWindow)
        self.seed = seed
        self.stopSequences = stopSequences.filter { !$0.isEmpty }
        self.stopTokenIDs = stopTokenIDs
    }

    public static let greedy = SamplingConfig(
        temperature: 0.0, topK: 0, topP: 1.0, minP: 0.0, repetitionPenalty: 1.0)

    public static let balanced = SamplingConfig(
        temperature: 0.7, topK: 40, topP: 0.9, minP: 0.05, repetitionPenalty: 1.1)

    public static let creative = SamplingConfig(
        temperature: 1.0, topK: 80, topP: 0.95, minP: 0.02, repetitionPenalty: 1.15)

    /// True when the sampler is purely greedy without repetition penalty, allowing
    /// the GPU-resident pipeline to use zero-vocab-readback device-side argmax.
    public var usesFastGPUArgmax: Bool {
        temperature <= 0 && repetitionPenalty <= 1.0
    }
}

/// Reason why a streaming or chat generation turn finished.
public enum FinishReason: String, Codable, Equatable, Sendable {
    case stopToken
    case stopSequence
    case maxTokens
    case contextLimit
}

/// Real-time token event yielded by `stream(...)` and `ChatSession.stream(...)`.
public struct TokenEvent: Equatable, Sendable {
    public let tokenID: Int
    /// UTF-8-safe incremental text delta (never splits multi-byte characters).
    public let text: String
    /// Zero-based generation step index (`0` = first token right after prefill).
    public let step: Int
    /// Latency for this step in milliseconds (`step == 0` is prefill TTFT).
    public let elapsedMS: Double
    /// Running decode throughput in tokens/sec (`0` on the prefill step).
    public let tokensPerSecond: Double
    /// Non-nil on the terminal event of the stream.
    public let finishReason: FinishReason?

    public init(
        tokenID: Int,
        text: String,
        step: Int,
        elapsedMS: Double,
        tokensPerSecond: Double,
        finishReason: FinishReason? = nil
    ) {
        self.tokenID = tokenID
        self.text = text
        self.step = step
        self.elapsedMS = elapsedMS
        self.tokensPerSecond = tokensPerSecond
        self.finishReason = finishReason
    }
}

/// Deterministic SplitMix64-backed token sampler supporting temperature, top-K,
/// min-P, nucleus top-P, and multiplicative repetition penalty.
public struct TokenSampler: Sendable {
    public let config: SamplingConfig
    private var state: UInt64

    public init(config: SamplingConfig = .greedy) {
        self.config = config
        let initial = config.seed ?? UInt64.random(in: 1...UInt64.max)
        self.state = initial == 0 ? 0x9E37_79B9_7F4A_7C15 : initial
    }

    private mutating func nextUnitDouble() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z = z ^ (z >> 31)
        // Map top 53 bits cleanly into [0, 1).
        return Double(z >> 11) * (1.0 / Double(1 << 53))
    }

    public mutating func sample(logits rawLogits: [Float], recentTokens: ArraySlice<Int> = []) throws -> Int {
        try require(!rawLogits.isEmpty, "empty logits vector")
        var logits = rawLogits

        // 1. Repetition penalty over trailing window.
        if config.repetitionPenalty > 1.0 && config.repetitionWindow > 0 && !recentTokens.isEmpty {
            let penalty = config.repetitionPenalty
            let start = max(recentTokens.startIndex, recentTokens.endIndex - config.repetitionWindow)
            var seen = Set<Int>()
            for idx in start..<recentTokens.endIndex {
                let tok = recentTokens[idx]
                if tok >= 0 && tok < logits.count && seen.insert(tok).inserted {
                    if logits[tok] > 0 {
                        logits[tok] /= penalty
                    } else {
                        logits[tok] *= penalty
                    }
                }
            }
        }

        // 2. Deterministic greedy argmax (tie-breaks lowest token ID to match Metal GPU argmax).
        if config.temperature <= 0 {
            var bestID = 0
            var bestVal = -Float.infinity
            for i in logits.indices {
                let v = logits[i]
                if v > bestVal {
                    bestVal = v
                    bestID = i
                }
            }
            return bestID
        }

        // 3. Temperature-scaled softmax + min-P / top-K / top-P filtering.
        let invTemp = 1.0 / config.temperature
        var maxScaled = -Float.infinity
        for i in logits.indices {
            let v = logits[i] * invTemp
            logits[i] = v
            if v > maxScaled { maxScaled = v }
        }

        var candidates = [(id: Int, weight: Double)]()
        candidates.reserveCapacity(min(logits.count, max(64, config.topK > 0 ? config.topK * 2 : 256)))

        // Pre-filter with minP in unnormalized exp space (`exp(v - max) >= minP`).
        let minExp = Double(config.minP)
        var maxProbThreshold = 0.0
        if minExp > 0 {
            maxProbThreshold = minExp
        }

        for i in logits.indices {
            let w = exp(Double(logits[i] - maxScaled))
            if w.isFinite && w >= maxProbThreshold {
                candidates.append((i, w))
            }
        }
        if candidates.isEmpty {
            // Fallback to argmax if all logits were non-finite.
            var bestID = 0
            var bestVal = -Float.infinity
            for i in logits.indices where logits[i] > bestVal {
                bestVal = logits[i]
                bestID = i
            }
            return bestID
        }

        candidates.sort { lhs, rhs in
            lhs.weight == rhs.weight ? lhs.id < rhs.id : lhs.weight > rhs.weight
        }

        if config.topK > 0 && candidates.count > config.topK {
            candidates.removeSubrange(config.topK..<candidates.count)
        }

        var totalWeight = 0.0
        for item in candidates { totalWeight += item.weight }
        guard totalWeight > 0 && totalWeight.isFinite else { return candidates[0].id }

        if config.topP > 0 && config.topP < 1.0 {
            let cutoff = Double(config.topP) * totalWeight
            var cumulative = 0.0
            var keep = 0
            for item in candidates {
                cumulative += item.weight
                keep += 1
                if cumulative >= cutoff { break }
            }
            if keep < candidates.count {
                candidates.removeSubrange(keep..<candidates.count)
                totalWeight = cumulative
            }
        }

        let target = nextUnitDouble() * totalWeight
        var running = 0.0
        for item in candidates {
            running += item.weight
            if target < running { return item.id }
        }
        return candidates[candidates.count - 1].id
    }
}

/// UTF-8-safe incremental text emitter with stop-sequence holdback so streamed
/// Chinese/emoji multi-token characters never emit replacement glyphs (`\u{FFFD}`)
/// and configured `stopSequences` are never leaked into output.
struct IncrementalTextEmitter: Sendable {
    private let stopSequences: [String]
    private let maxHoldbackChars: Int
    private var generatedIDs = [Int]()
    private var emittedCount = 0
    private var stopped = false
    private(set) var fullEmittedText = ""

    init(stopSequences: [String]) {
        self.stopSequences = stopSequences.filter { !$0.isEmpty }
        self.maxHoldbackChars = max(0, (self.stopSequences.map(\.count).max() ?? 0) - 1)
    }

    mutating func push(
        tokenID: Int,
        decode: ([Int]) throws -> String
    ) throws -> (delta: String, matchedStopSequence: Bool) {
        if stopped { return ("", true) }
        generatedIDs.append(tokenID)
        let decoded = try decode(generatedIDs)

        // Check for any complete stop sequence anywhere in the decoded stream.
        var earliestStop: String.Index? = nil
        for seq in stopSequences {
            if let range = decoded.range(of: seq) {
                if earliestStop == nil || range.lowerBound < earliestStop! {
                    earliestStop = range.lowerBound
                }
            }
        }
        if let stopIdx = earliestStop {
            stopped = true
            let clean = String(decoded[..<stopIdx])
            let delta = clean.count > emittedCount ? String(clean.dropFirst(emittedCount)) : ""
            emittedCount = clean.count
            fullEmittedText += delta
            return (delta, true)
        }

        // Hold back trailing U+FFFD (incomplete multi-byte UTF-8 sequence) and any
        // suffix that could still start a stop sequence.
        var safe = decoded
        while safe.last == "\u{FFFD}" { safe.removeLast() }
        let safeEndCount = max(emittedCount, safe.count - maxHoldbackChars)
        if safeEndCount > emittedCount {
            let delta = String(safe.prefix(safeEndCount).dropFirst(emittedCount))
            emittedCount = safeEndCount
            fullEmittedText += delta
            return (delta, false)
        }
        return ("", false)
    }

    /// Flushes any held-back characters once generation ends without a stop sequence.
    mutating func finish(decode: ([Int]) throws -> String) throws -> String {
        guard !stopped && !generatedIDs.isEmpty else { return "" }
        let decoded = try decode(generatedIDs)
        guard decoded.count > emittedCount else { return "" }
        let delta = String(decoded.dropFirst(emittedCount))
        emittedCount = decoded.count
        fullEmittedText += delta
        return delta
    }
}
