import Foundation

/// A single turn in a multi-turn conversation managed by `ChatSession`.
public struct ChatMessage: Codable, Equatable, Sendable {
    public enum Role: String, Codable, Equatable, Sendable {
        case system
        case user
        case assistant
    }

    public let role: Role
    public let content: String

    public init(role: Role, content: String) {
        self.role = role
        self.content = content
    }
}

/// Prompt formatting template for `ChatSession`. `.auto` inspects the model's
/// tokenizer vocabulary and architecture family to pick ChatML (Qwen2/Qwen3),
/// Llama 3, Mistral, or a whitespace-safe plain template automatically.
public enum ChatTemplate: String, Codable, Equatable, Sendable {
    case auto
    case chatML
    case llama3
    case mistral
    case plain

    static func resolve(for decoder: CompactDenseDecoder, requested: ChatTemplate) -> ChatTemplate {
        guard requested == .auto else { return requested }
        let vocab = decoder.vocabulary.tokens
        if vocab["<|im_start|>"] != nil && vocab["<|im_end|>"] != nil {
            return .chatML
        }
        if vocab["<|start_header_id|>"] != nil && vocab["<|eot_id|>"] != nil {
            return .llama3
        }
        if vocab["[INST]"] != nil && vocab["[/INST]"] != nil {
            return .mistral
        }
        if decoder.vocabulary.isByteLevel {
            switch decoder.family {
            case .qwen2, .qwen3: return .chatML
            case .llama: return .llama3
            case .mistral: return .mistral
            }
        }
        return .plain
    }

    func extraStopTokens(in vocabulary: Vocabulary) -> Set<Int> {
        var ids = Set<Int>()
        switch self {
        case .chatML:
            if let id = vocabulary.tokens["<|im_end|>"] { ids.insert(id) }
            if let id = vocabulary.tokens["<|endoftext|>"] { ids.insert(id) }
        case .llama3:
            if let id = vocabulary.tokens["<|eot_id|>"] { ids.insert(id) }
            if let id = vocabulary.tokens["<|end_of_text|>"] { ids.insert(id) }
        case .mistral:
            if let id = vocabulary.tokens["</s>"] { ids.insert(id) }
        case .plain, .auto:
            break
        }
        return ids
    }

    func encodeTurnDelta(
        turnIndex: Int,
        systemPrompt: String?,
        userText: String,
        previousEndedWithStopToken: Bool,
        vocabulary: Vocabulary
    ) throws -> [Int] {
        switch self {
        case .chatML:
            var out = [Int]()
            func appendText(_ s: String) throws {
                if !s.isEmpty { out.append(contentsOf: try vocabulary.encodeWords(s)) }
            }
            func appendTag(_ tag: String) throws {
                if let id = vocabulary.tokens[tag] {
                    out.append(id)
                } else {
                    try appendText(tag)
                }
            }
            if turnIndex == 0, let sys = systemPrompt, !sys.isEmpty {
                try appendTag("<|im_start|>")
                try appendText("system\n\(sys)")
                try appendTag("<|im_end|>")
                try appendText("\n")
            } else if turnIndex > 0 {
                if !previousEndedWithStopToken { try appendTag("<|im_end|>") }
                try appendText("\n")
            }
            try appendTag("<|im_start|>")
            try appendText("user\n\(userText)")
            try appendTag("<|im_end|>")
            try appendText("\n")
            try appendTag("<|im_start|>")
            try appendText("assistant\n")
            return out

        case .llama3:
            var out = [Int]()
            func appendText(_ s: String) throws {
                if !s.isEmpty { out.append(contentsOf: try vocabulary.encodeWords(s)) }
            }
            func appendTag(_ tag: String) throws {
                if let id = vocabulary.tokens[tag] {
                    out.append(id)
                } else {
                    try appendText(tag)
                }
            }
            if turnIndex == 0 {
                if let bos = vocabulary.tokens["<|begin_of_text|>"] { out.append(bos) }
                if let sys = systemPrompt, !sys.isEmpty {
                    try appendTag("<|start_header_id|>")
                    try appendText("system")
                    try appendTag("<|end_header_id|>")
                    try appendText("\n\n\(sys)")
                    try appendTag("<|eot_id|>")
                }
            } else if !previousEndedWithStopToken {
                try appendTag("<|eot_id|>")
            }
            try appendTag("<|start_header_id|>")
            try appendText("user")
            try appendTag("<|end_header_id|>")
            try appendText("\n\n\(userText)")
            try appendTag("<|eot_id|>")
            try appendTag("<|start_header_id|>")
            try appendText("assistant")
            try appendTag("<|end_header_id|>")
            try appendText("\n\n")
            return out

        case .mistral:
            var out = [Int]()
            func appendText(_ s: String) throws {
                if !s.isEmpty { out.append(contentsOf: try vocabulary.encodeWords(s)) }
            }
            func appendTag(_ tag: String) throws {
                if let id = vocabulary.tokens[tag] { out.append(id) } else { try appendText(tag) }
            }
            if turnIndex == 0, let bos = vocabulary.tokens["<s>"] { out.append(bos) }
            else if turnIndex > 0 && !previousEndedWithStopToken { try appendTag("</s>") }
            try appendTag("[INST]")
            if turnIndex == 0, let sys = systemPrompt, !sys.isEmpty {
                try appendText(" \(sys)\n\n\(userText) ")
            } else {
                try appendText(" \(userText) ")
            }
            try appendTag("[/INST]")
            return out

        case .plain, .auto:
            var pieces = [String]()
            if turnIndex == 0, let sys = systemPrompt, !sys.isEmpty {
                pieces.append(sys)
            }
            pieces.append(userText)
            return try vocabulary.encodeWords(pieces.joined(separator: " "))
        }
    }
}

/// Performance and KV-cache reuse telemetry recorded for each `ChatSession` turn.
public struct ChatTurnStats: Equatable, Sendable {
    public let turnIndex: Int
    /// Number of new prompt tokens actually evaluated on GPU this turn (delta-only on turn 2+).
    public let promptTokensComputed: Int
    /// Number of prior conversation tokens reused directly from persistent GPU KV memory.
    public let cachedPrefixTokens: Int
    public let generatedTokens: Int
    public let prefillMS: Double
    public let decodeMS: Double
    public let decodeTokensPerSecond: Double
    public let finishReason: FinishReason
}

/// Stateful multi-turn chat engine backed by a persistent GPU-resident
/// `CompactTextSession`.
///
/// Key usability & performance advantages:
/// - **Zero-recompute multi-turn KV reuse**: Turn 2+ encodes ONLY the new user
///   delta tokens directly onto the live GPU KV cache.
/// - **`O(1)` instant `undoLastTurn()`**: Rewinds GPU KV length in constant time
///   without re-prefilling earlier conversation history.
/// - **Real-time UTF-8-safe streaming** with full `SamplingConfig` support.
public actor ChatSession {
    private struct Checkpoint: Sendable {
        let messageCount: Int
        let kvPosition: Int
        let cachedTokensCount: Int
        let endedWithStopToken: Bool
    }

    public nonisolated let model: CompactDenseDecoder
    public nonisolated let template: ChatTemplate
    public nonisolated let systemPrompt: String?
    public nonisolated let kvPrecision: KVStoragePrecision

    private let session: CompactTextSession
    private var messages = [ChatMessage]()
    private var checkpoints = [Checkpoint]()
    private var cachedTokens = [Int]()
    private var lastEndedWithStopToken = false
    private var turnInProgress = false
    public private(set) var lastTurnStats: ChatTurnStats?

    public var history: [ChatMessage] { messages }
    public var turnCount: Int { checkpoints.count }
    public var cachedTokenCount: Int { cachedTokens.count }
    public func kvPosition() async -> Int { await session.position }

    public init(
        model: CompactDenseDecoder,
        systemPrompt: String? = nil,
        template: ChatTemplate = .auto,
        kvPrecision: KVStoragePrecision = .float16,
        budget: MemoryBudget? = nil,
        gpuResident: Bool = true
    ) throws {
        self.model = model
        self.systemPrompt = systemPrompt
        self.template = ChatTemplate.resolve(for: model, requested: template)
        self.kvPrecision = kvPrecision
        self.session = try model.session(
            precision: kvPrecision, budget: budget, gpuResident: gpuResident)
        if let sys = systemPrompt, !sys.isEmpty {
            self.messages.append(ChatMessage(role: .system, content: sys))
        }
    }

    /// Clears conversation history and resets the GPU KV cache.
    public func reset() async {
        await session.reset()
        messages.removeAll()
        if let sys = systemPrompt, !sys.isEmpty {
            messages.append(ChatMessage(role: .system, content: sys))
        }
        checkpoints.removeAll()
        cachedTokens.removeAll()
        lastEndedWithStopToken = false
        lastTurnStats = nil
    }

    /// Rewinds the last `(user, assistant)` turn in `O(1)` time by rolling back
    /// the GPU KV cache cursor directly without recomputing earlier turns.
    /// Returns `true` if a turn was undone, or `false` if history was empty.
    @discardableResult
    public func undoLastTurn() async throws -> Bool {
        guard !turnInProgress else { throw AdmissionFailure.busy }
        guard let checkpoint = checkpoints.popLast() else { return false }
        if checkpoint.kvPosition == 0 {
            await session.reset()
        } else if await session.canRollback(to: checkpoint.kvPosition) {
            try await session.rollback(to: checkpoint.kvPosition)
        } else {
            // Sliding-window KV wrapped past checkpoint; restore cleanly from retained token prefix.
            let prefix = Array(cachedTokens.prefix(checkpoint.cachedTokensCount))
            await session.reset()
            if !prefix.isEmpty {
                _ = try await session.prefillHidden(prefix)
            }
        }
        messages = Array(messages.prefix(checkpoint.messageCount))
        cachedTokens = Array(cachedTokens.prefix(checkpoint.cachedTokensCount))
        lastEndedWithStopToken = checkpoint.endedWithStopToken
        return true
    }

    /// Streams assistant tokens in real time while persisting the entire turn in
    /// GPU KV memory for instant delta-only follow-up turns.
    public nonisolated func stream(
        _ userMessage: String,
        maxTokens: Int = 256,
        sampling: SamplingConfig = .balanced
    ) -> AsyncThrowingStream<TokenEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try await self.runTurn(
                        userMessage: userMessage,
                        maxTokens: maxTokens,
                        sampling: sampling,
                        onEvent: { continuation.yield($0) })
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Runs one conversational turn to completion and returns the assistant text
    /// alongside detailed delta-prefill and KV-reuse statistics.
    public func reply(
        _ userMessage: String,
        maxTokens: Int = 256,
        sampling: SamplingConfig = .balanced
    ) async throws -> (text: String, stats: ChatTurnStats) {
        let text = try await runTurn(
            userMessage: userMessage,
            maxTokens: maxTokens,
            sampling: sampling,
            onEvent: { _ in })
        guard let stats = lastTurnStats else {
            throw AdaptiveError("missing chat turn statistics")
        }
        return (text, stats)
    }

    @discardableResult
    private func runTurn(
        userMessage: String,
        maxTokens: Int,
        sampling: SamplingConfig,
        onEvent: (TokenEvent) -> Void
    ) async throws -> String {
        guard !turnInProgress else { throw AdmissionFailure.busy }
        turnInProgress = true
        defer { turnInProgress = false }

        try require(maxTokens > 0, "maxTokens must be positive")
        let turnIndex = checkpoints.count
        let priorKV = await session.position
        let checkpoint = Checkpoint(
            messageCount: messages.count,
            kvPosition: priorKV,
            cachedTokensCount: cachedTokens.count,
            endedWithStopToken: lastEndedWithStopToken)

        let deltaTokens = try template.encodeTurnDelta(
            turnIndex: turnIndex,
            systemPrompt: systemPrompt,
            userText: userMessage,
            previousEndedWithStopToken: lastEndedWithStopToken,
            vocabulary: model.vocabulary)
        try require(!deltaTokens.isEmpty, "empty encoded chat prompt")
        try require(
            priorKV + deltaTokens.count < model.context,
            "conversation exceeded model context length (\(model.context) tokens)")

        let effectiveMax = min(maxTokens, model.context - (priorKV + deltaTokens.count))
        let allStops = model.stopTokens
            .union(template.extraStopTokens(in: model.vocabulary))
            .union(sampling.stopTokenIDs)

        var sampler = TokenSampler(config: sampling)
        var emitter = IncrementalTextEmitter(stopSequences: sampling.stopSequences)
        var generated = [Int]()
        generated.reserveCapacity(effectiveMax)
        var recentHistory = cachedTokens + deltaTokens

        var decodeMS = 0.0
        var decodeSteps = 0
        var finishReason: FinishReason = .maxTokens
        var endedWithStopToken = false

        do {
            // 1. Delta prefill (or initial prefill on turn 0) directly onto live GPU KV cache.
            let prefillStart = ContinuousClock.now
            var token: Int
            if sampling.usesFastGPUArgmax {
                if priorKV == 0 {
                    (token, _) = try await session.prefillNextToken(deltaTokens)
                } else {
                    (token, _) = try await session.decodeBatchNextToken(deltaTokens)
                }
            } else {
                let logits: [Float]
                if priorKV == 0 {
                    logits = try await session.prefillLastLogits(deltaTokens)
                } else {
                    logits = try await session.decodeBatchLastLogits(deltaTokens)
                }
                token = try sampler.sample(logits: logits, recentTokens: recentHistory[...])
            }
            let prefillMS = milliseconds(.now - prefillStart)

            // 2. Autoregressive decode loop.
            for step in 0..<effectiveMax {
                try Task.checkCancellation()
                let isStopTok = allStops.contains(token)
                let stepMS: Double
                if step == 0 {
                    stepMS = prefillMS
                } else {
                    let t0 = ContinuousClock.now
                    if sampling.usesFastGPUArgmax {
                        (token, _) = try await session.decodeNextToken(generated[generated.count - 1])
                    } else {
                        let logits = try await session.decodeLastLogits(generated[generated.count - 1])
                        token = try sampler.sample(logits: logits, recentTokens: recentHistory[...])
                    }
                    let elapsed = milliseconds(.now - t0)
                    stepMS = elapsed
                    decodeMS += elapsed
                    decodeSteps += 1
                }

                let stopHit = step == 0 ? isStopTok : allStops.contains(token)
                generated.append(token)
                recentHistory.append(token)

                let runningTPS = decodeSteps > 0 && decodeMS > 0
                    ? Double(decodeSteps) / (decodeMS / 1000.0) : 0.0

                if stopHit {
                    endedWithStopToken = true
                    finishReason = .stopToken
                    let tail = try emitter.finish { try self.model.text($0) }
                    onEvent(TokenEvent(
                        tokenID: token, text: tail, step: step,
                        elapsedMS: stepMS, tokensPerSecond: runningTPS, finishReason: .stopToken))
                    break
                }

                let (delta, matchedStopSeq) = try emitter.push(tokenID: token) { try self.model.text($0) }
                let isLastAllowed = step + 1 == effectiveMax
                if matchedStopSeq {
                    finishReason = .stopSequence
                    onEvent(TokenEvent(
                        tokenID: token, text: delta, step: step,
                        elapsedMS: stepMS, tokensPerSecond: runningTPS, finishReason: .stopSequence))
                    break
                } else if isLastAllowed {
                    let tail = try emitter.finish { try self.model.text($0) }
                    finishReason = (priorKV + deltaTokens.count + generated.count >= model.context)
                        ? .contextLimit : .maxTokens
                    onEvent(TokenEvent(
                        tokenID: token, text: delta + tail, step: step,
                        elapsedMS: stepMS, tokensPerSecond: runningTPS, finishReason: finishReason))
                    break
                } else {
                    onEvent(TokenEvent(
                        tokenID: token, text: delta, step: step,
                        elapsedMS: stepMS, tokensPerSecond: runningTPS, finishReason: nil))
                }
            }

            // Ensure the final emitted token is also committed into KV so the next turn's
            // delta appends cleanly after the exact generated token sequence.
            let targetKVPos = priorKV + deltaTokens.count + generated.count
            let currentKVPos = await session.position
            if currentKVPos < targetKVPos, let lastTok = generated.last, currentKVPos < model.context {
                _ = try await session.decodeNextToken(lastTok)
            }

            checkpoints.append(checkpoint)
            messages.append(ChatMessage(role: .user, content: userMessage))
            messages.append(ChatMessage(role: .assistant, content: emitter.fullEmittedText))
            cachedTokens.append(contentsOf: deltaTokens)
            cachedTokens.append(contentsOf: generated)
            lastEndedWithStopToken = endedWithStopToken

            let finalTPS = decodeSteps > 0 && decodeMS > 0
                ? Double(decodeSteps) / (decodeMS / 1000.0) : 0.0
            lastTurnStats = ChatTurnStats(
                turnIndex: turnIndex,
                promptTokensComputed: deltaTokens.count,
                cachedPrefixTokens: priorKV,
                generatedTokens: generated.count,
                prefillMS: prefillMS,
                decodeMS: decodeMS,
                decodeTokensPerSecond: finalTPS,
                finishReason: finishReason)
            return emitter.fullEmittedText
        } catch {
            // Roll back partial KV state on cancellation or error so the session stays consistent.
            if checkpoint.kvPosition == 0 {
                await session.reset()
            } else if await session.canRollback(to: checkpoint.kvPosition) {
                try? await session.rollback(to: checkpoint.kvPosition)
            }
            throw error
        }
    }
}
