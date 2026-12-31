import Foundation

/// Lightweight draft generator (typically bound to Dual 16-core ANE on iPhone 18 Pro+
/// via Core AI or Core ML) proposing `count` lookahead tokens.
public protocol SpeculativeDraftModel: Sendable {
    var backend: Backend { get }
    func propose(prefix: [Int], count: Int) async throws -> [Int]
}

/// High-capacity target verifier (typically bound to Metal 4 GPU Neural Accelerators)
/// that scores `draftTokens.count + 1` positions in a single compute-bound batched pass.
public protocol SpeculativeTargetModel: Sendable {
    var backend: Backend { get }
    var stopTokens: Set<Int> { get }
    /// Returns `draftTokens.count + 1` logit rows: row `i` predicts the token
    /// following `(prefix + draftTokens[..<i])`.
    func verifyBatch(prefix: [Int], draftTokens: [Int]) async throws -> [[Float]]
    /// Returns logits alongside optional per-step MoE telemetry so the
    /// controller can react to unique-expert bandwidth expansion.
    func verifyBatchDetailed(
        prefix: [Int], draftTokens: [Int]
    ) async throws -> (logits: [[Float]], telemetry: SpeculativeVerificationTelemetry?)
    /// Greedy verification returning the `draftTokens.count + 1` winning token IDs
    /// directly (enabling zero-readback GPU-side `lm_head` argmax) alongside optional
    /// per-step MoE telemetry.
    func verifyBatchGreedyDetailed(
        prefix: [Int], draftTokens: [Int]
    ) async throws -> (tokens: [Int], telemetry: SpeculativeVerificationTelemetry?)
}

/// Per-verification-step aggregate MoE expert telemetry (privacy-preserving:
/// never contains expert IDs or token contents).
public struct SpeculativeVerificationTelemetry: Codable, Equatable, Sendable {
    public let uniqueExperts: Int
    public let selections: Int
    public let logicalRoutedWeightBytes: Int
    public let expertLayers: Int
    public let topK: Int
    public let totalExperts: Int

    public init(
        uniqueExperts: Int, selections: Int, logicalRoutedWeightBytes: Int,
        expertLayers: Int, topK: Int, totalExperts: Int
    ) {
        self.uniqueExperts = uniqueExperts
        self.selections = selections
        self.logicalRoutedWeightBytes = logicalRoutedWeightBytes
        self.expertLayers = expertLayers
        self.topK = topK
        self.totalExperts = totalExperts
    }

    public var meanUniqueExpertsPerLayer: Double {
        expertLayers > 0 ? Double(uniqueExperts) / Double(expertLayers) : 0
    }

    public var coactivationExpansion: Double {
        topK > 0 ? meanUniqueExpertsPerLayer / Double(topK) : 1.0
    }
}

public extension SpeculativeTargetModel {
    /// Returns logits alongside optional per-step MoE telemetry so the
    /// controller can react to unique-expert bandwidth expansion.
    func verifyBatchDetailed(
        prefix: [Int], draftTokens: [Int]
    ) async throws -> (logits: [[Float]], telemetry: SpeculativeVerificationTelemetry?) {
        (try await verifyBatch(prefix: prefix, draftTokens: draftTokens), nil)
    }

    func verifyBatchGreedyDetailed(
        prefix: [Int], draftTokens: [Int]
    ) async throws -> (tokens: [Int], telemetry: SpeculativeVerificationTelemetry?) {
        let (rows, telemetry) = try await verifyBatchDetailed(prefix: prefix, draftTokens: draftTokens)
        var ids = [Int]()
        ids.reserveCapacity(rows.count)
        for row in rows {
            guard let first = row.first else { throw AdaptiveError("empty logit row") }
            var bestIndex = 0
            var bestValue = first
            for i in 1..<row.count where row[i] > bestValue {
                bestValue = row[i]
                bestIndex = i
            }
            ids.append(bestIndex)
        }
        return (ids, telemetry)
    }
}

/// Lossless verification-window horizon policy for MoE targets.
/// Models Eq. (2) step utility as `(accepted + 1) / ((1 - f) + f * u(W) / k)`,
/// shrinking `adaptiveK` (and optionally falling back to pure AR `k = 0`) when
/// unique-expert bandwidth expansion outweighs accepted tokens per step.
public struct MoEHorizonPolicy: Codable, Equatable, Sendable {
    public let ffnBandwidthFraction: Double
    public let minUtilityToExpand: Double
    public let minUtilityToHold: Double
    public let allowZeroDraftFallback: Bool
    public let arCooldownSteps: Int

    public init(
        ffnBandwidthFraction: Double = 0.65,
        minUtilityToExpand: Double = 1.35,
        minUtilityToHold: Double = 1.05,
        allowZeroDraftFallback: Bool = true,
        arCooldownSteps: Int = 4
    ) {
        self.ffnBandwidthFraction = ffnBandwidthFraction
        self.minUtilityToExpand = minUtilityToExpand
        self.minUtilityToHold = minUtilityToHold
        self.allowZeroDraftFallback = allowZeroDraftFallback
        self.arCooldownSteps = max(1, arCooldownSteps)
    }

    public func relativeCost(for telemetry: SpeculativeVerificationTelemetry) -> Double {
        let f = min(max(ffnBandwidthFraction, 0.0), 1.0)
        return (1.0 - f) + f * max(1.0, telemetry.coactivationExpansion)
    }
}

public struct SpeculativeGeneration: Codable, Equatable, Sendable {
    public let tokens: [Int]
    public let draftBackend: Backend
    public let targetBackend: Backend
    public let totalTargetCalls: Int
    public let totalDraftTokens: Int
    public let acceptedDraftTokens: Int
    public let pausedForThermalOrUI: Int
    public let elapsedMS: Double
    public let totalUniqueExperts: Int
    public let totalExpertSelections: Int
    public let totalLogicalRoutedWeightBytes: Int
    public let expertLayerCalls: Int

    public init(
        tokens: [Int], draftBackend: Backend, targetBackend: Backend,
        totalTargetCalls: Int, totalDraftTokens: Int, acceptedDraftTokens: Int,
        pausedForThermalOrUI: Int, elapsedMS: Double,
        totalUniqueExperts: Int = 0, totalExpertSelections: Int = 0,
        totalLogicalRoutedWeightBytes: Int = 0, expertLayerCalls: Int = 0
    ) {
        self.tokens = tokens
        self.draftBackend = draftBackend
        self.targetBackend = targetBackend
        self.totalTargetCalls = totalTargetCalls
        self.totalDraftTokens = totalDraftTokens
        self.acceptedDraftTokens = acceptedDraftTokens
        self.pausedForThermalOrUI = pausedForThermalOrUI
        self.elapsedMS = elapsedMS
        self.totalUniqueExperts = totalUniqueExperts
        self.totalExpertSelections = totalExpertSelections
        self.totalLogicalRoutedWeightBytes = totalLogicalRoutedWeightBytes
        self.expertLayerCalls = expertLayerCalls
    }

    public var acceptanceRate: Double {
        totalDraftTokens > 0 ? Double(acceptedDraftTokens) / Double(totalDraftTokens) : 0
    }

    public var tokensPerTargetStep: Double {
        totalTargetCalls > 0 ? Double(tokens.count) / Double(totalTargetCalls) : 0
    }

    public var meanUniqueExpertsPerLayerStep: Double {
        expertLayerCalls > 0 ? Double(totalUniqueExperts) / Double(expertLayerCalls) : 0
    }
}

/// Adaptive heterogeneous speculative decoder designed for A20 Pro (iPhone 18 Pro+)
/// and M5+ iPad Pro: runs a lightweight draft model on the Dual 16-core ANE while
/// batch-verifying `K + 1` tokens in one pass on Metal 4 GPU Neural Accelerators.
///
/// Guarantees token-for-token exact greedy equivalence to the target model while
/// dynamically adapting lookahead depth `K` to acceptance rate, thermal tier, and
/// 120Hz ProMotion UI GPU contention (and optional MoE unique-expert expansion).
public actor HeterogeneousSpeculativeDecoder<
    Draft: SpeculativeDraftModel, Target: SpeculativeTargetModel
> {
    public let draft: Draft
    public let target: Target
    public let maxDraftTokens: Int
    public let moePolicy: MoEHorizonPolicy?
    private let readResources: @Sendable () -> Resources
    private var adaptiveK: Int
    private var emaAcceptance: Double = 0.7
    private var emaUtility: Double = 1.5
    private var cooldownARSteps: Int = 0

    public init(
        draft: Draft,
        target: Target,
        maxDraftTokens: Int = 5,
        moePolicy: MoEHorizonPolicy? = nil,
        resources: @escaping @Sendable () -> Resources = { .current() }
    ) throws {
        try require((1...16).contains(maxDraftTokens), "invalid speculative draft horizon")
        self.draft = draft
        self.target = target
        self.maxDraftTokens = maxDraftTokens
        self.moePolicy = moePolicy
        self.readResources = resources
        self.adaptiveK = min(4, maxDraftTokens)
    }

    private static func argmax(_ logits: [Float]) throws -> Int {
        guard let best = logits.indices.max(by: {
            logits[$0] == logits[$1] ? $0 > $1 : logits[$0] < logits[$1]
        }) else {
            throw AdaptiveError("empty target logits row")
        }
        return best
    }

    private func effectiveDraftCount(remaining: Int, resources: Resources) -> (k: Int, paused: Bool) {
        guard remaining > 1 else { return (0, false) }
        let thermal = ThermalTier(rawThermal: resources.thermal)
        let uiContended = (resources.gpuQueueWaitMS ?? 0) >= 2.5
        if thermal.avoidsSustainedGPU || uiContended || resources.lowPower {
            return (0, true)
        }
        let thermalCap = thermal == .fair ? min(2, maxDraftTokens) : maxDraftTokens
        return (min(remaining - 1, thermalCap, adaptiveK), false)
    }

    private func updateHorizon(
        proposed: Int, accepted: Int, telemetry: SpeculativeVerificationTelemetry?
    ) {
        guard let policy = moePolicy, let t = telemetry else {
            guard proposed > 0 else { return }
            let rate = Double(accepted) / Double(proposed)
            emaAcceptance = 0.7 * emaAcceptance + 0.3 * rate
            if emaAcceptance >= 0.75 && adaptiveK < maxDraftTokens {
                adaptiveK += 1
            } else if emaAcceptance < 0.35 && adaptiveK > 1 {
                adaptiveK -= 1
            }
            return
        }
        if proposed == 0 {
            if cooldownARSteps > 0 {
                cooldownARSteps -= 1
                if cooldownARSteps == 0 {
                    adaptiveK = min(1, maxDraftTokens)
                }
            }
            return
        }
        let relCost = policy.relativeCost(for: t)
        let stepUtility = Double(accepted + 1) / max(1.0, relCost)
        emaUtility = 0.65 * emaUtility + 0.35 * stepUtility
        let rate = Double(accepted) / Double(proposed)
        emaAcceptance = 0.7 * emaAcceptance + 0.3 * rate

        if emaUtility >= policy.minUtilityToExpand && emaAcceptance >= 0.70 && adaptiveK < maxDraftTokens {
            adaptiveK += 1
        } else if emaUtility < 1.0 && policy.allowZeroDraftFallback {
            if adaptiveK > 1 {
                adaptiveK -= 1
            } else {
                adaptiveK = 0
                cooldownARSteps = policy.arCooldownSteps
            }
        } else if (emaUtility < policy.minUtilityToHold || emaAcceptance < 0.35) && adaptiveK > 1 {
            adaptiveK -= 1
        }
    }

    /// Generates up to `maximumTokens` starting from `prompt`, producing the exact
    /// greedy sequence of `target` while accelerating decode via ANE/GPU speculation.
    public func generate(prompt: [Int], maximumTokens: Int) async throws -> SpeculativeGeneration {
        try require(!prompt.isEmpty && maximumTokens > 0, "invalid speculative prompt or budget")
        let start = ContinuousClock.now
        var sequence = prompt
        var emitted = [Int]()
        emitted.reserveCapacity(maximumTokens)

        var targetCalls = 0
        var totalDraft = 0
        var acceptedDraft = 0
        var pausedSteps = 0
        var totalUnique = 0
        var totalSelections = 0
        var totalWeightBytes = 0
        var layerCalls = 0

        while emitted.count < maximumTokens {
            try Task.checkCancellation()
            let live = readResources()
            let remaining = maximumTokens - emitted.count
            let (k, paused) = effectiveDraftCount(remaining: remaining, resources: live)
            if paused { pausedSteps += 1 }

            let proposals: [Int]
            if k > 0 {
                let raw = try await draft.propose(prefix: sequence, count: k)
                proposals = Array(raw.prefix(k))
            } else {
                proposals = []
            }
            totalDraft += proposals.count

            let (targetTokens, stepTelemetry) = try await target.verifyBatchGreedyDetailed(
                prefix: sequence, draftTokens: proposals)
            targetCalls += 1
            if let t = stepTelemetry {
                totalUnique += t.uniqueExperts
                totalSelections += t.selections
                totalWeightBytes += t.logicalRoutedWeightBytes
                layerCalls += t.expertLayers
            }
            try require(
                targetTokens.count == proposals.count + 1,
                "target verifyBatch must return draftTokens.count + 1 token IDs")

            var matched = 0
            var stopped = false
            var diverged = false

            for i in 0..<proposals.count {
                let targetTok = targetTokens[i]
                if targetTok == proposals[i] {
                    emitted.append(targetTok)
                    sequence.append(targetTok)
                    matched += 1
                    acceptedDraft += 1
                    if target.stopTokens.contains(targetTok) || emitted.count == maximumTokens {
                        stopped = true
                        break
                    }
                } else {
                    emitted.append(targetTok)
                    sequence.append(targetTok)
                    diverged = true
                    if target.stopTokens.contains(targetTok) || emitted.count == maximumTokens {
                        stopped = true
                    }
                    break
                }
            }

            // All K draft tokens matched: emit the free bonus token from row K.
            if !stopped && !diverged {
                let bonus = targetTokens[proposals.count]
                emitted.append(bonus)
                sequence.append(bonus)
                if target.stopTokens.contains(bonus) { stopped = true }
            }

            updateHorizon(proposed: proposals.count, accepted: matched, telemetry: stepTelemetry)
            if stopped { break }

            let pacing = ThermalTier(rawThermal: live.thermal).recommendedPacingMS
            if pacing > 0 {
                try? await Task.sleep(for: .milliseconds(pacing))
            }
        }

        return SpeculativeGeneration(
            tokens: emitted,
            draftBackend: draft.backend,
            targetBackend: target.backend,
            totalTargetCalls: targetCalls,
            totalDraftTokens: totalDraft,
            acceptedDraftTokens: acceptedDraft,
            pausedForThermalOrUI: pausedSteps,
            elapsedMS: milliseconds(.now - start),
            totalUniqueExperts: totalUnique,
            totalExpertSelections: totalSelections,
            totalLogicalRoutedWeightBytes: totalWeightBytes,
            expertLayerCalls: layerCalls)
    }
}

/// Stateful KV-cached speculative draft adapter wrapping a `DenseDecoder` + `TextSession`.
/// Uses `O(1)` `TextSession.rollback(to:)` after verification mismatches so only
/// newly accepted/corrected tokens are processed instead of recomputing the full prefix.
public actor StatefulDenseDraft: SpeculativeDraftModel {
    public nonisolated let backend: Backend
    private let model: DenseDecoder
    private let session: TextSession
    private var cachedTokens = [Int]()
    private var lastLogits: [Float]?
    public private(set) var totalTokensComputed = 0
    public private(set) var rollbackCount = 0

    public init(
        model: DenseDecoder,
        device: ProjectionDevice = .cpu,
        precision: KVStoragePrecision = .float16,
        pageSize: Int = 16,
        fused: Bool = true,
        budget: MemoryBudget? = nil,
        backend: Backend? = nil
    ) throws {
        self.model = model
        self.session = try model.session(
            device: device, pageSize: pageSize, fused: fused, budget: budget, precision: precision)
        if let backend {
            self.backend = backend
        } else {
            switch device {
            case .cpu: self.backend = .accelerate
            case .gpu: self.backend = .metal
            }
        }
    }

    public func reset() async {
        await session.reset()
        cachedTokens.removeAll()
        lastLogits = nil
    }

    private static func argmax(_ row: [Float]) throws -> Int {
        guard let best = row.indices.max(by: {
            row[$0] == row[$1] ? $0 > $1 : row[$0] < row[$1]
        }) else { throw AdaptiveError("empty draft logits") }
        return best
    }

    public func propose(prefix: [Int], count: Int) async throws -> [Int] {
        try require(!prefix.isEmpty && count >= 0, "invalid draft request")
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
                    // Draft only needs the last row's logits — avoids projecting
                    // all intermediate suffix rows through `lm_head`.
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

/// Stateful KV-cached speculative target verifier wrapping a `DenseDecoder` + `TextSession`.
/// Verifies `K + 1` tokens in a single batched forward pass while reusing the verified
/// KV prefix via `O(1)` `TextSession.rollback(to:)`.
public actor StatefulDenseTarget: SpeculativeTargetModel {
    public nonisolated let backend: Backend
    public nonisolated let stopTokens: Set<Int>
    private let model: DenseDecoder
    private let session: TextSession
    private var cachedTokens = [Int]()
    public private(set) var totalTokensComputed = 0
    public private(set) var rollbackCount = 0

    public init(
        model: DenseDecoder,
        device: ProjectionDevice = .cpu,
        precision: KVStoragePrecision = .float16,
        pageSize: Int = 16,
        fused: Bool = true,
        budget: MemoryBudget? = nil,
        backend: Backend? = nil
    ) throws {
        self.model = model
        self.stopTokens = model.stopTokens
        self.session = try model.session(
            device: device, pageSize: pageSize, fused: fused, budget: budget, precision: precision)
        if let backend {
            self.backend = backend
        } else {
            switch device {
            case .cpu: self.backend = .accelerate
            case .gpu: self.backend = .metal
            }
        }
    }

    public func reset() async {
        await session.reset()
        cachedTokens.removeAll()
    }

    public func verifyBatch(prefix: [Int], draftTokens: [Int]) async throws -> [[Float]] {
        try require(!prefix.isEmpty, "empty speculative prefix")
        let full = prefix + draftTokens
        try require(full.count <= model.context, "speculative verification exceeds context limit")

        var lcp = 0
        let commonLimit = min(cachedTokens.count, prefix.count)
        while lcp < commonLimit && cachedTokens[lcp] == prefix[lcp] { lcp += 1 }

        // Keep at most `prefix.count - 1` cached tokens so row 0 of the returned
        // logits always evaluates `prefix.last` (predicting the token after `prefix`).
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

        // Slice the trailing `draftTokens.count + 1` logit rows corresponding to
        // positions `(prefix.count - 1) ..< full.count`.
        let startRow = logitsMatrix.rows - neededCount
        try require(startRow >= 0 && logitsMatrix.columns == vocab, "unexpected batch logits shape")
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
    /// Convenience factory pairing a stateful KV-cached draft model and target model
    /// into a `HeterogeneousSpeculativeDecoder` with `O(1)` KV rollback.
    static func makeSpeculativeDecoder(
        draft: DenseDecoder,
        target: DenseDecoder,
        draftDevice: ProjectionDevice = .cpu,
        targetDevice: ProjectionDevice = .cpu,
        kvPrecision: KVStoragePrecision = .float16,
        maxDraftTokens: Int = 5,
        resources: @escaping @Sendable () -> Resources = { .current() }
    ) throws -> HeterogeneousSpeculativeDecoder<StatefulDenseDraft, StatefulDenseTarget> {
        let draftAdapter = try StatefulDenseDraft(
            model: draft, device: draftDevice, precision: kvPrecision)
        let targetAdapter = try StatefulDenseTarget(
            model: target, device: targetDevice, precision: kvPrecision)
        return try HeterogeneousSpeculativeDecoder(
            draft: draftAdapter,
            target: targetAdapter,
            maxDraftTokens: maxDraftTokens,
            resources: resources)
    }
}
