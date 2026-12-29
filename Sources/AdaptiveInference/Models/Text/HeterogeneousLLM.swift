import CoreAI
import CoreML
import Foundation
import Metal

/// Result of an ANE prefill pass handed off to GPU decode.
public struct ANEPrefillOutput: Sendable {
    public let backend: Backend
    /// Per-layer key tensors (`[promptLength * kvWidth]` each).
    public let keys: [[Float]]
    /// Per-layer value tensors (`[promptLength * kvWidth]` each).
    public let values: [[Float]]
    /// Final-position token logits (`[vocabSize]`) predicting the first output token.
    public let nextTokenLogits: [Float]
    public let promptLength: Int
    public let bucketLength: Int
    public let prefillMS: Double
    /// Number of Core ML / Core AI ANE regions/blocks executed during prefill.
    public let aneRegionsExecuted: Int

    public init(
        backend: Backend, keys: [[Float]], values: [[Float]], nextTokenLogits: [Float],
        promptLength: Int, bucketLength: Int, prefillMS: Double, aneRegionsExecuted: Int = 0
    ) {
        self.backend = backend
        self.keys = keys
        self.values = values
        self.nextTokenLogits = nextTokenLogits
        self.promptLength = promptLength
        self.bucketLength = bucketLength
        self.prefillMS = prefillMS
        self.aneRegionsExecuted = aneRegionsExecuted
    }
}

/// Protocol for Dual-ANE / Core AI / Core ML prompt prefill accelerators that
/// populate KV caches for subsequent Metal 4 GPU single-command-buffer decode.
public protocol ANETextPrefillProvider: Sendable {
    var backend: Backend { get }
    var layers: Int { get }
    var kvWidth: Int { get }
    var vocabSize: Int { get }
    var supportedBuckets: ShapeBucket { get }
    func supports(promptLength: Int) -> Bool
    func prefill(_ tokens: [Int]) async throws -> ANEPrefillOutput
}

/// Physics-based phase router deciding between Dual-ANE Prefill -> GPU Decode
/// vs All-GPU Prefill -> GPU Decode based on prompt size, 120Hz ProMotion GPU
/// contention, thermal tier, energy goal, and `SiliconPriors`.
public struct HeterogeneousPhaseRouter: Sendable {
    public struct Decision: Equatable, Sendable {
        public let useANEPrefill: Bool
        public let prefillBackend: Backend
        public let decodeBackend: Backend
        public let reason: String
    }

    public let minimumANEPromptTokens: Int

    public init(minimumANEPromptTokens: Int = 16) {
        self.minimumANEPromptTokens = max(1, minimumANEPromptTokens)
    }

    public func decide(
        promptLength: Int,
        goal: Goal,
        resources: Resources = .current(),
        capabilities: SiliconCapabilities = .current(),
        aneProvider: (any ANETextPrefillProvider)?
    ) -> Decision {
        guard let aneProvider, aneProvider.supports(promptLength: promptLength),
            capabilities.aneTier != .none
        else {
            return Decision(
                useANEPrefill: false, prefillBackend: .metal, decodeBackend: .metal,
                reason: "no compatible ANE prefill provider for prompt length \(promptLength)")
        }
        let thermal = ThermalTier(rawThermal: resources.thermal)
        let uiContended = (resources.gpuQueueWaitMS ?? 0) >= 2.5
        if uiContended {
            return Decision(
                useANEPrefill: true, prefillBackend: aneProvider.backend, decodeBackend: .metal,
                reason: "120Hz UI GPU contention detected; steering compute-bound prefill to ANE")
        }
        if thermal.avoidsSustainedGPU || resources.lowPower {
            return Decision(
                useANEPrefill: true, prefillBackend: aneProvider.backend, decodeBackend: .metal,
                reason: "elevated thermal/low-power state; offloading prefill to energy-efficient ANE")
        }
        guard promptLength >= minimumANEPromptTokens else {
            return Decision(
                useANEPrefill: false, prefillBackend: .metal, decodeBackend: .metal,
                reason: "short prompt (\(promptLength) tokens) amortizes better in single-CB GPU prefill")
        }
        let priors = SiliconPriors.forCapabilities(capabilities)
        switch goal {
        case .energy:
            if priors.aneWatts < priors.gpuWatts {
                return Decision(
                    useANEPrefill: true, prefillBackend: aneProvider.backend, decodeBackend: .metal,
                    reason: "energy goal favors ANE prefill (\(priors.aneWatts)W vs GPU \(priors.gpuWatts)W)")
            }
        case .balanced:
            let aneScore = (priors.aneWatts / max(1.0, priors.aneTOPS))
            let gpuScore = (priors.gpuWatts / max(1.0, priors.gpuTOPS))
            if aneScore < gpuScore {
                return Decision(
                    useANEPrefill: true, prefillBackend: aneProvider.backend, decodeBackend: .metal,
                    reason: "balanced goal favors ANE prefill energy-delay product")
            }
        case .performance:
            if priors.aneTOPS > priors.gpuTOPS * 1.15 && promptLength >= 32 {
                return Decision(
                    useANEPrefill: true, prefillBackend: aneProvider.backend, decodeBackend: .metal,
                    reason: "long prompt favors high-TOPS ANE prefill (\(priors.aneTOPS) vs GPU \(priors.gpuTOPS) TOPS)")
            }
        }
        return Decision(
            useANEPrefill: false, prefillBackend: .metal, decodeBackend: .metal,
            reason: "Metal 4 GPU prefill avoids cross-device KV handoff")
    }
}

/// Wraps an exported Core AI `TextProgram` (compiled with `Preference.ane`) as an
/// `ANETextPrefillProvider`, extracting its `next_kv` state for GPU decode handoff.
public final class CoreAITextPrefill: ANETextPrefillProvider, Sendable {
    public let backend: Backend
    public let layers: Int
    public let kvWidth: Int
    public let vocabSize: Int
    public let supportedBuckets: ShapeBucket
    private let program: TextProgram
    private let kvHeads: Int
    private let headWidth: Int

    public init(program: TextProgram, model: DenseDecoder) {
        self.program = program
        self.backend = .coreAI(program.program.preference)
        self.layers = model.layers
        self.kvHeads = model.attention.kvHeads
        self.headWidth = model.attention.width
        self.kvWidth = model.attention.kvWidth
        self.vocabSize = model.vocabSize
        self.supportedBuckets = ShapeBucket(buckets: [program.prompt])
    }

    public func supports(promptLength: Int) -> Bool {
        promptLength == program.prompt
    }

    public func prefill(_ tokens: [Int]) async throws -> ANEPrefillOutput {
        try require(tokens.count == program.prompt, "Core AI ANE text prefill requires exact prompt length")
        let tick = ContinuousClock.now
        let session = program.session()
        let logitsMat = try await session.prefill(tokens)
        let flatKV = try await session.snapshot()
        let prefillMS = milliseconds(.now - tick)

        // Layout from TextProgram: [layers * 2 * kvHeads, capacity, headWidth].
        let capacity = program.capacity
        let planeStride = capacity * headWidth
        let layerStride = 2 * kvHeads * planeStride
        var perLayerKeys = [[Float]]()
        var perLayerValues = [[Float]]()
        perLayerKeys.reserveCapacity(layers)
        perLayerValues.reserveCapacity(layers)

        for l in 0..<layers {
            var kOut = [Float](repeating: 0, count: tokens.count * kvWidth)
            var vOut = [Float](repeating: 0, count: tokens.count * kvWidth)
            let kLayerBase = l * layerStride
            let vLayerBase = kLayerBase + kvHeads * planeStride
            for t in 0..<tokens.count {
                for h in 0..<kvHeads {
                    let kSrc = kLayerBase + h * planeStride + t * headWidth
                    let vSrc = vLayerBase + h * planeStride + t * headWidth
                    let dst = t * kvWidth + h * headWidth
                    for d in 0..<headWidth {
                        kOut[dst + d] = flatKV[kSrc + d]
                        vOut[dst + d] = flatKV[vSrc + d]
                    }
                }
            }
            perLayerKeys.append(kOut)
            perLayerValues.append(vOut)
        }

        return ANEPrefillOutput(
            backend: backend,
            keys: perLayerKeys,
            values: perLayerValues,
            nextTokenLogits: logitsMat.elements,
            promptLength: tokens.count,
            bucketLength: program.prompt,
            prefillMS: prefillMS,
            aneRegionsExecuted: 1)
    }
}

/// Bucketed Core ML Neural Engine (`ANEGraph` + `ANERegion`) prefill accelerator
/// compiled directly from a `DenseDecoder` without an offline `.aimodel` export.
/// Compiles and caches per-layer fused MLP blocks (`postNorm -> fused(gate, up)
/// -> SiLU -> mul -> down -> add`) onto `MLComputeUnits.cpuAndNeuralEngine` keyed
/// by canonical `ShapeBucket` length, zero-pads inputs with `ShapeBucket.pad`,
/// and exports exact per-layer KV tensors for immediate handoff to
/// `CompactDenseDecoder`'s single-command-buffer Metal 4 GPU decode.
public final class ANEBucketedPrefill: ANETextPrefillProvider, Sendable {
    private actor BucketCache {
        private var regionsByBucket = [Int: [ANERegion]]()

        func regions(for bucketRows: Int, decoder: DenseDecoder) async throws -> [ANERegion] {
            if let cached = regionsByBucket[bucketRows] { return cached }
            let specs = try decoder.mlpRegions()
            var compiled = [ANERegion]()
            compiled.reserveCapacity(specs.count)
            for region in specs {
                try Task.checkCancellation()
                compiled.append(try await ANERegion.prepare(region, rows: bucketRows, fused: true, tiled: false))
            }
            regionsByBucket[bucketRows] = compiled
            return compiled
        }

        var compiledBuckets: Set<Int> { Set(regionsByBucket.keys) }
    }

    public let backend: Backend = .coreMLNeuralEngine
    public let layers: Int
    public let kvWidth: Int
    public let vocabSize: Int
    public let supportedBuckets: ShapeBucket
    private let decoder: DenseDecoder
    private let maxPrompt: Int
    private let cache = BucketCache()

    public init(decoder: DenseDecoder, buckets: ShapeBucket = .canonical, maxPrompt: Int? = nil) {
        self.decoder = decoder
        self.layers = decoder.layers
        self.kvWidth = decoder.attention.kvWidth
        self.vocabSize = decoder.vocabSize
        self.supportedBuckets = buckets
        self.maxPrompt = min(decoder.context, maxPrompt ?? decoder.context)
    }

    public var compiledBuckets: Set<Int> {
        get async { await cache.compiledBuckets }
    }

    public func supports(promptLength: Int) -> Bool {
        promptLength > 0 && promptLength <= maxPrompt
    }

    /// Evaluates prompt prefill by padding to a canonical `ShapeBucket`,
    /// executing compiled Core ML `.ane` MLP regions (`ANERegion`), and returning
    /// exact per-layer KV tensors for Metal 4 GPU decode handoff.
    public func prefill(_ tokens: [Int]) async throws -> ANEPrefillOutput {
        try require(supports(promptLength: tokens.count), "prompt exceeds ANE bucketed prefill limit")
        let tick = ContinuousClock.now
        let bucketRows = try supportedBuckets.select(for: tokens.count, maxRows: maxPrompt)
        let aneRegions = try? await cache.regions(for: bucketRows, decoder: decoder)

        let result = try await decoder.prefillWithAccelerator(tokens) { layerIndex, x in
            guard let regions = aneRegions, layerIndex < regions.count else { return nil }
            let (padded, validRows) = try ShapeBucket.pad(x, to: bucketRows)
            let outPadded = try await regions[layerIndex].run(padded)
            return try ShapeBucket.unpad(outPadded, validRows: validRows)
        }
        let prefillMS = milliseconds(.now - tick)
        return ANEPrefillOutput(
            backend: backend,
            keys: result.keys,
            values: result.values,
            nextTokenLogits: result.logits.elements,
            promptLength: tokens.count,
            bucketLength: bucketRows,
            prefillMS: prefillMS,
            aneRegionsExecuted: result.acceleratedLayers)
    }
}

/// Output of `HeterogeneousLLMEngine.generate` detailing phase placement and
/// cross-device KV handoff overhead.
public struct HeterogeneousGeneration: Sendable {
    public let tokens: [Int]
    public let text: String
    public let prefillBackend: Backend
    public let decodeBackend: Backend
    public let routingReason: String
    public let prefillMS: Double
    public let kvHandoffMS: Double
    public let decodeMS: [Double]
    public let gpuCommandBuffers: Int

    public var decodeTokensPerSecond: Double {
        let totalMS = decodeMS.reduce(0, +)
        guard !decodeMS.isEmpty, totalMS > 0 else { return 0 }
        return Double(decodeMS.count) / (totalMS / 1000.0)
    }
}

/// End-to-end heterogeneous LLM orchestrator pairing optional Dual-ANE prompt
/// prefill (`ANETextPrefillProvider`) with single-command-buffer Metal 4 GPU
/// decode (`CompactDenseDecoder`).
public final class HeterogeneousLLMEngine: Sendable {
    public let compact: CompactDenseDecoder
    public let anePrefill: (any ANETextPrefillProvider)?
    public let router: HeterogeneousPhaseRouter

    public init(
        compact: CompactDenseDecoder,
        anePrefill: (any ANETextPrefillProvider)? = nil,
        router: HeterogeneousPhaseRouter = HeterogeneousPhaseRouter()
    ) {
        self.compact = compact
        self.anePrefill = anePrefill
        self.router = router
    }

    private static func argmax(_ row: [Float]) throws -> Int {
        guard let best = row.indices.max(by: {
            row[$0] == row[$1] ? $0 > $1 : row[$0] < row[$1]
        }) else { throw AdaptiveError("empty prefill logits") }
        return best
    }

    public func generate(
        _ prompt: Prompt,
        goal: Goal = .performance,
        kvPrecision: KVStoragePrecision = .float16,
        budget: MemoryBudget? = nil,
        resources: Resources = .current(),
        capabilities: SiliconCapabilities = .current()
    ) async throws -> HeterogeneousGeneration {
        try require(
            !prompt.tokens.isEmpty && prompt.maximum > 0
                && prompt.tokens.count <= compact.context
                && prompt.maximum - 1 <= compact.context - prompt.tokens.count
                && prompt.tokens.allSatisfy { (0..<compact.vocabSize).contains($0) },
            "invalid heterogeneous generation prompt")

        let route = router.decide(
            promptLength: prompt.tokens.count, goal: goal,
            resources: resources, capabilities: capabilities, aneProvider: anePrefill)
        let session = try compact.session(precision: kvPrecision, budget: budget, gpuResident: true)

        var token: Int
        let prefillMS: Double
        let kvHandoffMS: Double

        if route.useANEPrefill, let ane = anePrefill {
            let aneOut = try await ane.prefill(prompt.tokens)
            prefillMS = aneOut.prefillMS
            let handoffTick = ContinuousClock.now
            try await session.importPrefilledKV(
                keys: aneOut.keys, values: aneOut.values, length: aneOut.promptLength)
            token = try Self.argmax(aneOut.nextTokenLogits)
            kvHandoffMS = milliseconds(.now - handoffTick)
        } else {
            let tick = ContinuousClock.now
            (token, _) = try await session.prefillNextToken(prompt.tokens)
            prefillMS = milliseconds(.now - tick)
            kvHandoffMS = 0
        }

        var output = [Int]()
        output.reserveCapacity(prompt.maximum)
        var decodeMS = [Double]()
        decodeMS.reserveCapacity(max(0, prompt.maximum - 1))

        for step in 0..<prompt.maximum {
            try Task.checkCancellation()
            output.append(token)
            if compact.stopTokens.contains(token) || step + 1 == prompt.maximum { break }
            let tick = ContinuousClock.now
            (token, _) = try await session.decodeNextToken(token)
            decodeMS.append(milliseconds(.now - tick))
        }
        let cbCount = await session.gpuCommandBuffersSubmitted
        return HeterogeneousGeneration(
            tokens: output,
            text: try compact.text(output),
            prefillBackend: route.prefillBackend,
            decodeBackend: route.decodeBackend,
            routingReason: route.reason,
            prefillMS: prefillMS,
            kvHandoffMS: kvHandoffMS,
            decodeMS: decodeMS,
            gpuCommandBuffers: cbCount)
    }

    /// Pairs a Dual-ANE Core AI draft program (`TextProgram`) with a Metal 4
    /// GPU-resident `CompactDenseDecoder` target verifier.
    public static func makeANESpeculativeDecoder(
        aneDraft: TextProgram,
        gpuTarget: CompactDenseDecoder,
        kvPrecision: KVStoragePrecision = .float16,
        maxDraftTokens: Int = 5,
        resources: @escaping @Sendable () -> Resources = { .current() }
    ) throws -> HeterogeneousSpeculativeDecoder<TextProgramSpeculativeDraft, CompactSpeculativeTarget> {
        let draft = TextProgramSpeculativeDraft(program: aneDraft)
        let target = try CompactSpeculativeTarget(model: gpuTarget, precision: kvPrecision, backend: .metal)
        return try HeterogeneousSpeculativeDecoder(
            draft: draft, target: target, maxDraftTokens: maxDraftTokens, resources: resources)
    }
}

/// Core AI `.ane` speculative draft model adapter wrapping an exported `TextProgram`.
/// Runs lightweight draft proposals on the Dual 32-core ANE while the large target
/// verifies `K + 1` tokens in parallel on Metal 4 GPU Neural Accelerators.
public actor TextProgramSpeculativeDraft: SpeculativeDraftModel {
    public nonisolated let backend: Backend
    private let program: TextProgram
    private let session: TextProgramSession
    private var cachedTokens = [Int]()
    private var lastLogits: [Float]?

    public init(program: TextProgram) {
        self.program = program
        self.backend = .coreAI(program.program.preference)
        self.session = program.session()
    }

    public func reset() async throws {
        try await session.reset()
        cachedTokens.removeAll()
        lastLogits = nil
    }

    private static func argmax(_ row: [Float]) throws -> Int {
        guard let best = row.indices.max(by: {
            row[$0] == row[$1] ? $0 > $1 : row[$0] < row[$1]
        }) else { throw AdaptiveError("empty ANE draft logits") }
        return best
    }

    public func propose(prefix: [Int], count: Int) async throws -> [Int] {
        try require(!prefix.isEmpty && count >= 0, "invalid ANE draft request")
        guard count > 0, prefix.count >= program.prompt, prefix.count < program.capacity else { return [] }

        var currentLogits: [Float]
        if cachedTokens == prefix, let saved = lastLogits {
            currentLogits = saved
        } else if !cachedTokens.isEmpty && prefix.count > cachedTokens.count
            && Array(prefix.prefix(cachedTokens.count)) == cachedTokens
        {
            var latest = lastLogits ?? []
            for tok in prefix[cachedTokens.count...] {
                let mat = try await session.decode(tok)
                cachedTokens.append(tok)
                latest = mat.elements
            }
            currentLogits = latest
            lastLogits = currentLogits
        } else {
            try await session.reset()
            cachedTokens.removeAll()
            lastLogits = nil
            let prefillSlice = Array(prefix.prefix(program.prompt))
            var latest = try await session.prefill(prefillSlice).elements
            cachedTokens = prefillSlice
            if prefix.count > program.prompt {
                for tok in prefix[program.prompt...] {
                    latest = try await session.decode(tok).elements
                    cachedTokens.append(tok)
                }
            }
            currentLogits = latest
            lastLogits = currentLogits
        }

        var proposals = [Int]()
        proposals.reserveCapacity(count)
        let steps = min(count, program.capacity - cachedTokens.count)
        for step in 0..<steps {
            try Task.checkCancellation()
            let next = try Self.argmax(currentLogits)
            proposals.append(next)
            if step + 1 < steps && cachedTokens.count < program.capacity {
                let mat = try await session.decode(next)
                cachedTokens.append(next)
                currentLogits = mat.elements
                lastLogits = currentLogits
            }
        }
        return proposals
    }
}

/// Core ML `.ane` speculative draft adapter wrapping a stateful `.mlpackage` /
/// `.mlmodelc` draft model loaded via `ModernCoreMLConfig.make(preference: .ane)`.
public actor CoreMLSpeculativeDraft: SpeculativeDraftModel {
    public nonisolated let backend: Backend = .coreMLNeuralEngine
    private let executor: CoreMLExecutor
    private let sessionID = UUID()
    private let inputName: String
    private let logitsName: String
    private let budget: MemoryBudget
    private var cachedTokens = [Int]()
    private var lastLogits: [Float]?

    public init(
        modelURL: URL,
        inputName: String = "input_ids",
        logitsName: String = "logits",
        preference: Preference = .ane,
        budget: MemoryBudget? = nil
    ) async throws {
        let info = try await CoreMLImport(at: modelURL, options: .init())
        self.executor = try await CoreMLExecutor.prepare(info, on: preference)
        self.inputName = inputName
        self.logitsName = logitsName
        self.budget = try budget ?? MemoryBudget(bytes: max(64 << 20, info.interface.stateBytes * 2))
    }

    public func reset() async {
        await executor.reset(sessionID)
        cachedTokens.removeAll()
        lastLogits = nil
    }

    private static func argmax(_ row: [Float]) throws -> Int {
        guard let best = row.indices.max(by: {
            row[$0] == row[$1] ? $0 > $1 : row[$0] < row[$1]
        }) else { throw AdaptiveError("empty Core ML draft logits") }
        return best
    }

    private func extractLastRow(_ tensor: NDArray) throws -> [Float] {
        let values: [Float]
        switch tensor.scalarType {
        case .float16: values = try tensor.values(Float16.self).map(Float.init)
        case .float32: values = try tensor.values(Float.self)
        default: throw AdaptiveError("unsupported Core ML draft logits type")
        }
        guard let vocab = tensor.shape.last, vocab > 0, values.count >= vocab else {
            throw AdaptiveError("invalid Core ML draft logits shape")
        }
        return Array(values.suffix(vocab))
    }

    public func propose(prefix: [Int], count: Int) async throws -> [Int] {
        try require(!prefix.isEmpty && count >= 0, "invalid Core ML draft request")
        guard count > 0 else { return [] }
        var currentLogits: [Float]
        if cachedTokens == prefix, let saved = lastLogits {
            currentLogits = saved
        } else if !cachedTokens.isEmpty && prefix.count > cachedTokens.count
            && Array(prefix.prefix(cachedTokens.count)) == cachedTokens
        {
            var latest = lastLogits ?? []
            for tok in prefix[cachedTokens.count...] {
                let ids = try NDArray([Int32(tok)], [1, 1])
                let out = try await executor.step([inputName: ids], session: sessionID, replacing: false, budget: budget)
                latest = try extractLastRow(out.tensor(logitsName))
                cachedTokens.append(tok)
            }
            currentLogits = latest
            lastLogits = currentLogits
        } else {
            await executor.reset(sessionID)
            cachedTokens.removeAll()
            lastLogits = nil
            var latest = [Float]()
            for (idx, tok) in prefix.enumerated() {
                let ids = try NDArray([Int32(tok)], [1, 1])
                let out = try await executor.step(
                    [inputName: ids], session: sessionID, replacing: idx == 0, budget: budget)
                latest = try extractLastRow(out.tensor(logitsName))
                cachedTokens.append(tok)
            }
            currentLogits = latest
            lastLogits = currentLogits
        }

        var proposals = [Int]()
        proposals.reserveCapacity(count)
        for step in 0..<count {
            try Task.checkCancellation()
            let next = try Self.argmax(currentLogits)
            proposals.append(next)
            if step + 1 < count {
                let ids = try NDArray([Int32(next)], [1, 1])
                let out = try await executor.step([inputName: ids], session: sessionID, replacing: false, budget: budget)
                currentLogits = try extractLastRow(out.tensor(logitsName))
                cachedTokens.append(next)
                lastLogits = currentLogits
            }
        }
        return proposals
    }
}
