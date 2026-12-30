import Foundation
import Metal

/// Minimal causal MoE Transformer configuration backed by `TensorProgram`,
/// `StreamCompiler`, and lossless grouped `MetalExperts` on `sequence/moe/metal`.
public struct CausalMoELanguageModel: Sendable {
    public let program: TensorProgram
    public let schema: GraphStateSchema
    public let embeddings: Matrix   // [vocabSize, modelWidth]
    public let lmHead: Matrix       // [vocabSize, modelWidth]
    public let vocabSize: Int
    public let modelWidth: Int
    public let layers: Int
    public let expertCount: Int
    public let topK: Int
    public let context: Int
    public let stopTokens: Set<Int>

    public init(
        program: TensorProgram,
        embeddings: Matrix,
        lmHead: Matrix,
        layers: Int,
        expertCount: Int,
        topK: Int,
        context: Int,
        stopTokens: Set<Int> = []
    ) throws {
        guard let schema = program.stateSchema, schema.cacheCount == layers else {
            throw AdaptiveError("causal MoE program must have one KV cache slot per layer")
        }
        try require(
            embeddings.columns == program.inputWidth && lmHead.columns == program.inputWidth
                && embeddings.rows == lmHead.rows && embeddings.rows > 0 && context > 0
                && layers > 0 && expertCount > 0 && topK > 0 && topK <= expertCount,
            "invalid causal MoE language model dimensions")
        self.program = program
        self.schema = schema
        self.embeddings = embeddings
        self.lmHead = lmHead
        self.vocabSize = embeddings.rows
        self.modelWidth = program.inputWidth
        self.layers = layers
        self.expertCount = expertCount
        self.topK = topK
        self.context = context
        self.stopTokens = stopTokens
    }

    /// Builds a deterministic synthetic causal MoE Transformer (`L` layers of
    /// `[causal attention + residual + sparse MoE + residual]`) for lossless SD
    /// parity verification and M4 benchmarking without downloading weights.
    public static func makeSynthetic(
        layers: Int,
        modelWidth: Int,
        expertHidden: Int,
        expertCount: Int,
        topK: Int,
        heads: Int,
        kvHeads: Int,
        vocabSize: Int,
        context: Int,
        stopTokens: Set<Int> = [],
        coactivationPool: Int? = nil,
        seed: UInt64 = 42
    ) throws -> CausalMoELanguageModel {
        try require(modelWidth.isMultiple(of: heads) && heads.isMultiple(of: kvHeads), "invalid attention heads")
        let headWidth = modelWidth / heads
        let attention = try Attention(heads: heads, kvHeads: kvHeads, width: headWidth)

        var state = seed &* 6364136223846793005 &+ 1442695040888963407
        func randMatrix(_ rows: Int, _ cols: Int, scale: Float) throws -> Matrix {
            var vals = [Float]()
            vals.reserveCapacity(rows * cols)
            for _ in 0..<(rows * cols) {
                state = state &* 6364136223846793005 &+ 1442695040888963407
                let u = Float(Int64(bitPattern: (state >> 40)) - (1 << 23)) / Float(1 << 23)
                vals.append(u * scale)
            }
            return try Matrix(rows: rows, columns: cols, vals)
        }

        // Embedding matrix; when `coactivationPool` is set, bias router + embeddings
        // so consecutive tokens concentrate onto `coactivationPool` active experts
        // (high coactivation) or spread across all `expertCount` (low coactivation).
        var emb = try randMatrix(vocabSize, modelWidth, scale: 0.35)
        if let pool = coactivationPool, pool > 0 && pool < expertCount {
            var eVals = emb.elements
            for tok in 0..<vocabSize {
                for c in 0..<min(pool, modelWidth) {
                    eVals[tok * modelWidth + c] = 0.0
                }
                let hot = tok % pool
                eVals[tok * modelWidth + (hot % modelWidth)] = 2.0
            }
            emb = try Matrix(rows: vocabSize, columns: modelWidth, eVals)
        }
        let lmHead = try randMatrix(vocabSize, modelWidth, scale: 0.25)

        var weights = [String: Matrix]()
        var steps = [TensorProgram.Step]()
        var current = "input"
        let weightScale: Float = 0.12 / sqrtf(Float(max(1, modelWidth / 64)))

        for l in 0..<layers {
            let attnOut = "l\(l)_attn"
            let res1 = "l\(l)_res1"
            let kProj = "l\(l)_wk"
            let vProj = "l\(l)_wv"
            let kOut = "l\(l)_k"
            let vOut = "l\(l)_v"
            weights[kProj] = try randMatrix(attention.kvWidth, modelWidth, scale: weightScale)
            weights[vProj] = try randMatrix(attention.kvWidth, modelWidth, scale: weightScale)
            steps.append(.init(kOut, .projection(kProj), inputs: [current]))
            steps.append(.init(vOut, .projection(vProj), inputs: [current]))
            steps.append(.init(attnOut, .attention(attention, causal: true), inputs: [current, kOut, vOut]))
            steps.append(.init(res1, .add, inputs: [current, attnOut]))

            let rName = "l\(l)_router"
            if let pool = coactivationPool, pool > 0 && pool < expertCount {
                var rVals = try randMatrix(expertCount, modelWidth, scale: 0.1).elements
                for e in 0..<pool {
                    rVals[e * modelWidth + (e % modelWidth)] += 3.0
                }
                weights[rName] = try Matrix(rows: expertCount, columns: modelWidth, rVals)
            } else {
                weights[rName] = try randMatrix(expertCount, modelWidth, scale: 0.4)
            }

            var routed = [MixtureOfExperts.Expert]()
            routed.reserveCapacity(expertCount)
            for e in 0..<expertCount {
                let u = "l\(l)_e\(e)_u"
                let g = "l\(l)_e\(e)_g"
                let d = "l\(l)_e\(e)_d"
                weights[u] = try randMatrix(expertHidden, modelWidth, scale: weightScale)
                weights[g] = try randMatrix(expertHidden, modelWidth, scale: weightScale)
                weights[d] = try randMatrix(modelWidth, expertHidden, scale: weightScale)
                routed.append(.init(up: u, gate: g, down: d, activation: .silu))
            }
            let moe = MixtureOfExperts(router: rName, topK: topK, routed: routed)
            let moeOut = "l\(l)_moe"
            let res2 = "l\(l)_out"
            steps.append(.init(moeOut, .mixture(moe), inputs: [res1]))
            steps.append(.init(res2, .add, inputs: [res1, moeOut]))
            current = res2
        }

        let program = try TensorProgram(
            input: "input", inputWidth: modelWidth, steps: steps, weights: weights, output: current)
        return try CausalMoELanguageModel(
            program: program, embeddings: emb, lmHead: lmHead,
            layers: layers, expertCount: expertCount, topK: topK, context: context,
            stopTokens: stopTokens)
    }

    func embed(_ tokens: [Int]) throws -> Matrix {
        let d = modelWidth
        var out = [Float]()
        out.reserveCapacity(tokens.count * d)
        for tok in tokens {
            try require((0..<vocabSize).contains(tok), "token id out of range")
            let start = tok * d
            out.append(contentsOf: embeddings.elements[start..<(start + d)])
        }
        return try Matrix(rows: tokens.count, columns: d, out)
    }
}

/// Stateful KV-cached speculative target verifier wrapping a causal MoE
/// `TensorProgram` executed through `StreamCompiler` + `StreamState` on either
/// `sequence/moe/metal` (lossless grouped `MetalExperts` + Metal private KV)
/// or `host` (CPU reference).
public actor StatefulMoETarget: SpeculativeTargetModel {
    public nonisolated let backend: Backend
    public nonisolated let stopTokens: Set<Int>
    public let route: String
    public let model: CausalMoELanguageModel

    private let compiler: StreamCompiler
    private let metal: MetalExecutor?
    private var activeState: StreamState?
    private var cachedTokens = [Int]()

    public private(set) var totalTokensComputed = 0
    public private(set) var rollbackCount = 0
    public private(set) var totalUniqueExperts = 0
    public private(set) var totalSelections = 0
    public private(set) var totalLogicalRoutedWeightBytes = 0

    public init(
        model: CausalMoELanguageModel,
        metal: MetalExecutor? = nil,
        route: String? = nil,
        budgetBytes: Int = 512 * 1024 * 1024
    ) throws {
        let chosenRoute: String
        let chosenBackend: Backend
        if let route {
            chosenRoute = route
            chosenBackend = route.contains("metal") ? .metal : .accelerate
        } else if metal != nil {
            chosenRoute = "sequence/moe/resident-metal"
            chosenBackend = .metal
        } else {
            chosenRoute = "host"
            chosenBackend = .accelerate
        }
        self.model = model
        self.metal = metal
        self.route = chosenRoute
        self.backend = chosenBackend
        self.stopTokens = model.stopTokens
        self.compiler = try StreamCompiler(
            program: model.program,
            schema: model.schema,
            maxRows: model.context,
            budget: try MemoryBudget(bytes: budgetBytes),
            metal: metal,
            allowANE: false,
            chunkLimit: model.context)
    }

    public func reset() {
        activeState = nil
        cachedTokens.removeAll()
    }

    public func resetCounters() {
        totalTokensComputed = 0
        rollbackCount = 0
        totalUniqueExperts = 0
        totalSelections = 0
        totalLogicalRoutedWeightBytes = 0
    }

    private func projectLogits(_ hidden: Matrix, startRow: Int) throws -> [[Float]] {
        let slice = startRow == 0 ? hidden : try hidden.taking(startRow..<hidden.rows)
        let logitsMat = try ProjectionDevice.cpu.project(slice, weights: model.lmHead)
        let vocab = model.vocabSize
        var rows = [[Float]]()
        rows.reserveCapacity(logitsMat.rows)
        for r in 0..<logitsMat.rows {
            let offset = r * vocab
            rows.append(Array(logitsMat.elements[offset..<(offset + vocab)]))
        }
        return rows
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
        try require(!prefix.isEmpty, "empty MoE speculative prefix")
        let full = prefix + draftTokens
        try require(full.count <= model.context, "MoE speculative verification exceeds context limit")

        var lcp = 0
        let commonLimit = min(cachedTokens.count, prefix.count)
        while lcp < commonLimit && cachedTokens[lcp] == prefix[lcp] { lcp += 1 }
        let keep = min(lcp, prefix.count - 1)
        let neededCount = draftTokens.count + 1

        let before: ExpertActivity
        let hidden: Matrix
        let after: ExpertActivity
        do {
            if keep > 0, var state = activeState, state.canRollback(to: keep) {
                before = state.traffic.experts ?? ExpertActivity()
                if keep < cachedTokens.count { rollbackCount += 1 }
                try state.rollback(to: keep)
                let suffix = Array(full[keep...])
                let emb = try model.embed(suffix)
                hidden = try await state.appendBatch(emb)
                after = state.traffic.experts ?? ExpertActivity()
                activeState = state
                totalTokensComputed += suffix.count
            } else {
                let expectedSteps = max(0, model.context - full.count)
                let key = RequestClass(
                    StreamCompiler.phase, shape: [full.count, model.modelWidth], expectedSteps: expectedSteps)
                let binding = try await compiler.bind(
                    key, route: route, capacity: model.context, resources: .current(), interface: .closed)
                var state = try binding.makeState()
                before = ExpertActivity()
                let emb = try model.embed(full)
                hidden = try await state.append(emb)
                after = state.traffic.experts ?? ExpertActivity()
                activeState = state
                totalTokensComputed += full.count
            }
            cachedTokens = full
        } catch {
            reset()
            throw error
        }

        let dUnique = max(0, after.uniqueExperts - before.uniqueExperts)
        let dSel = max(0, after.selections - before.selections)
        let dBytes = max(0, after.logicalRoutedWeightBytes - before.logicalRoutedWeightBytes)
        let dLayers = max(0, after.layers - before.layers)
        totalUniqueExperts += dUnique
        totalSelections += dSel
        totalLogicalRoutedWeightBytes += dBytes

        let startRow = hidden.rows - neededCount
        let rows = try projectLogits(hidden, startRow: startRow)
        let telemetry: SpeculativeVerificationTelemetry? = dLayers > 0
            ? SpeculativeVerificationTelemetry(
                uniqueExperts: dUnique,
                selections: dSel,
                logicalRoutedWeightBytes: dBytes,
                expertLayers: dLayers,
                topK: model.topK,
                totalExperts: model.expertCount)
            : nil
        return (rows, telemetry)
    }

    /// Reference single-token autoregressive greedy generation on the exact
    /// same model, route, and `lm_head` (`γ = 0`).
    public func generateGreedyAR(
        prompt: [Int], maximumTokens: Int
    ) async throws -> (tokens: [Int], elapsedMS: Double, uniqueExperts: Int, logicalBytes: Int, layerCalls: Int) {
        try require(!prompt.isEmpty && maximumTokens > 0 && prompt.count + maximumTokens <= model.context, "invalid AR prompt")
        let start = ContinuousClock.now
        let expectedSteps = max(0, model.context - prompt.count)
        let key = RequestClass(
            StreamCompiler.phase, shape: [prompt.count, model.modelWidth], expectedSteps: expectedSteps)
        let binding = try await compiler.bind(
            key, route: route, capacity: model.context, resources: .current(), interface: .closed)
        var state = try binding.makeState()

        var hidden = try await state.append(try model.embed(prompt))
        var emitted = [Int]()
        emitted.reserveCapacity(maximumTokens)

        let beforeDecode = state.traffic.experts ?? ExpertActivity()
        while emitted.count < maximumTokens {
            let logits = try projectLogits(hidden, startRow: hidden.rows - 1)[0]
            let next = Self.argmax(logits)
            emitted.append(next)
            if stopTokens.contains(next) || emitted.count == maximumTokens { break }
            hidden = try await state.append(try model.embed([next]))
        }
        let afterDecode = state.traffic.experts ?? ExpertActivity()
        return (
            tokens: emitted,
            elapsedMS: milliseconds(.now - start),
            uniqueExperts: max(0, afterDecode.uniqueExperts - beforeDecode.uniqueExperts),
            logicalBytes: max(0, afterDecode.logicalRoutedWeightBytes - beforeDecode.logicalRoutedWeightBytes),
            layerCalls: max(0, afterDecode.layers - beforeDecode.layers))
    }
}
