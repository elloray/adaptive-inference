import Foundation

public struct Prompt: Sendable {
    public let tokens: [Int]
    public let maximum: Int
    public let sampling: SamplingConfig
    public init(_ tokens: [Int], maximum: Int, sampling: SamplingConfig = .greedy) {
        self.tokens = tokens
        self.maximum = maximum
        self.sampling = sampling
    }
}

public struct Generation: Sendable {
    public let tokens: [Int]
    public let text: String
    public let prefillMS: Double
    public let decodeMS: [Double]
    public let residency: TensorResidency?
    public let transfers: [ContinuationDecision]
    public let continuation: ContinuationDecision?
    public let routingMS: Double
}

public struct TextWorkload: Workload {
    private enum Execution: Sendable {
        case stream(String)
        case fused(ProjectionDevice, KVStoragePrecision)
        case gpuHead(MetalExecutor, KVStoragePrecision, quantized4Bit: Bool)
        case full
        case exported(TextProgram)
    }
    public let model: DenseDecoder
    public let graph: Dataflow
    public let baseline = "cpu/paged"
    public let identity: PlanIdentity
    public let resident: Set<String>
    public let graphExecutions: [String: GraphExecution]
    private let implementations: [String: Execution]
    private let streaming: StreamCompiler
    private let headCache: PreparationPool<Bool, MetalLanguageHead>?
    private let headEvictionToken: MemoryWarningToken?
    private let budget: MemoryBudget
    private let pageSize = 16
    private let eagerBytesPerRow: Int

    public init(
        _ model: DenseDecoder, metal: MetalExecutor? = nil, programs: [TextProgram] = [],
        budget: MemoryBudget? = nil
    ) throws {
        self.model = model
        graph = try model.dataflow()
        eagerBytesPerRow = try model.body.analyze(rows: 1).peakBytes
        let pool = try budget ?? MemoryBudget(bytes: Resources.current().available / 2)
        self.budget = pool
        let hw = HardwareProfile.current()
        guard let schema = model.body.stateSchema, schema.cacheCount == model.layers else {
            throw AdaptiveError("inconsistent decoder state schema")
        }
        let compiler = try StreamCompiler(
            program: model.body, schema: schema, maxRows: model.context, budget: pool, metal: metal,
            allowANE: hw.neuralEngines > 0)
        streaming = compiler
        var routes = [Route]()
        var execution = [String: Execution]()
        var forms = [String: GraphExecution]()
        func register(_ id: String, _ implementation: Execution, _ device: Backend, _ variant: String) throws {
            try require(execution[id] == nil, "duplicate language program")
            routes.append(Route(id, stages: [
                .init("prefill", on: device, variant: variant), .init("decode", on: device, variant: variant),
            ]))
            execution[id] = implementation
            forms[id] = .whole
        }
        try register(baseline, .stream("host"), .accelerate, "paged")
        try register("cpu/full", .full, .accelerate, "recompute")
        try register("cpu/fused", .fused(.cpu, .float32), .accelerate, "fused")
        if let metal {
            _ = try graph.projectionCuts(using: .metal)
            try register("mps/paged", .fused(.gpu(metal), .float32), .metal, "projection")
            forms["mps/paged"] = .mixed
        }
        for item in programs {
            let name =
                "coreai/\(item.program.preference.rawValue)/\(item.prompt)/\(item.capacity)/\(item.half ? "f16" : "f32")"
            try register(name, .exported(item), .coreAI(item.program.preference), item.identity)
        }
        resident = Set(execution.keys)
        // Mobile-optimized FP16 KV and GPU-resident device-argmax head routes
        // are prepared on demand and qualified through normal screening/calibration.
        try register("cpu/f16-kv", .fused(.cpu, .float16), .accelerate, "fused-f16-kv")
        if let metal {
            let cache = try PreparationPool<Bool, MetalLanguageHead>(capacity: 2)
            headCache = cache
            headEvictionToken = MemoryWarningToken {
                Task(priority: .utility) { _ = await cache.evictUnpinned() }
            }
            try register("gpu/f16-kv", .gpuHead(metal, .float16, quantized4Bit: false), .metal, "gpu-head-f16-kv")
            forms["gpu/f16-kv"] = .mixed
            try register("gpu/q4-head", .gpuHead(metal, .float16, quantized4Bit: true), .metal, "gpu-head-q4-f16-kv")
            forms["gpu/q4-head"] = .mixed
        } else {
            headCache = nil
            headEvictionToken = nil
        }
        func withHead(_ stages: [Route.Stage]) -> [Route.Stage] {
            [Route.Stage("embedding", on: .accelerate)] + Array(stages.dropFirst())
                + [Route.Stage("last_norm", on: .accelerate), Route.Stage("logits", on: .accelerate)]
        }
        for route in compiler.routes where route.id != StreamCompiler.recompute {
            routes.append(Route(
                route.id, stages: withHead(route.stages), additionalBytes: route.additionalBytes,
                decodeStages: route.decodeStages.map(withHead), pairedControl: route.pairedControl))
            execution[route.id] = .stream(route.id)
            // Token embedding and the last-row vocabulary head are on CPU.
            forms[route.id] = .mixed
        }
        implementations = execution
        graphExecutions = forms
        identity = try PlanIdentity(model: model.identity, revision: "dense-text-v3", routes: routes, hardware: hw)
    }

    public func classify(_ input: Prompt) throws -> RequestClass {
        try require(
            !input.tokens.isEmpty && input.maximum > 0 && input.tokens.count <= model.context
                && input.maximum - 1 <= model.context - input.tokens.count
                && input.tokens.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt or generation length")
        return RequestClass("generation", shape: [input.tokens.count], expectedSteps: input.maximum - 1)
    }

    private func streamKey(_ request: RequestClass) -> RequestClass? {
        guard request.phase == "generation", request.shape.count == 1 else { return nil }
        let key = RequestClass(
            StreamCompiler.phase, shape: [request.shape[0], model.width], expectedSteps: request.expectedSteps)
        return streaming.accepts(key) ? key : nil
    }

    public func available(for request: RequestClass) async -> Set<String> {
        guard let key = streamKey(request) else { return [] }
        return Set(implementations.keys.filter { id in
            switch implementations[id] {
            case .stream(let path): return streaming.placements[path]?.accepts(key) == true
            case .exported(let graph):
                return request.shape == [graph.prompt] && request.expectedSteps <= graph.capacity - graph.prompt
            default: return true
            }
        })
    }

    public func residentRoutes(for request: RequestClass) async -> Set<String> {
        guard let key = streamKey(request) else { return [] }
        let warm = await streaming.resident(key)
        var ready = resident.union(warm.intersection(implementations.keys))
        ready.insert("cpu/f16-kv")
        if let headCache {
            if await headCache.ready(false) { ready.insert("gpu/f16-kv") }
            if await headCache.ready(true) { ready.insert("gpu/q4-head") }
        }
        return ready
    }

    private struct Prepared: Sendable {
        let backend: Execution
        let binding: StreamBinding?
        let gpuHead: MetalLanguageHead?
        let setupMS: Double
    }

    /// The eager controls do not tile their row activations. Bound their
    /// working set independently of KV so a cheap streaming plan cannot
    /// accidentally authorize an oversized full-prefix reference.
    private func checkEager(rows: Int, available: Int, fused: Bool) throws {
        guard rows > 0, eagerBytesPerRow <= available / rows / 2 else {
            throw AdmissionFailure.insufficientMemory
        }
        // Include the temporary transposes for a [rows, width] projection.
        let remaining = available - 2 * eagerBytesPerRow * rows
        if fused {
            let outputs = model.attention.queryWidth + 2 * model.attention.kvWidth
            guard outputs <= remaining / 4 / (model.width + rows) else {
                throw AdmissionFailure.insufficientMemory
            }
        } else {
            let tile = min(128, rows)
            let keys = model.windows.reduce(0) { max($0, min(rows, $1 ?? rows)) }
            guard keys <= min(remaining / 4, Attention.Strategy().maxScoreElements) / tile else {
                throw AdmissionFailure.insufficientMemory
            }
        }
    }

    private func prepare(_ request: RequestClass, route: String, resources: Resources) async throws -> Prepared {
        guard let implementation = implementations[route], let key = streamKey(request) else {
            throw AdmissionFailure.unavailable
        }
        let capacity = key.shape[0] + key.expectedSteps
        let headBytes = try product([model.vocabSize, MemoryLayout<Float>.stride])
        guard headBytes <= resources.available else { throw AdmissionFailure.insufficientMemory }
        let available = resources.available - headBytes
        let bytes: Int
        switch implementation {
        case .stream(let id):
            let binding = try await streaming.bind(
                key, route: id, capacity: capacity, resources: resources, interface: .lastRow,
                outputScratch: headBytes)
            return Prepared(backend: implementation, binding: binding, gpuHead: nil, setupMS: binding.setupMS)
        case .fused(_, let precision):
            let pages = model.windows.reduce(0) { n, window in
                n + (min(window ?? capacity, capacity) - 1) / pageSize + 1
            }
            let planeBytes = try precision.bytesPerPlane(
                rows: try product([pages, pageSize]), kvWidth: model.attention.kvWidth,
                kvHeads: model.attention.kvHeads)
            bytes = try product([planeBytes, 2])
            guard bytes <= available else { throw AdmissionFailure.insufficientMemory }
            try checkEager(rows: key.shape[0], available: available - bytes, fused: true)
        case .gpuHead(let metal, let precision, let quantized4Bit):
            guard let headCache else { throw AdmissionFailure.unavailable }
            let pages = model.windows.reduce(0) { n, window in
                n + (min(window ?? capacity, capacity) - 1) / pageSize + 1
            }
            let planeBytes = try precision.bytesPerPlane(
                rows: try product([pages, pageSize]), kvWidth: model.attention.kvWidth,
                kvHeads: model.attention.kvHeads)
            bytes = try product([planeBytes, 2])
            let alreadyResident = await headCache.ready(quantized4Bit)
            let headWeightBytes = alreadyResident ? 0 : try model.estimatedGPUHeadBytes(
                quantized4Bit: quantized4Bit, maxBufferLength: metal.device.maxBufferLength)
            guard bytes <= budget.remaining, headWeightBytes <= available, bytes <= available - headWeightBytes else {
                throw AdmissionFailure.insufficientMemory
            }
            try checkEager(rows: key.shape[0], available: available - bytes - headWeightBytes, fused: true)
            let start = ContinuousClock.now
            let decoder = model
            let gpuHead = try await headCache.withValue(quantized4Bit) {
                try decoder.makeGPUHead(on: metal, quantized4Bit: quantized4Bit)
            } use: { head, _ in head }
            let setupMS = milliseconds(.now - start)
            return Prepared(backend: implementation, binding: nil, gpuHead: gpuHead, setupMS: setupMS)
        case .full:
            try checkEager(rows: capacity, available: available, fused: false)
            bytes = 0
        case .exported(let graph):
            guard graph.prompt == key.shape[0], graph.capacity >= capacity else { throw AdmissionFailure.unavailable }
            bytes = graph.stateBytes
        }
        if bytes > budget.remaining || bytes > available { throw AdmissionFailure.insufficientMemory }
        return Prepared(backend: implementation, binding: nil, gpuHead: nil, setupMS: 0)
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        _ = try await prepare(request, route: route, resources: resources)
    }

    public func bind(_ request: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<Prompt, Generation>
    {
        let prepared = try await prepare(request, route: route, resources: resources)
        return BoundRoute(adaptiveSetupMS: prepared.setupMS) { input, policy in
            guard try self.classify(input) == request else { throw AdaptiveError("wrong generation class") }
            let result = try await self.generate(input, prepared, compareLogits: false, policy: policy)
            return (result, result.residency)
        }
    }

    public func variableWork(_ output: Generation) -> VariableWork? {
        VariableWork(units: output.decodeMS.count, elapsedMS: output.decodeMS.reduce(0, +))
    }

    public func execute(_ input: Prompt, route: String) async throws -> Generation {
        let bound = try await bind(classify(input), route: route, resources: .current())
        return try await bound.run(input)
    }

    /// Check logits against an independent full-prefix evaluation before the
    /// usual exact-token gate. Never replay a user's normal generation here.
    func screen(_ inputs: [Prompt]) async throws -> [String: String] {
        guard let first = inputs.first else { throw AdaptiveError("missing text calibration examples") }
        let key = try classify(first)
        for input in inputs {
            guard try classify(input) == key else { throw AdaptiveError("mixed text calibration shapes") }
        }
        // Logit qualification always uses the eager full-prefix control.
        _ = try await prepare(key, route: "cpu/full", resources: .current())
        var issues = [String: String]()
        let candidates = await available(for: key)
        for id in candidates.sorted() where id != "cpu/full" {
            do {
                let bound = try await prepare(key, route: id, resources: .current())
                for input in inputs { _ = try await generate(input, bound, compareLogits: true) }
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                if id == baseline { throw error }
                issues[id] = String(describing: error)
            }
        }
        return issues
    }

    private func generate(
        _ input: Prompt, _ prepared: Prepared, compareLogits: Bool, probeFullHorizon: Bool = false,
        policy: OpenRouting? = nil
    ) async throws -> Generation {
        let start = ContinuousClock.now
        let cached: TextSession?, exported: TextProgramSession?, lease: MemoryBudget.Reservation?
        var stream: StreamState?
        var logits: Matrix?
        var gpuToken: Int?
        var context = input.tokens
        switch prepared.backend {
        case .stream:
            guard let binding = prepared.binding else { throw AdaptiveError("missing streaming text program") }
            var state = try binding.makeState()
            let hidden = try await state.prefillLast { [model, tokens = input.tokens] range in
                try model.embed(Array(tokens[range]))
            }
            logits = try model.logits(hidden)
            stream = state
            cached = nil
            exported = nil
            lease = nil
        case .fused(let device, let precision):
            let session = try model.session(
                device: device, pageSize: pageSize, fused: true, budget: budget, precision: precision)
            cached = session
            exported = nil
            lease = nil
            logits = try await session.prefill(context)
        case .gpuHead(let metal, let precision, _):
            guard let gpuHead = prepared.gpuHead else { throw AdaptiveError("missing GPU language head") }
            let session = try model.session(
                device: .gpu(metal), pageSize: pageSize, fused: true, budget: budget, precision: precision)
            cached = session
            exported = nil
            lease = nil
            let hidden = try await session.prefillHidden(context)
            gpuToken = try await gpuHead.nextToken(from: hidden).token
            if compareLogits {
                logits = try model.logits(hidden, device: .gpu(metal))
            }
        case .full:
            cached = nil
            exported = nil
            lease = nil
            logits = try model.step(context, at: 0, pages: nil, on: .cpu, fused: false)
        case .exported(let graph):
            lease = try budget.reserve(graph.stateBytes)
            let session = graph.session()
            exported = session
            cached = nil
            logits = try await session.prefill(context)
        }
        defer { withExtendedLifetime(lease) {} }
        let first = milliseconds(.now - start)
        var progress = OpenProgress()
        var routingMS = 0.0
        let liveKey: OpenRouting.Key?
        if policy != nil, let state = stream, state.binding.placement.route.id == "host",
            KVTransfer.supports(streaming.schema), input.maximum > 1 {
            liveKey = OpenRouting.Key(
                request: RequestClass(StreamCompiler.openPhase, shape: [input.tokens.count, model.width]),
                limit: state.capacity)
        } else {
            liveKey = nil
        }
        var output = [Int](), times = [Double]()
        for i in 0..<input.maximum {
            try Task.checkCancellation()
            let referenceToken: Int?
            if compareLogits {
                guard let currentLogits = logits else { throw AdaptiveError("missing logits for comparison") }
                let reference = try model.step(context, at: 0, pages: nil, on: .cpu, fused: false)
                let error = try currentLogits.relativeError(to: reference)
                try require(error < 0.005, "text step \(i) relative L2 \(error) exceeded the threshold")
                referenceToken = reference.elements.indices.max { reference.elements[$0] < reference.elements[$1] }
                if let gpuToken, gpuToken != referenceToken {
                    throw AdaptiveError("GPU language head argmax token disagrees with reference")
                }
            } else {
                referenceToken = nil
            }
            let token: Int
            if let direct = gpuToken {
                token = direct
            } else if let currentLogits = logits,
                let best = currentLogits.elements.indices.max(by: { currentLogits.elements[$0] < currentLogits.elements[$1] })
            {
                token = best
            } else {
                throw AdaptiveError("no logits")
            }
            output.append(token)
            if probeFullHorizon && referenceToken != token {
                throw AdaptiveError("generated greedy token disagrees with host")
            }
            if (!probeFullHorizon && model.stopTokens.contains(token)) || i + 1 == input.maximum { break }
            let tick = ContinuousClock.now
            if compareLogits { context.append(token) }
            if var state = stream {
                if let policy, let liveKey, !progress.stopped, progress.moves < 2, i >= progress.nextCheck {
                    let check = ContinuousClock.now
                    (state, progress) = try await policy.reconsider(liveKey, model: self, state: state, progress: progress)
                    routingMS += milliseconds(.now - check)
                }
                let row = try model.embed([token])
                let before = ContinuousClock.now
                do {
                    let hidden = try await state.append(row)
                    if liveKey != nil { progress.completed(ms: milliseconds(.now - before)) }
                    logits = try model.logits(hidden)
                    stream = state
                } catch {
                    if progress.moves > 0, let liveKey, !(error is CancellationError) {
                        await policy?.decline(liveKey)
                    }
                    throw error
                }
            } else if let cached, case .gpuHead(let metal, _, _) = prepared.backend, let gpuHead = prepared.gpuHead {
                let hidden = try await cached.decodeHidden(token)
                gpuToken = try await gpuHead.nextToken(from: hidden).token
                if compareLogits {
                    logits = try model.logits(hidden, device: .gpu(metal))
                }
            } else if let cached {
                logits = try await cached.decode(token)
            } else if let exported {
                logits = try await exported.decode(token)
            } else {
                if !compareLogits { context.append(token) }
                logits = try model.step(context, at: 0, pages: nil, on: .cpu, fused: false)
            }
            times.append(milliseconds(.now - tick))
        }
        let text = try model.text(output)
        if let liveKey { await policy?.finish(liveKey, steps: times.count, progress: progress) }
        return Generation(
            tokens: output, text: text, prefillMS: first, decodeMS: times, residency: stream?.traffic,
            transfers: progress.transfers, continuation: progress.last, routingMS: routingMS)
    }
}

extension TextWorkload: ColdStartSource {
    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot {
        guard let key = streamKey(request) else { throw AdmissionFailure.unavailable }
        var snapshot = try await streaming.forecast(
            key, scope: scope, hardware: identity.hardware, resources: resources,
            baseline: baseline, forms: graphExecutions, vocabulary: model.vocabSize, cached: cached)
        // Pre-exported decoders expose a fixed feedback tensor. Their
        // opaque internals cannot be priced like a generated body.
        for id in implementations.keys.sorted() {
            guard case .exported(let graph)? = implementations[id],
                graph.prompt == key.shape[0], graph.capacity - graph.prompt >= key.expectedSteps,
                graph.stateBytes <= budget.remaining,
                let bill = try? graph.boundaryEstimate(route: id, steps: key.expectedSteps),
                let candidate = bill.price(
                    hardware: identity.hardware, resources: resources, warm: true, residentBlocks: [], uses: 1)
            else { continue }
            snapshot.alternatives.append(candidate)
        }
        return snapshot
    }

    /// Synthetic vocabulary indices only. Even a generated stop token is
    /// fed back during qualification so later positions cannot go unchecked.
    func checkColdRoute(_ id: String, for request: RequestClass, resources: Resources) async throws {
        guard let key = streamKey(request), case .stream? = implementations[id],
            key.expectedSteps <= 128, key.shape[0] + key.expectedSteps <= 65_536
        else { throw AdmissionFailure.unavailable }
        let length = key.shape[0] + key.expectedSteps
        let head = try product([model.vocabSize, 8])
        let limit = min(128 << 20, resources.available / 3)
        guard head <= limit else { throw AdmissionFailure.insufficientMemory }
        try checkEager(rows: length, available: limit - head, fused: false)
        let candidate = try await prepare(request, route: id, resources: resources)
        for pass in 0..<2 {
            try Task.checkCancellation()
            var generator: UInt64 = pass == 0 ? 45_017 : 389_219
            let tokens = (0..<key.shape[0]).map { _ in
                generator = generator &* 6_364_136_223_846_793_005 &+ 1
                return Int((generator >> 32) % UInt64(model.vocabSize))
            }
            let prompt = Prompt(tokens, maximum: key.expectedSteps + 1)
            _ = try await generate(prompt, candidate, compareLogits: true, probeFullHorizon: true)
        }
    }
}

extension TextWorkload: TransitionModel {
    var transitionCompiler: StreamCompiler? { streaming }

    func probeTransition(
        _ request: RequestClass, route: String, capacity: Int, resources: Resources
    ) async throws -> TransitionRates {
        let start = ContinuousClock.now
        guard streaming.accepts(request), request.phase == StreamCompiler.openPhase,
            route == streaming.continuationTarget else { throw AdmissionFailure.unavailable }
        let prompt = request.shape[0]
        let rows = prompt + TransitionSamples.steps
        let head = try product([model.vocabSize, 8])
        let limit = min(64 << 20, resources.available / 4)
        guard rows <= capacity, rows <= 8192, head < limit,
            let spec = try? streaming.footprint(
                request, route: route, capacity: capacity, resources: resources, interface: .lastRow, outputScratch: head),
            spec.peak <= resources.available / 3,
            UInt64(spec.peak) <= (identity.hardware.metalWorkingSet ?? 0)
        else { throw AdmissionFailure.insufficientMemory }
        try checkEager(rows: rows, available: limit - head, fused: false)
        let cost = try streaming.program.analyze(rows: rows)
        let macs = cost.multiplyAccumulates.values.reduce(0.0, { $0 + Double($1) })
        guard macs * Double(TransitionSamples.steps + 1) <= 4_294_967_296 else {
            throw AdmissionFailure.unavailable
        }
        let local = try await streaming.bind(
            request, route: "host", capacity: prompt + 3, resources: resources, interface: .lastRow,
            outputScratch: head, continuingTo: capacity)
        _ = try await streaming.bind(
            request, route: route, capacity: capacity, resources: resources, interface: .lastRow, outputScratch: head)
        var samples = TransitionSamples()
        for pass in 0..<2 {
            try Task.checkCancellation()
            var seed: UInt64 = pass == 0 ? 45_017 : 389_219
            let tokens = (0..<prompt).map { _ in
                seed = seed &* 6_364_136_223_846_793_005 &+ 1
                return Int((seed >> 32) % UInt64(model.vocabSize))
            }
            var context = tokens
            var state = try local.makeState()
            let hidden = try await state.prefillLast { [model] range in try model.embed(Array(tokens[range])) }
            func check(_ prediction: Matrix) throws -> Int {
                let logits = try model.logits(prediction)
                let truth = try model.step(context, at: 0, pages: nil, on: .cpu, fused: false)
                func greedy(_ x: Matrix) -> Int? {
                    x.elements.indices.max { x.elements[$0] < x.elements[$1] }
                }
                guard try logits.relativeError(to: truth) < 0.005,
                    let id = greedy(logits), id == greedy(truth) else {
                    throw AdaptiveError("state transfer changed logits or greedy token")
                }
                return id
            }
            var token = try check(hidden)
            try await samples.measure(
                compiler: streaming, initial: state, request: request, route: route, resources: resources,
                inputs: { _ in
                    context.append(token)
                    return try model.embed([token])
                },
                verify: { _, result in token = try check(result) })
        }
        return try samples.rates(
            route: route, schema: streaming.schema, prompt: prompt, capacity: capacity, start: start)
    }
}
