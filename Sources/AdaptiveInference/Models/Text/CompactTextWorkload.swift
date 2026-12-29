import Foundation

/// Mobile-first `Workload` wrapping `CompactDenseDecoder` (zero-FP32-bloat Q4,
/// Q8, or zero-copy `mmap` FP16 weights + single-command-buffer GPU-resident
/// execution + optional Dual-ANE prefill handoff) so `Adaptive.load(model:)`
/// schedules 3B–8B LLMs natively on iPhone 18 Pro+ and iPadOS 27.
public struct CompactTextWorkload: Workload {
    private enum Execution: Sendable {
        case gpuResident(KVStoragePrecision)
        case cpuFallback(KVStoragePrecision)
        case anePrefillGPUDecode(KVStoragePrecision)
    }

    public let model: CompactDenseDecoder
    public let anePrefill: (any ANETextPrefillProvider)?
    public let baseline: String
    public let identity: PlanIdentity
    public let resident: Set<String>
    public let graphExecutions: [String: GraphExecution]
    private let implementations: [String: Execution]
    private let budget: MemoryBudget
    private let phaseRouter = HeterogeneousPhaseRouter()

    public init(
        _ model: CompactDenseDecoder,
        anePrefill: (any ANETextPrefillProvider)? = nil,
        budget: MemoryBudget? = nil
    ) throws {
        self.model = model
        self.anePrefill = anePrefill
        self.budget = try budget ?? MemoryBudget(bytes: Resources.current().available / 2)
        let hw = HardwareProfile.current()

        var routes = [Route]()
        var execs = [String: Execution]()
        var forms = [String: GraphExecution]()

        func register(_ id: String, _ impl: Execution, prefill: Backend, decode: Backend, variant: String) throws {
            try require(execs[id] == nil, "duplicate compact text route \(id)")
            routes.append(Route(id, stages: [
                .init("prefill", on: prefill, variant: variant),
                .init("decode", on: decode, variant: variant),
            ]))
            execs[id] = impl
            forms[id] = prefill == decode ? .whole : .mixed
        }

        let modeTag: String
        switch model.weightMode {
        case .mappedFP16: modeTag = "mapped-f16"
        case .quantizedQ8(let g): modeTag = "q8-g\(g)"
        case .quantizedQ4(let g): modeTag = "q4-g\(g)"
        }

        if model.supportsGPUResidentPipeline {
            self.baseline = "gpu/compact-f16-kv"
            try register(
                "gpu/compact-f16-kv", .gpuResident(.float16),
                prefill: .metal, decode: .metal, variant: "gpu-resident-\(modeTag)-f16kv")
            try register(
                "gpu/compact-i8-kv", .gpuResident(.int8),
                prefill: .metal, decode: .metal, variant: "gpu-resident-\(modeTag)-i8kv")
            try register(
                "cpu/compact-f16-kv", .cpuFallback(.float16),
                prefill: .accelerate, decode: .accelerate, variant: "cpu-paged-\(modeTag)-f16kv")
            if let anePrefill {
                try register(
                    "ane-prefill/gpu-decode", .anePrefillGPUDecode(.float16),
                    prefill: anePrefill.backend, decode: .metal, variant: "ane-prefill-gpu-decode-\(modeTag)")
            }
        } else {
            self.baseline = "cpu/compact-f16-kv"
            try register(
                "cpu/compact-f16-kv", .cpuFallback(.float16),
                prefill: .accelerate, decode: .accelerate, variant: "cpu-paged-\(modeTag)-f16kv")
        }

        self.implementations = execs
        self.graphExecutions = forms
        self.resident = Set(execs.keys)
        self.identity = try PlanIdentity(
            model: model.identity, revision: "compact-text-v1-\(modeTag)", routes: routes, hardware: hw)
    }

    public func classify(_ input: Prompt) throws -> RequestClass {
        try require(
            !input.tokens.isEmpty && input.maximum > 0 && input.tokens.count <= model.context
                && input.maximum - 1 <= model.context - input.tokens.count
                && input.tokens.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid compact prompt or generation length")
        return RequestClass("generation", shape: [input.tokens.count], expectedSteps: input.maximum - 1)
    }

    public func available(for request: RequestClass) async -> Set<String> {
        guard request.phase == "generation", let promptLen = request.shape.first else { return [] }
        return Set(implementations.keys.filter { id in
            if case .anePrefillGPUDecode = implementations[id] {
                return anePrefill?.supports(promptLength: promptLen) == true
            }
            return true
        })
    }

    public func variableWork(_ output: Generation) -> VariableWork? {
        VariableWork(units: output.decodeMS.count, elapsedMS: output.decodeMS.reduce(0, +))
    }

    private func estimatedKVBytes(totalTokens: Int, precision: KVStoragePrecision) throws -> Int {
        let perPlane = try precision.bytesPerPlane(
            rows: totalTokens, kvWidth: model.attention.kvWidth, kvHeads: model.attention.kvHeads)
        return try product([model.layers, 2, perPlane])
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        guard let impl = implementations[route], let promptLen = request.shape.first else {
            throw AdmissionFailure.unavailable
        }
        let totalTokens = min(model.context, promptLen + max(1, request.expectedSteps))
        let kvPrec: KVStoragePrecision
        switch impl {
        case .gpuResident(let p), .cpuFallback(let p), .anePrefillGPUDecode(let p):
            kvPrec = p
        }
        let kvBytes = try estimatedKVBytes(totalTokens: totalTokens, precision: kvPrec)
        guard kvBytes <= budget.remaining, kvBytes <= resources.available else {
            throw AdmissionFailure.insufficientMemory
        }
        if case .anePrefillGPUDecode = impl {
            guard anePrefill?.supports(promptLength: promptLen) == true else {
                throw AdmissionFailure.unavailable
            }
        }
    }

    public func execute(_ input: Prompt, route: String) async throws -> Generation {
        guard let impl = implementations[route] else { throw AdmissionFailure.unavailable }
        let request = try classify(input)
        try await admit(request, route: route, resources: .current())
        switch impl {
        case .gpuResident(let precision):
            return try await model.generate(
                input, sampling: input.sampling, kvPrecision: precision, budget: budget, gpuResident: true)
        case .cpuFallback(let precision):
            return try await model.generate(
                input, sampling: input.sampling, kvPrecision: precision, budget: budget, gpuResident: false)
        case .anePrefillGPUDecode(let precision):
            guard let anePrefill else { throw AdmissionFailure.unavailable }
            let engine = HeterogeneousLLMEngine(
                compact: model, anePrefill: anePrefill, router: HeterogeneousPhaseRouter(minimumANEPromptTokens: 1))
            let het = try await engine.generate(
                input, goal: .energy, kvPrecision: precision, budget: budget)
            return Generation(
                tokens: het.tokens, text: het.text, prefillMS: het.prefillMS, decodeMS: het.decodeMS,
                residency: nil, transfers: [], continuation: nil, routingMS: het.kvHandoffMS)
        }
    }
}

extension CompactTextWorkload: ColdStartSource {
    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot {
        guard request.phase == "generation", let promptLen = request.shape.first else {
            throw AdmissionFailure.unavailable
        }
        let steps: Int
        switch scope {
        case .generation(let predicted): steps = max(0, predicted)
        default: steps = max(0, request.expectedSteps)
        }
        let totalTokens = min(model.context, promptLen + max(1, steps))
        let caps = SiliconCapabilities.current()
        let priors = SiliconPriors.forCapabilities(caps)
        let activeWeightBytes = max(1, model.residentWeightBytes + model.mappedWeightBytes)
        let macsPerToken = model.layers * (
            model.width * (model.attention.queryWidth + 2 * model.attention.kvWidth)
            + model.attention.queryWidth * model.width
            + 3 * model.width * model.intermediateWidth
        ) + model.vocabSize * model.width

        var bills = [ColdCosts.Bill]()
        for (id, impl) in implementations {
            let precision: KVStoragePrecision
            let prefillBackend: Backend
            let decodeBackend: Backend
            let isCPUFallback: Bool
            switch impl {
            case .gpuResident(let p):
                precision = p; prefillBackend = .metal; decodeBackend = .metal; isCPUFallback = false
            case .cpuFallback(let p):
                precision = p; prefillBackend = .accelerate; decodeBackend = .accelerate; isCPUFallback = true
            case .anePrefillGPUDecode(let p):
                guard anePrefill?.supports(promptLength: promptLen) == true else { continue }
                precision = p; prefillBackend = anePrefill?.backend ?? .coreMLNeuralEngine
                decodeBackend = .metal; isCPUFallback = false
            }
            let kvBytes = try estimatedKVBytes(totalTokens: totalTokens, precision: precision)
            let prefillMS = priors.estimateStageMS(
                backend: prefillBackend, macs: macsPerToken * promptLen,
                bytesMoved: activeWeightBytes + kvBytes, precision: .float16)
            let decodeStepMS = priors.estimateStageMS(
                backend: decodeBackend, macs: macsPerToken,
                bytesMoved: activeWeightBytes + kvBytes, precision: .float16)
            let cpuSyncPenalty = isCPUFallback ? Double(model.layers) * 4.0 * priors.gpuDispatchMS : 0.0
            let totalMS = prefillMS + Double(steps) * (decodeStepMS + cpuSyncPenalty)

            var bill = ColdCosts.Bill(
                route: id, execution: prefillBackend == decodeBackend ? .whole : .mixed)
            if isCPUFallback {
                bill.host = totalMS * 1000.0
            } else {
                bill.device = totalMS * 1000.0
                bill.metal = decodeBackend == .metal
                bill.ane = prefillBackend == .coreMLNeuralEngine || prefillBackend == .coreAI(.ane)
            }
            bill.peak = kvBytes + model.residentWeightBytes
            bill.largest = max(kvBytes, 4096)
            bill.submissions = isCPUFallback ? model.layers * 4 * (1 + steps) : (1 + steps)
            bill.switches = prefillBackend == decodeBackend ? 0 : 1
            bill.state = .init(
                owner: decodeBackend, capacity: totalTokens, stateBytes: kvBytes, kvBytes: kvBytes,
                kvReadBytes: Double(kvBytes * max(1, steps)), kvWriteBytes: Double(kvBytes),
                nativeBytes: 0, feedbackBytes: 0, retainedBytes: 0, decodeSteps: steps)
            bills.append(bill)
        }
        let costs = ColdCosts(hardware: identity.hardware, baseline: baseline, bills: bills)
        return ColdSnapshot(costs: costs, resident: resident, blocks: [])
    }

    func checkColdRoute(_ id: String, for request: RequestClass, resources: Resources) async throws {
        try await admit(request, route: id, resources: resources)
    }
}
