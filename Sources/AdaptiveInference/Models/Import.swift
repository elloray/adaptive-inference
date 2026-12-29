import CoreAI
import Foundation

public struct LoadOptions: Sendable {
    public var digest: String?
    public var programIndexDigest: String?
    public var programStore: ProgramStore?
    /// Synthetic data rules for a Core AI asset or a family's reference asset. Overrides adaptive.probes.
    public var programProbes: ProgramProbes?
    /// Select a member when the URL is a supported Core AI export directory.
    public var coreAIComponent: CoreAIComponent?
    public var plan: URL?
    public var plans: PlanDirectory
    public var mode: ExecutionMode
    public var preference: Preference?
    public var budget: Int?
    public var stateBudget: MemoryBudget?
    public var meter: CumulativeEnergyMeter?
    public var learning: LearningPolicy
    public var calibrationPower: Calibrator.Meter?
    public var sharedPower: Calibrator.Meter?
    /// Controls whether the runtime uses desktop-strict power invalidation or
    /// mobile-adaptive thermal/UI/power steering (default `.mobileAdaptive` on iOS 27+).
    public var adaptationPolicy: AdaptationPolicy
    /// Calibration timing window preset (default `.mobileMicroProbe` on iOS 27+).
    public var calibrationPreset: CalibrationPreset
    /// Opens dense LLM packages via zero-FP32-bloat `CompactDenseDecoder` +
    /// single-command-buffer GPU-resident pipeline (`CompactTextWorkload`).
    /// Defaults to `true` on iOS 27+ (iPhone 18 Pro+ / iPad) and `false` on macOS.
    public var preferCompactText: Bool
    /// Weight storage mode when `preferCompactText` is enabled (default `.quantizedQ4()`).
    public var compactWeightMode: CompactWeightMode

    public init(
        digest: String? = nil, programIndexDigest: String? = nil, programStore: ProgramStore? = nil,
        plan: URL? = nil, plans: PlanDirectory = .init(),
        mode: ExecutionMode = .dynamic, preference: Preference? = nil, budget: Int? = nil,
        stateBudget: MemoryBudget? = nil, meter: CumulativeEnergyMeter? = nil,
        learning: LearningPolicy = .bundled, calibrationPower: Calibrator.Meter? = nil,
        sharedPower: Calibrator.Meter? = nil, programProbes: ProgramProbes? = nil,
        coreAIComponent: CoreAIComponent? = nil,
        adaptationPolicy: AdaptationPolicy = .defaultForCurrentPlatform,
        calibrationPreset: CalibrationPreset = .defaultForCurrentPlatform,
        preferCompactText: Bool? = nil,
        compactWeightMode: CompactWeightMode = .quantizedQ4()
    ) {
        self.digest = digest
        self.programIndexDigest = programIndexDigest
        self.programStore = programStore
        self.programProbes = programProbes
        self.coreAIComponent = coreAIComponent
        self.plan = plan
        self.plans = plans
        self.mode = mode
        self.preference = preference
        self.budget = budget
        self.stateBudget = stateBudget
        self.meter = meter
        self.learning = learning
        self.calibrationPower = calibrationPower
        self.sharedPower = sharedPower
        self.adaptationPolicy = adaptationPolicy
        self.calibrationPreset = calibrationPreset
        #if os(iOS)
        self.preferCompactText = preferCompactText ?? true
        #else
        self.preferCompactText = preferCompactText ?? false
        #endif
        self.compactWeightMode = compactWeightMode
    }
}

/// A graph can expose one or more named functions. Mutation stays
/// bound to one program instance for the lifetime of a request.
public struct FunctionInput: Sendable {
    public let entry: String
    public let tensors: [String: NDArray]
    func request(ordered names: [String]) throws -> RequestClass {
        var shape = [Int]()
        for name in names {
            let value = try tensors.tensor(name)
            shape.append(value.shape.count + 1)
            shape += value.shape
        }
        return RequestClass("function/" + entry, shape: shape)
    }

    public init(_ entry: String, _ tensors: [String: NDArray]) {
        self.entry = entry
        self.tensors = tensors
    }
}

public struct CoreWorkload: Workload {
    public let identity: PlanIdentity
    public let baseline: String
    let stateBudget: MemoryBudget
    public let resident: Set<String>
    public var availableRoutes: Set<String> { resident }
    public var graphExecutions: [String: GraphExecution] {
        GraphExecution.functions(identity.routes)
    }
    public let summary: ProgramSummary
    public let sequenceContract: SequenceSession.Contract?
    public let programInference: ProgramInference
    let declared: NativeSequence?
    let exploration: ProgramSearch?
    let probeRules: ProgramProbes
    private let handles: [String: Program]
    let composedEntry: String?
    private let paths: [String: GraphPipeline]
    private let certified: [RequestClass: Set<String>]?
    public let loadFailures: [String: String]
    public let loading: [String: ProgramLoading]

    public static func identity(for artifact: Artifact) throws -> PlanIdentity {
        try ProgramTopology(artifact).identity
    }

    public init(
        _ asset: Artifact, preferences: Set<Preference>, optional: Set<Preference> = [],
        store: ProgramStore? = nil
    ) async throws {
        try await self.init(
            asset, topology: ProgramTopology(asset), preferences: preferences, optional: optional,
            store: store, certified: [:])
    }

    // Only the calibrator receives nil. The ordinary entry point loads only
    // qualified paths, and permits each on its own request classes.
    init(
        _ asset: Artifact, topology: ProgramTopology,
        preferences: Set<Preference>, optional: Set<Preference>, store: ProgramStore?,
        certified: [RequestClass: Set<String>]?, stateBudget: MemoryBudget? = nil, explore: Bool = false,
        probeRules: ProgramProbes? = nil
    ) async throws {
        try asset.verify()
        try require(!preferences.isEmpty, "no model preferences")
        summary = asset.summary
        baseline = topology.baseline.rawValue
        self.stateBudget = try stateBudget ?? MemoryBudget(bytes: Resources.current().available / 2)
        identity = topology.identity
        self.certified = certified
        composedEntry = topology.entry
        var programs = [String: Program]()
        var failures = [String: String]()
        var details = [String: ProgramLoading]()
        let pool = try store ?? ProgramStore()
        if explore, let rules = try? ProgramProbes.resolve(asset, override: probeRules) {
            self.probeRules = rules
            exploration = ProgramSearch(asset: asset, store: pool)
        } else {
            self.probeRules = ProgramProbes(inputs: [:])
            exploration = nil
        }
        for unit in preferences.sorted(by: { $0.rawValue < $1.rawValue }) {
            do {
                try asset.summary.checkRecurrent(on: unit)
                let pair = try await pool.open(asset, preference: unit)
                programs[unit.rawValue] = pair.program
                details[unit.rawValue] = pair.loading
            } catch is CancellationError { throw CancellationError() } catch {
                guard optional.contains(unit) else { throw error }
                failures[unit.rawValue] = String(describing: error)
            }
        }
        try require(!programs.isEmpty, "no usable program")
        let reference = programs[topology.baseline.rawValue] ?? (programs.count == 1 ? programs.values.first : nil)
        let inferred = ProgramInference.resolve(asset: asset, topology: topology, reference: reference)
        programInference = inferred.report
        sequenceContract = inferred.contract
        declared = try inferred.contract.map {
            try NativeSequence($0, entries: asset.summary.entries, binding: inferred.binding)
        }
        var paths = [String: GraphPipeline]()
        if let entry = topology.entry {
            let ids = certified.map { Set($0.values.joined()) }
            for path in topology.paths where ids?.contains(path.id) ?? true {
                do {
                    paths[path.id] = try GraphPipeline(
                        entry: entry, route: path, programs: programs, loading: details)
                } catch {
                    failures[path.id] = String(describing: error)
                }
            }
        }
        self.paths = paths
        loadFailures = failures
        loading = details
        handles = programs
        resident = Set(programs.keys).union(paths.keys)
    }

    /// Return the original owner. Only a separate, stateful comparison
    /// can admit another preference for an interactive session.
    func stateOwner() throws -> Program {
        if let program = handles[baseline] { return program }
        guard handles.count == 1, let program = handles.values.first else {
            throw AdaptiveError("ambiguous state owner, select a single Core AI preference")
        }
        return program
    }

    public func classify(_ input: FunctionInput) throws -> RequestClass {
        if let declared, input.entry.hasPrefix(NativeSequence.prefix) { return try declared.classify(input) }
        guard let entry = summary.entries.first(where: { $0.name == input.entry }), entry.states.isEmpty,
            Set(entry.inputs) == Set(input.tensors.keys)
        else {
            throw AdaptiveError("unknown entry, stateful entry or incorrect tensor names")
        }
        // The discovered path has a canonical, name-sorted boundary. Preserve
        // existing calibration keys on unannotated programs.
        let ports = input.entry == composedEntry ? entry.inputs.sorted() : entry.inputs
        return try input.request(ordered: ports)
    }

    private func accepts(_ path: GraphPipeline, id: String, request: RequestClass) -> Bool {
        guard let composedEntry, request.phase == "function/" + composedEntry,
            certified == nil || certified?[request]?.contains(id) == true
        else { return false }
        return path.accepts(request.shape)
    }

    public func available(for request: RequestClass) async -> Set<String> {
        if let declared, request.phase == NativeSequence.phase {
            return Set(handles.compactMap { id, program in
                declared.accepts(request, program: program) ? id : nil
            })
        }
        guard request.phase.hasPrefix("function/") else { return [] }
        let entry = String(request.phase.dropFirst("function/".count))
        guard summary.entries.contains(where: { $0.name == entry && $0.states.isEmpty }) else { return [] }
        return resident.filter { id in
            if let path = paths[id] { return accepts(path, id: id, request: request) }
            return handles[id]?.descriptors[entry]?.stateNames.isEmpty == true
        }
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        if request.phase == NativeSequence.phase {
            guard let declared, let program = handles[route] else { throw AdmissionFailure.unavailable }
            try declared.admit(request, program: program, budget: stateBudget, resources: resources)
        }
    }

    public func bind(_ request: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<FunctionInput, [String: NDArray]>
    {
        if let exploration, !resident.contains(route) {
            guard let target = await exploration.target(route, for: request) else {
                throw AdmissionFailure.unavailable
            }
            return try target.bind(model: self, request: request, resources: resources)
        }
        try await admit(request, route: route, resources: resources)
        if request.phase == NativeSequence.phase {
            guard let declared, let program = handles[route] else { throw AdmissionFailure.unavailable }
            return BoundRoute { input in
                try await declared.execute(input, on: program, budget: self.stateBudget, expected: request)
            }
        }
        return BoundRoute { input in
            guard !input.entry.hasPrefix(NativeSequence.prefix) || self.declared == nil else {
                throw AdaptiveError("expected a single-function request")
            }
            return try await self.execute(input, route: route)
        }
    }

    public func execute(_ input: FunctionInput, route: String) async throws -> [String: NDArray] {
        if let declared, input.entry.hasPrefix(NativeSequence.prefix) {
            guard let program = handles[route] else { throw AdmissionFailure.unavailable }
            let request = try declared.classify(input)
            try declared.admit(request, program: program, budget: stateBudget, resources: .current())
            return try await declared.execute(input, on: program, budget: stateBudget, expected: request)
        }
        if let path = paths[route] {
            guard try accepts(path, id: route, request: classify(input)) else {
                throw AdmissionFailure.unavailable
            }
            return try await path.run(input)
        }
        guard let handle = handles[route] else { throw AdmissionFailure.unavailable }
        return try await handle.run(input.entry, inputs: input.tensors)
    }
}

public enum ModelHandle: Sendable {
    case speech(Engine<SpeechWorkload>)
    case text(Engine<TextWorkload>)
    case compactText(Engine<CompactTextWorkload>)
    case graph(Engine<CoreWorkload>)
    case coreML(Engine<CoreMLWorkload>)
    case family(Engine<FamilyWorkload>)
    case editable(Engine<EditableModel>)
    case encoderDecoder(Engine<EncoderDecoder>)

    public func powerFeedback() async -> PowerFeedback {
        switch self {
        case .graph(let engine): return await engine.powerFeedback()
        case .coreML(let engine): return await engine.powerFeedback()
        case .family(let engine): return await engine.powerFeedback()
        case .editable(let engine): return await engine.powerFeedback()
        case .encoderDecoder(let engine): return await engine.powerFeedback()
        case .text(let engine): return await engine.powerFeedback()
        case .compactText(let engine): return await engine.powerFeedback()
        case .speech(let engine): return await engine.powerFeedback()
        }
    }

    public func transcribe(_ waveform: Waveform, goal: Goal? = nil) async throws -> Inference<Transcript> {
        guard case .speech(let engine) = self else { throw AdaptiveError("this model has no speech input") }
        return try await engine.run(waveform, goal: goal)
    }

    public func generate(_ prompt: Prompt, goal: Goal? = nil) async throws -> Inference<Generation> {
        switch self {
        case .text(let engine): return try await engine.run(prompt, goal: goal)
        case .compactText(let engine): return try await engine.run(prompt, goal: goal)
        default: throw AdaptiveError("this model has no token input")
        }
    }

    /// One-line string generation API — automatically tokenizes `prompt` and
    /// routes through the loaded adaptive engine with optional `SamplingConfig`.
    public func generate(
        _ prompt: String, maxTokens: Int = 128, sampling: SamplingConfig = .greedy,
        goal: Goal? = nil
    ) async throws -> Inference<Generation> {
        switch self {
        case .text(let engine):
            let ids = try engine.model.model.tokenize(prompt)
            return try await engine.run(Prompt(ids, maximum: maxTokens, sampling: sampling), goal: goal)
        case .compactText(let engine):
            let ids = try engine.model.model.tokenize(prompt)
            return try await engine.run(Prompt(ids, maximum: maxTokens, sampling: sampling), goal: goal)
        default:
            throw AdaptiveError("this model has no token input")
        }
    }

    /// Real-time token streaming API (`for try await event in handle.stream("...")`).
    public func stream(
        _ prompt: String, maxTokens: Int = 128, sampling: SamplingConfig = .greedy,
        kvPrecision: KVStoragePrecision = .float16
    ) -> AsyncThrowingStream<TokenEvent, Error> {
        switch self {
        case .compactText(let engine):
            return engine.model.model.stream(
                prompt, maxTokens: maxTokens, sampling: sampling, kvPrecision: kvPrecision)
        case .text(let engine):
            return AsyncThrowingStream { continuation in
                let task = Task {
                    do {
                        let ids = try engine.model.model.tokenize(prompt)
                        let result = try await engine.run(Prompt(ids, maximum: maxTokens))
                        let gen = result.output
                        let decodeTotal = gen.decodeMS.reduce(0, +)
                        let tps = !gen.decodeMS.isEmpty && decodeTotal > 0
                            ? Double(gen.decodeMS.count) / (decodeTotal / 1000.0) : 0.0
                        continuation.yield(TokenEvent(
                            tokenID: gen.tokens.last ?? 0, text: gen.text, step: max(0, gen.tokens.count - 1),
                            elapsedMS: gen.prefillMS + decodeTotal, tokensPerSecond: tps,
                            finishReason: .maxTokens))
                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }
                continuation.onTermination = { _ in task.cancel() }
            }
        default:
            return AsyncThrowingStream { $0.finish(throwing: AdaptiveError("this model has no token input")) }
        }
    }

    /// Opens a stateful multi-turn `ChatSession` reusing persistent GPU KV across turns.
    public func chat(
        systemPrompt: String? = nil,
        template: ChatTemplate = .auto,
        kvPrecision: KVStoragePrecision = .float16
    ) throws -> ChatSession {
        guard case .compactText(let engine) = self else {
            throw AdaptiveError("ChatSession requires a compact text model handle (pass preferCompactText: true)")
        }
        return try engine.model.model.chat(
            systemPrompt: systemPrompt, template: template, kvPrecision: kvPrecision)
    }

    /// Opens an interactive GPU-resident KV-cached session when the handle wraps
    /// a `CompactTextWorkload`.
    public func compactSession(
        precision: KVStoragePrecision = .float16, gpuResident: Bool = true
    ) throws -> CompactTextSession {
        guard case .compactText(let engine) = self else {
            throw AdaptiveError("expected a compact text model handle")
        }
        return try engine.model.model.session(precision: precision, gpuResident: gpuResident)
    }

    public func call(_ function: FunctionInput, goal: Goal? = nil) async throws -> Inference<[String: NDArray]>
    {
        switch self {
        case .graph(let engine): return try await engine.run(function, goal: goal)
        case .coreML(let engine): return try await engine.run(function, goal: goal)
        case .family(let engine): return try await engine.run(function, goal: goal)
        case .editable(let engine): return try await engine.run(function, goal: goal)
        case .encoderDecoder(let engine): return try await engine.run(function, goal: goal)
        default: throw AdaptiveError("expected a graph function")
        }
    }
}

extension Adaptive {
    /// Select a built-in importer by its public contract. External importers can
    /// register arbitrary typed Workloads via the generic overload of load.
    public static func load(
        model directory: URL, goal: Goal = .performance,
        options: LoadOptions = .init()
    ) async throws -> ModelHandle {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let files = FileManager.default
        if options.coreAIComponent == nil, CoreMLWorkload.recognizes(root) {
            return try await openCoreML(root, goal: goal, options: options)
        }
        if let artifact = try Artifact.program(at: root, options: options) {
            let topology = try ProgramTopology(artifact)
            let mode = options.preference.map { ExecutionMode.fixed($0.rawValue) } ?? options.mode
            let store = try options.programStore ?? ProgramStore()
            let setup = try await options.enroll(
                artifact.url, identity: topology.identity, baseline: topology.baseline.rawValue, mode: mode
            ) {
                try await tune(
                    artifact, samples: $0, store: store, power: options.enrollmentPower,
                    stateBudget: options.stateBudget, preset: options.calibrationPreset)
            }
            var certified = setup.plan?.matched.mapValues { Set($0.keys) } ?? [:]
            var units: Set<Preference>
            if case .fixed(let id) = mode {
                if let unit = Preference(rawValue: id) {
                    units = [unit]
                    certified = [:]
                } else {
                    try require(setup.plan?.qualified.contains(id) == true, "unqualified composed route")
                    certified = certified.mapValues { $0.intersection([id]) }
                    units = [topology.baseline]
                }
            } else {
                units = Set(setup.plan?.qualified.compactMap(Preference.init(rawValue:)) ?? [topology.baseline])
            }
            let ids = Set(certified.values.joined())
            for path in topology.paths where ids.contains(path.id) {
                for stage in path.stages {
                    if case .coreAI(let unit) = stage.backend { units.insert(unit) }
                }
            }
            let optional = units.contains(topology.baseline) ? units.subtracting([topology.baseline]) : []
            let explore: Bool
            if case .dynamic = mode, setup.source == .baseline, case .bundled = options.learning {
                explore = true
            } else {
                explore = false
            }
            let model = try await CoreWorkload(
                artifact, topology: topology, preferences: units, optional: optional,
                store: store, certified: certified, stateBudget: options.stateBudget, explore: explore,
                probeRules: options.programProbes)
            return try .graph(
                setup.start(model, goal: goal, mode: mode, options: options, sample: LearningSample.graph))
        }
        if files.fileExists(atPath: root.appending(path: GraphFamily.filename).path) {
            return try await openFamily(root, goal: goal, options: options)
        }
        if EncoderDecoder.recognizes(root) {
            let model = try openPair(root, options: options)
            let setup = try await options.enroll(
                root, identity: model.identity, baseline: model.baseline, mode: options.mode
            ) { try await tune(model, samples: $0, power: options.enrollmentPower, preset: options.calibrationPreset) }
            if case .dynamic = options.mode, let plan = setup.plan {
                try await model.prepareMeteredPair(plan, goal: goal)
            }
            return try .encoderDecoder(
                setup.start(model, goal: goal, mode: options.mode, options: options, sample: LearningSample.graph))
        }
        if EditableModel.format(at: root) != nil {
            let model = try openEditable(root, options: options)
            let setup = try await options.enroll(
                root, identity: model.identity, baseline: model.baseline, mode: options.mode
            ) { try await tune(model, samples: $0, power: options.enrollmentPower, preset: options.calibrationPreset) }
            return try .editable(
                setup.start(
                    model, goal: goal, mode: options.mode, options: options, sample: LearningSample.graph))
        }
        if files.fileExists(atPath: root.appending(path: "echo-model.json").path) {
            let package = try QwenASR(at: root, trustedDigest: options.digest)
            return try await .speech(loadSpeech(package, goal: goal, options: options))
        }
        if files.fileExists(atPath: root.appending(path: "config.json").path) {
            try require(options.preference == nil, "select a registered text route")
            if options.preferCompactText {
                let model = try openCompactText(at: root, options: options)
                let setup = try await options.enroll(
                    root, identity: model.identity, baseline: model.baseline, mode: options.mode
                ) { try await tune(model, samples: $0, power: options.enrollmentPower, preset: options.calibrationPreset) }
                return try .compactText(
                    setup.start(
                        model, goal: goal, mode: options.mode, options: options, sample: LearningSample.text))
            }
            let model = try await openText(at: root, options: options)
            let setup = try await options.enroll(
                root, identity: model.identity, baseline: model.baseline, mode: options.mode
            ) { try await tune(model, samples: $0, power: options.enrollmentPower, preset: options.calibrationPreset) }
            return try .text(
                setup.start(
                    model, goal: goal, mode: options.mode, options: options, sample: LearningSample.text))
        }
        throw AdaptiveError(
            "unknown model package. Expected a registered workload, a supported configuration, .onnx, .safetensors, .aimodel or a Core ML model")
    }

    public static func loadSpeech(_ package: QwenASR, goal: Goal, options: LoadOptions = .init()) async throws
        -> Engine<SpeechWorkload>
    {
        let host = HardwareProfile.current()
        var pin = options.preference
        if case .fixed(let id) = options.mode, pin == nil {
            pin = Preference.allCases.first { unit in SpeechRoute.candidates(decoder: unit).contains { $0.id == id } }
        }
        let (baseline, routes) = SpeechRoute.menu(on: host, decoder: pin)
        let identity = try SpeechWorkload.identity(for: package, routes: routes)
        var preparation = options
        if pin == nil && preparation.programStore == nil {
            preparation.programStore = try ProgramStore(capacity: 1 + host.preferences.count)
        }
        let setup = try await options.enroll(
            package.root, identity: identity, baseline: baseline.id, mode: options.mode
        ) { samples in
            // Retain the reference decoder and immutable encoder handles across setup and load.
            if preparation.programStore == nil {
                preparation.programStore = try ProgramStore(capacity: 1 + host.preferences.count)
            }
            return try await tune(
                package, samples: samples, options: preparation,
                power: options.enrollmentPower)
        }
        let selected: Set<String>
        if case .fixed(let fixed) = options.mode {
            try require(routes.contains { $0.id == fixed }, "unknown speech route or wrong decoder")
            selected = [fixed]
        } else {
            selected = setup.plan?.qualified ?? [baseline.id]
        }
        let units = Set(routes.filter { selected.contains($0.id) }.map(\.encoder))
        let optional = units.contains(.system) ? units.subtracting([.system]) : []
        let runner = try await SpeechRunner(
            package, encoders: units, decoder: baseline.decoder, optional: optional,
            store: preparation.programStore, stateBudget: options.stateBudget)
        let workload = try SpeechWorkload(runner: runner, candidates: routes, baseline: baseline, enabled: selected)
        if case .dynamic = options.mode, let plan = setup.plan {
            try await workload.prepareAlternative(plan, goal: goal)
        }
        return try setup.start(
            workload, goal: goal, mode: options.mode, options: options, sample: LearningSample.speech)
    }
}
