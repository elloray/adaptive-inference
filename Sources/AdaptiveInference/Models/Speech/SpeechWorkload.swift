import Foundation

/// Split only at the two program boundaries present in the model. Mutable state
/// is intentionally pinned to a single decoder for the entire transcription.
public struct SpeechRoute: Codable, Hashable, Sendable {
    public let encoder, decoder: Preference
    public let prefill: Prefill

    public init(encoder: Preference, decoder: Preference, prefill: Prefill = .greedy) {
        self.encoder = encoder
        self.decoder = decoder
        self.prefill = prefill
    }

    public var id: String { "\(encoder.rawValue)/\(decoder.rawValue)/\(prefill.rawValue)" }
    public var route: Route {
        Route(
            id,
            stages: [
                .init("features", on: .accelerate),
                .init("encode", on: .coreAI(encoder)),
                .init("prefill", on: .coreAI(decoder), variant: prefill.rawValue),
                .init("decode", on: .coreAI(decoder)),
            ])
    }

    /// Only the vetted speech importer owns the existing reference
    /// decoder. Additional automatic profiles are CPU and GPU, independent
    /// of the encoder. Explicit preference keeps the original fixed menu.
    static func menu(on hardware: HardwareProfile, decoder: Preference?) -> (baseline: Self, routes: [Self]) {
        let first = decoder ?? (hardware.neuralEngines > 0 ? .ane : .system)
        let baseline = Self(encoder: .system, decoder: first)
        if let decoder { return (baseline, candidates(decoder: decoder)) }
        let units = hardware.preferences
        let decoders = [first] + [Preference.gpu, .cpu].filter { units.contains($0) }
        return (baseline, decoders.flatMap { candidates(decoder: $0).filter { units.contains($0.encoder) } })
    }

    public static func candidates(decoder: Preference) -> [Self] {
        Preference.allCases.flatMap { unit in
            Prefill.allCases.map { Self(encoder: unit, decoder: decoder, prefill: $0) }
        }
    }
}

public struct SpeechWorkload: Workload {
    public let identity: PlanIdentity
    public let graph: Dataflow
    public let baseline: String
    public let resident: Set<String>
    public var availableRoutes: Set<String> { Set(routes.keys) }
    private let extra: PreparationPool<Preference, SpeechRunner>?
    private let routes: [String: SpeechRoute]
    private let runner: SpeechRunner
    public var stateBytes: Int { runner.stateBytes }
    public var decoderLoading: ProgramLoading? { runner.decoderLoading }
    public var encoderLoading: [Preference: ProgramLoading] { runner.encoderLoading }
    public var encoderFailures: [Preference: String] { runner.encoderFailures }

    public static func identity(for package: QwenASR, routes: [SpeechRoute]) throws -> PlanIdentity {
        // v1 compared only tokens. It cannot certify the encoder tensors or
        // supply the output-length reference for live latency feedback.
        // v3 includes a different causal submission order. Only its own
        // class-qualified measurements can enable the overlapped route.
        if let primary = routes.first?.decoder, routes.contains(where: { $0.decoder != primary }) {
            let descriptors = routes.map { option -> Route in
                let base = option.encoder == .system && option.decoder == primary && option.prefill == .greedy
                let joint = option.encoder != option.decoder && !base
                let control = Self.samePreference(option)
                return Route(
                    option.id, stages: option.route.stages,
                    additionalBytes: option.decoder == primary ? 0 : package.decoderFileBytes,
                    pairedControl: joint ? control : nil)
            }
            return try PlanIdentity(model: package.identity, revision: "speech-v4", routes: descriptors)
        }
        let revision = routes.contains { $0.prefill == .overlap } ? "speech-v3" : "speech-v2"
        return try PlanIdentity(model: package.identity, revision: revision, routes: routes.map(\.route))
    }

    static func samePreference(_ option: SpeechRoute) -> String {
        SpeechRoute(encoder: option.decoder, decoder: option.decoder, prefill: option.prefill).id
    }

    public init(runner: SpeechRunner, candidates: [SpeechRoute], baseline: SpeechRoute) throws {
        try self.init(runner: runner, candidates: candidates, baseline: baseline, enabled: nil)
    }

    init(runner: SpeechRunner, candidates: [SpeechRoute], baseline: SpeechRoute, enabled: Set<String>?) throws {
        self.identity = try Self.identity(for: runner.package, routes: candidates)
        try require(
            candidates.contains(baseline) && baseline.decoder == runner.decoderPreference
                && candidates.first?.decoder == baseline.decoder,
            "unknown baseline or incompatible state")
        graph = try runner.package.dataflow()
        for candidate in candidates { _ = try candidate.cuts(in: graph) }
        self.baseline = baseline.id
        self.runner = runner
        let loaded = candidates.filter {
            runner.encoderPreferences.contains($0.encoder) && enabled?.contains($0.id) != false
        }
        routes = Dictionary(uniqueKeysWithValues: loaded.map { ($0.id, $0) })
        resident = Set(loaded.filter { $0.decoder == runner.decoderPreference }.map { $0.id })
        extra = try loaded.contains { $0.decoder != runner.decoderPreference }
            ? PreparationPool(capacity: 1) : nil
    }

    public static func shape(_ input: Waveform) -> RequestClass {
        // Only the number of encoder windows enters the key. It is known before
        // inference and is independent of the utterance and its output.
        let frames = max(100, input.samples.count / 160)
        return RequestClass("speech", shape: [(frames + 799) / 800])
    }

    public func classify(_ input: Waveform) throws -> RequestClass {
        try require(input.samples.count <= 480000, "audio exceeds 30 seconds")
        return Self.shape(input)
    }

    /// Compare only the embeddings actually consumed by the decoder. A
    /// small enrollment set may miss an argmax change in a later utterance.
    /// Keep exact token agreement as a second, independent requirement.
    func screenEncoders(_ inputs: [Waveform]) async throws -> [String: String] {
        guard let reference = routes[baseline]?.encoder else {
            throw AdaptiveError("missing reference encoder")
        }
        var failed = [Preference: String]()
        let candidates = runner.encoderPreferences.subtracting([reference]).sorted { $0.rawValue < $1.rawValue }
        for input in inputs {
            try Task.checkCancellation()
            let blocks = try MelBank.shared.blocks(input.samples)
            let truth = try await runner.encode(blocks, on: reference)
            for unit in candidates where failed[unit] == nil {
                do {
                    let actual = try await runner.encode(blocks, on: unit)
                    let error = try Self.relativeError(actual, truth)
                    if !(error < 0.005) { failed[unit] = "encoder relative L2 \(error) >= 0.005" }
                } catch is CancellationError { throw CancellationError() } catch {
                    failed[unit] = "encoder check failed: \(error)"
                }
            }
        }
        var issues = [String: String]()
        for (name, route) in routes { issues[name] = failed[route.encoder] }
        return issues
    }

    static func relativeError(_ actual: [Float16], _ reference: [Float16]) throws -> Double {
        try require(!actual.isEmpty && actual.count == reference.count, "incompatible encoded audio")
        var square = 0.0, residual = 0.0
        for (a, b) in zip(actual, reference) {
            let ref = Double(b), delta = Double(a) - ref
            square += ref * ref
            residual += delta * delta
        }
        let relative = sqrt(residual) / max(1e-12, sqrt(square))
        try require(relative.isFinite, "non-finite encoder error")
        return relative
    }

    public func residentRoutes(for request: RequestClass) async -> Set<String> {
        guard let extra else { return resident }
        var warm = resident
        for unit in Set(routes.values.map({ $0.decoder })) where unit != runner.decoderPreference {
            if await extra.ready(unit) { warm.formUnion(routes.filter { $0.value.decoder == unit }.keys) }
        }
        return warm
    }

    private func ready(_ option: SpeechRoute, resources: Resources) async throws -> SpeechRunner {
        if let budget = runner.stateBudget, stateBytes > budget.remaining {
            throw AdmissionFailure.insufficientMemory
        }
        if option.decoder == runner.decoderPreference { return runner }
        guard let extra, resources.permitsExploration(on: identity.hardware) else {
            throw AdmissionFailure.unavailable
        }
        if let loaded = try await extra.withReady(option.decoder, use: { $0 }) { return loaded }
        // An on-disk weight size is a floor. Reserve headroom for both
        // specialization and runtime buffers before opening another owner.
        guard stateBytes <= resources.available,
            runner.package.decoderFileBytes <= (resources.available - stateBytes) / 2 else {
            throw AdmissionFailure.insufficientMemory
        }
        do {
            return try await extra.withValue(option.decoder) {
                try await SpeechRunner(sharing: self.runner, decoder: option.decoder)
            } use: { value, _ in value }
        } catch is CancellationError { throw CancellationError() }
        catch let failure as AdmissionFailure { throw failure }
        catch {
            let source = error as NSError
            throw AdmissionFailure.specialization(domain: source.domain, code: source.code)
        }
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        _ = try await bind(request, route: route, resources: resources)
    }

    public func bind(_ request: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<Waveform, Transcript>
    {
        guard request.phase == "speech", let option = routes[route] else { throw AdmissionFailure.unavailable }
        let owner = try await ready(option, resources: resources)
        let setup = owner.decoderPreference == runner.decoderPreference ? 0 : owner.decoderLoading?.preparationMS ?? 0
        return BoundRoute(setupMS: setup) { input in
            guard try self.classify(input) == request else { throw AdaptiveError("wrong speech specialization") }
            return try await owner.transcribe(input, encoder: option.encoder, prefill: option.prefill)
        }
    }

    public func variableWork(_ output: Transcript) -> VariableWork? {
        VariableWork(units: output.tokens.count, elapsedMS: output.decodeMS)
    }

    public func execute(_ input: Waveform, route: String) async throws -> Transcript {
        let bound = try await bind(classify(input), route: route, resources: .current())
        return try await bound.run(input)
    }
}

extension SpeechWorkload {
    /// A metered plan can identify a useful warm owner even though its
    /// preparation joules are unknown. Prepare at most one extra preference
    /// at load time, and only on unanimous measured evidence. A latency
    /// plan can amortize the measured setup on repeated requests instead.
    func prepareAlternative(_ plan: Calibration, goal: Goal) async throws {
        guard goal != .performance, extra != nil else { return }
        let live = Resources.current()
        guard live.permitsExploration(on: identity.hardware) else { return }
        var screen = try Scheduler(identity: identity, baseline: baseline, calibration: plan, adaptive: false)
        let allowed = availableRoutes
        var candidate: SpeechRoute?
        for key in plan.matched.keys {
            try Task.checkCancellation()
            guard let decision = try? screen.choose(key, goal: goal, resources: live, resident: allowed, allowed: allowed),
                decision.calibrated, decision.objective == goal, let target = routes[decision.route],
                target.decoder != runner.decoderPreference, candidate == nil || candidate?.decoder == target.decoder
            else { return }
            candidate = target
        }
        guard let candidate else { return }
        do { _ = try await ready(candidate, resources: .current()) }
        catch is CancellationError { throw CancellationError() }
        catch { try Task.checkCancellation() } // The reference remains usable.
    }
}
