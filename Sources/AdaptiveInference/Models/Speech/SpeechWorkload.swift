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
    public var availableRoutes: Set<String> { resident }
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
        let revision = routes.contains { $0.prefill == .overlap } ? "speech-v3" : "speech-v2"
        return try PlanIdentity(model: package.identity, revision: revision, routes: routes.map(\.route))
    }

    public init(runner: SpeechRunner, candidates: [SpeechRoute], baseline: SpeechRoute) throws {
        self.identity = try Self.identity(for: runner.package, routes: candidates)
        try require(
            candidates.contains(baseline) && candidates.allSatisfy { $0.decoder == runner.decoderPreference },
            "unknown baseline or incompatible state")
        graph = try runner.package.dataflow()
        for candidate in candidates { _ = try candidate.cuts(in: graph) }
        self.baseline = baseline.id
        self.runner = runner
        let loaded = candidates.filter { runner.encoderPreferences.contains($0.encoder) }
        routes = Dictionary(uniqueKeysWithValues: loaded.map { ($0.id, $0) })
        resident = Set(routes.keys)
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

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        if let budget = runner.stateBudget, stateBytes > budget.remaining {
            throw AdmissionFailure.insufficientMemory
        }
    }

    public func variableWork(_ output: Transcript) -> VariableWork? {
        VariableWork(units: output.tokens.count, elapsedMS: output.decodeMS)
    }

    public func execute(_ input: Waveform, route: String) async throws -> Transcript {
        guard let choice = routes[route] else { throw AdaptiveError("speech route unavailable") }
        return try await runner.transcribe(input, encoder: choice.encoder, prefill: choice.prefill)
    }
}
