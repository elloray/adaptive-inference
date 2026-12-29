import Foundation

public extension EncoderDecoder {
    static let filename = "adaptive-encoder-decoder.json"

    static func recognizes(_ root: URL) -> Bool {
        FileManager.default.fileExists(atPath: root.appending(path: filename).path)
    }

    private struct Manifest: Decodable {
        enum Kind: String, Decodable { case prefix, crossAttention }
        let version: Int
        let encoder, decoder: String
        let connection: Kind
        let attention: Attention?
        let residual: Bool?

        func link() throws -> Connection {
            switch connection {
            case .prefix:
                try require(attention == nil && residual == nil, "unexpected prefix attention attributes")
                return .prefix
            case .crossAttention:
                guard let attention else { throw AdaptiveError("missing cross-attention geometry") }
                return .crossAttention(attention, residual: residual ?? false)
            }
        }
    }

    /// The package supplies no executable code, stage winners or device
    /// thresholds. Both members use the normal checked tensor importer.
    init(
        at directory: URL, trustedDigest: String? = nil, budget: Int? = nil,
        stateBudget: MemoryBudget? = nil, metal: MetalExecutor? = (try? MetalExecutor())
    ) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let url = try AssetInventory.checkedURL(root, Self.filename)
        guard let length = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize,
            (1...65_536).contains(length) else { throw AdaptiveError("invalid encoder-decoder manifest size") }
        let reader = try FileHandle(forReadingFrom: url)
        defer { try? reader.close() }
        guard let data = try reader.read(upToCount: length + 1), data.count == length else {
            throw AdaptiveError("changed encoder-decoder manifest")
        }
        let spec = try JSONDecoder().decode(Manifest.self, from: data)
        try require(spec.version == 1, "unsupported encoder-decoder version")
        let link = try spec.link()
        var remaining = budget ?? min(256 << 20, Resources.current().available / 2)
        try require(remaining >= 0, "negative encoder-decoder weight budget")
        func component(_ path: String, state: MemoryBudget?) throws -> EditableModel {
            let item = try AssetInventory.checkedURL(root, path, kind: .program)
            guard EditableModel.format(at: item) != nil else {
                throw AdaptiveError("expected an editable tensor model in both stages")
            }
            let loaded = try EditableModel.readProgram(at: item, trustedDigest: nil, budget: remaining)
            let result = try EditableModel(
                program: loaded.program, digest: loaded.digest, format: loaded.revision,
                stateBudget: state, metal: metal)
            guard result.parameterBytes <= remaining else { throw AdmissionFailure.insufficientMemory }
            remaining -= result.parameterBytes
            return result
        }
        let encoder = try component(spec.encoder, state: nil)
        let decoder = try component(spec.decoder, state: stateBudget)
        try self.init(first: encoder, second: decoder, connection: link, provenance: [Evidence.digest(data)])
        try require(trustedDigest == nil || trustedDigest == identity.model, "untrusted encoder-decoder package")
    }
}

extension Adaptive {
    static func openPair(_ root: URL, options: LoadOptions) throws -> EncoderDecoder {
        try require(
            options.preference == nil && options.programIndexDigest == nil && options.coreAIComponent == nil,
            "choose a registered encoder-decoder route for a tensor pair")
        return try EncoderDecoder(
            at: root, trustedDigest: options.digest, budget: options.budget, stateBudget: options.stateBudget)
    }

    public static func calibrate(
        model: EncoderDecoder, samples: [CalibrationSet<FunctionInput>], power: Calibrator.Meter? = nil,
        preset: CalibrationPreset = .defaultForCurrentPlatform
    ) async throws -> Calibration {
        let closed = try await Calibrator.fit(
            model, sets: samples, preset: preset, power: power, screen: model.screenEncoders,
            equivalent: model.equivalent)
        return try await OpenStreamCalibration.enrich(
            closed, model: model.decoder, sets: samples, power: power, pair: model)
    }

    static func tune(
        _ model: EncoderDecoder, samples: TuningInputs, power: Calibrator.Meter?,
        preset: CalibrationPreset = .defaultForCurrentPlatform
    ) async throws -> Calibration {
        guard case .graph(let sets) = samples else { throw AdaptiveError("expected encoder-decoder graph samples") }
        return try await calibrate(model: model, samples: sets, power: power, preset: preset)
    }
}

extension EncoderDecoder {
    /// An installed plan may have device energy only after preparation.
    /// Prewarm at most one shape and its strongest control, without
    /// executing any inputs. Never impute zero joules to a cold load.
    func prepareMeteredPair(_ plan: Calibration, goal: Goal) async throws {
        guard goal != .performance else { return }
        let live = Resources.current()
        guard live.permitsExploration(on: identity.hardware) else { return }
        let classes = plan.matched.keys
        guard let first = classes.first, classes.allSatisfy({ $0.shape == first.shape }) else { return }
        var screen = try Scheduler(
            identity: identity, baseline: baseline, calibration: plan, adaptive: false, graphExecutions: graphExecutions)
        var warm: (key: RequestClass, winner: String, control: String)?
        for request in classes {
            try Task.checkCancellation()
            if request.phase == Self.openEntry {
                guard request.expectedSteps == 0, let limit = decoder.summary.maxCollectedRows, request.shape.count == 2,
                    screen.continuationFallback(
                        for: request, sourcePhase: Self.entry, maximumSteps: limit - request.shape[1]) == nil
                else { return }
            }
            let allowed = await available(for: request)
            guard allowed.contains(baseline),
                let decision = try? screen.choose(
                    request, goal: goal, resources: live, resident: allowed, allowed: allowed),
                decision.calibrated, decision.objective == goal, decision.route != baseline,
                let control = decision.graph?.whole else { return }
            if let warm {
                guard warm.winner == decision.route, warm.control == control else { return }
                if warm.key.expectedSteps >= request.expectedSteps { continue }
            }
            warm = (request, decision.route, control)
        }
        guard let warm else { return }
        do {
            for id in [warm.control, warm.winner] where id != baseline {
                try Task.checkCancellation()
                if await residentRoutes(for: warm.key).contains(id) { continue }
                let resources = Resources.current()
                guard resources.permitsExploration(on: identity.hardware) else { return }
                _ = try await prepare(warm.key, route: id, resources: resources)
            }
        } catch is CancellationError { throw CancellationError() }
        catch { try Task.checkCancellation() } // Recheck actual residency at dispatch.
    }
}
