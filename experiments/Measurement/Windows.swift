import AdaptiveInference
import Foundation

/// The laboratory is deliberately outside the runtime. Only durations and
/// digests leave the process, never waveforms, transcripts or token sequences.
struct Trial: Codable {
    let arm: String
    let route: String?
    let goal: Goal
    let round: Int
    let clips: [Int]
    let cycles: Int
}

/// Preserve the original study namespace for historical, token-only runs.
/// Only an independent replay of the native calibrator uses its new identity.
struct StudySubject: Workload {
    let inner: SpeechWorkload
    let identity: PlanIdentity
    init(_ native: SpeechWorkload, qualified: Bool = false) throws {
        inner = native
        let value = native.identity
        identity =
            try qualified
            ? value
            : PlanIdentity(
                model: value.model, revision: "speech-v1", routes: value.routes, hardware: value.hardware)
    }
    var baseline: String { inner.baseline }
    var resident: Set<String> { inner.resident }
    var availableRoutes: Set<String> { inner.availableRoutes }
    func variableWork(_ output: Transcript) -> VariableWork? { inner.variableWork(output) }
    func classify(_ input: Waveform) throws -> RequestClass { try inner.classify(input) }
    func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        try await inner.admit(request, route: route, resources: resources)
    }
    func execute(_ input: Waveform, route: String) async throws -> Transcript {
        try await inner.execute(input, route: route)
    }
}

struct Schedule: Decodable {
    let nativeQualification: Bool?
    let includeOverlap: Bool?
    let baseline: String
    let trials: [Trial]
    let plan: String?
    let comparison: String?
    let minimumWarmups: Int
    let minimumWarmMS: Double
}

struct Detail: Codable {
    let clip: Int
    let route: String
    let decision: Decision?
    let request: RequestClass?
    let resources: Resources?
    let schedulerMS: Double?
    let feedbackMS, requestMS, executionMS: Double?
    let elapsedMS: Double
    let featureMS, encoderMS, prefillMS, decodeMS: Double
    let ids: String
    let tokens: Int
    var overlapMS: Double? = nil
    var prefillCalls: Int? = nil
    var sequenceDigest: String? = nil
}

struct Window: Codable {
    let trial: Trial
    let start, end, ms: Double
    let warmup: Int
    let warmMS: Double
    let before, after: Resources
    let warmResults: [Detail]?
    let results: [Detail]
}

struct Batch: Codable {
    let identity: PlanIdentity
    let verificationMS: Double
    let loadMS: Double
    let planDigest, comparisonDigest: String?
    var tracksPlacement: Bool?
    var windows = [Window]()
}

struct Pending {
    let id: Int
    let route: String
    let receipt: Receipt?
    let ms: Double
    let result: Transcript

    var detail: Detail {
        .init(
            clip: id, route: route, decision: receipt?.decision,
            request: receipt?.request, resources: receipt?.resources,
            schedulerMS: receipt?.schedulerMS, feedbackMS: receipt?.feedbackMS, requestMS: receipt?.elapsedMS,
            executionMS: receipt?.executionMS,
            elapsedMS: ms,
            featureMS: result.featureMS, encoderMS: result.encoderMS,
            prefillMS: result.prefillMS, decodeMS: result.decodeMS,
            ids: fingerprint(result.tokens), tokens: result.tokens.count,
            overlapMS: result.overlapMS, prefillCalls: result.prefillCalls,
            sequenceDigest: fingerprint(result.tokens + [result.stopToken]))
    }
}

struct Experiment {
    let inputs: [Clip]
    let runner: SpeechRunner
    let workload: StudySubject
    let routes: [SpeechRoute]
    let plan, comparison: Calibration?

    func measure(_ trial: Trial, schedule: Schedule) async throws -> Window {
        guard !trial.clips.isEmpty, (1...500).contains(trial.cycles),
            trial.clips.allSatisfy({ inputs.indices.contains($0) }),
            schedule.minimumWarmups >= 0, schedule.minimumWarmMS >= 0
        else {
            throw AdaptiveError("invalid experiment schedule")
        }
        let fixed = routes.first { $0.id == trial.route }
        let engine: Engine<StudySubject>?
        switch trial.arm {
        case "reference", "manual", "fit", "challenger":
            guard fixed != nil else { throw AdaptiveError("missing direct route") }
            engine = nil
        case "fixed":
            guard let fixed else { throw AdaptiveError("missing fixed route") }
            engine = try Adaptive.load(model: workload, goal: trial.goal, mode: .fixed(fixed.id))
        case "frozen", "dynamic", "raw":
            guard let plan = trial.arm == "raw" ? comparison : plan else { throw AdaptiveError("missing plan") }
            engine = try Adaptive.load(
                model: workload, goal: trial.goal,
                mode: trial.arm == "frozen" ? .frozen : .dynamic,
                calibration: plan)
        default: throw AdaptiveError("unknown arm")
        }

        func request(_ id: Int) async throws -> Pending {
            let input = inputs[id].waveform
            let start = ContinuousClock.now
            if let engine {
                let item = try await engine.run(input)
                return Pending(
                    id: id, route: item.receipt.decision.route,
                    receipt: item.receipt, ms: milliseconds(.now - start), result: item.output)
            }
            guard let fixed else { throw AdaptiveError("missing reference") }
            let item = try await runner.transcribe(input, encoder: fixed.encoder, prefill: fixed.prefill)
            let elapsed = milliseconds(.now - start)
            return Pending(id: id, route: fixed.id, receipt: nil, ms: elapsed, result: item)
        }

        var preparation = [Pending]()
        let warm = ContinuousClock.now
        var count = 0
        while count < schedule.minimumWarmups || milliseconds(.now - warm) < schedule.minimumWarmMS {
            let pending = try await request(trial.clips[count % trial.clips.count])
            if schedule.nativeQualification == true { preparation.append(pending) }
            count += 1
        }
        let warmMS = milliseconds(.now - warm)
        var pending = [Pending]()
        pending.reserveCapacity(trial.cycles * trial.clips.count)
        let before = Resources.current()
        let start = Date().timeIntervalSince1970
        let tick = ContinuousClock.now
        for _ in 0..<trial.cycles {
            for id in trial.clips { pending.append(try await request(id)) }
        }
        let elapsed = milliseconds(.now - tick)
        let end = Date().timeIntervalSince1970
        let after = Resources.current()
        return Window(
            trial: trial, start: start, end: end, ms: elapsed, warmup: count,
            warmMS: warmMS, before: before, after: after,
            warmResults: preparation.isEmpty ? nil : preparation.map(\.detail), results: pending.map(\.detail))
    }

    static func run(
        inputs: [Clip], runner: SpeechRunner, scheduleURL: URL, resultURL: URL,
        verificationMS: Double, loadMS: Double
    ) async throws {
        let config = try Evidence.read(Schedule.self, at: scheduleURL)
        let routes = SpeechRoute.candidates(decoder: runner.decoderPreference).filter {
            config.includeOverlap == true || $0.prefill != .overlap
        }
        guard let baseline = routes.first(where: { $0.id == config.baseline }) else {
            throw AdaptiveError("missing experiment baseline")
        }
        let workload = try StudySubject(
            SpeechWorkload(runner: runner, candidates: routes, baseline: baseline),
            qualified: config.nativeQualification == true)
        let url = config.plan.map { URL(fileURLWithPath: $0) }
        let plan = try url.map { try Calibration.load(from: $0, identity: workload.identity) }
        let control = config.comparison.map { URL(fileURLWithPath: $0) }
        let raw = try control.map { try Calibration.load(from: $0, identity: workload.identity) }
        let experiment = Experiment(
            inputs: inputs, runner: runner, workload: workload,
            routes: routes, plan: plan, comparison: raw)
        var batch = Batch(
            identity: workload.identity, verificationMS: verificationMS,
            loadMS: loadMS, planDigest: try url.map { try Evidence.digest(file: $0) },
            comparisonDigest: try control.map { try Evidence.digest(file: $0) }, tracksPlacement: true)
        for trial in config.trials {
            let result = try await experiment.measure(trial, schedule: config)
            batch.windows.append(result)
            try Evidence.save(batch, at: resultURL)
            let line =
                "\(batch.windows.count)/\(config.trials.count) \(trial.arm) \(trial.goal) \(trial.round) \(Int(result.ms))ms\n"
            FileHandle.standardError.write(Data(line.utf8))
        }
    }

    struct Spec: Decodable {
        let identity: PlanIdentity
        let baseline: String
        let rounds: Int
        let failures: [String: String]
        let observations: [RequestMeasurement]
    }

    static func fit(_ source: URL, _ destination: URL) throws {
        let spec = try Evidence.read(Spec.self, at: source)
        let plan = try Calibration(
            identity: spec.identity, observations: spec.observations,
            rounds: spec.rounds, baseline: spec.baseline, failures: spec.failures)
        try plan.save(at: destination)
        let loaded = try Calibration.load(from: destination, identity: plan.identity)
        var scheduler = try Scheduler(
            identity: plan.identity, baseline: plan.baseline, calibration: loaded, adaptive: false)
        let resident = Set(plan.identity.routes.map(\.id))
        let requests = Set(plan.observations.map(\.request)).sorted {
            $0.shape.lexicographicallyPrecedes($1.shape)
        }
        for request in requests {
            for goal in [Goal.performance, .energy] {
                let choice = try scheduler.choose(request, goal: goal, resident: resident)
                print(request.shape, goal.rawValue, choice.route, choice.reason)
            }
        }
    }
}
