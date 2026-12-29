import Foundation

/// A load-level diagnostic. A cached plan may still lack the current shape or
/// a trustworthy energy measurement. Consult Decision for the actual request.
public enum PlanSource: String, Sendable, Codable {
    case fixed, explicit, cached, bundled, local, collecting, baseline
    case invalidSamples, deferred, calibrationFailed, installFailed
}

struct Enrollment: Sendable {
    let source: PlanSource
    let plan: Calibration?
    let collector: LocalLearning?

    init(_ source: PlanSource, plan: Calibration? = nil, collector: LocalLearning? = nil) {
        self.source = source
        self.plan = plan
        self.collector = collector
    }

    /// The handler is absent on normal inference, including every calibrated call.
    func start<M: Workload>(
        _ model: M, goal: Goal, mode: ExecutionMode, options: LoadOptions,
        sample: @escaping @Sendable (M.Input) -> LearningSample
    ) throws -> Engine<M> {
        let handler: (@Sendable (M.Input, RequestClass) async -> Void)?
        if let collector {
            let identity = model.identity
            handler = { input, request in
                await collector.record(sample(input), request: request, identity: identity)
            }
        } else {
            handler = nil
        }
        let allowChecks: Bool
        if case .disabled = options.learning { allowChecks = false } else { allowChecks = true }
        return try Engine(
            model, goal: goal, mode: mode, calibration: plan, meter: options.meter,
            sharedPower: options.sharedPower, planSource: source,
            completedReference: handler, allowColdChecks: allowChecks,
            policy: options.adaptationPolicy)
    }
}

extension LoadOptions {
    /// Automatic preparation may retain valid timing if a caller's power
    /// reader loses coverage. Keep strict errors for explicit calibration.
    var enrollmentPower: Calibrator.Meter? {
        guard let source = calibrationPower ?? sharedPower else { return nil }
        return { window in
            try Task.checkCancellation()
            do {
                guard let reading = try await source(window) else { return nil }
                let mj = reading.meanMJ(in: window)
                return mj.isFinite && mj > 0 ? reading : nil
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                try Task.checkCancellation()
                return nil
            }
        }
    }

    /// Resolve once per model load, never inside the dispatch loop. Speculative
    /// preparation cannot replace explicit instructions or persist private data.
    func enroll(
        _ root: URL, identity: PlanIdentity, baseline: String, mode: ExecutionMode,
        resources: Resources = .current(),
        fit: (TuningInputs) async throws -> Calibration
    ) async throws -> Enrollment {
        try Task.checkCancellation()
        try require(meter == nil || sharedPower == nil, "choose either cumulative or whole-chip feedback")
        if let plan {
            return try Enrollment(.explicit, plan: plans.load(for: identity, explicit: plan))
        }
        if case .fixed = mode { return Enrollment(.fixed) }

        let mobileDecoupled = adaptationPolicy == .mobileAdaptive

        func cached() throws -> Enrollment? {
            if let plan = try plans.load(for: identity, allowPowerDecoupled: mobileDecoupled),
                plan.baseline == baseline
            {
                return Enrollment(.cached, plan: plan)
            }
            // Check shipped pre-calibrated device-class plans (e.g. A20 Pro / M5 iPad)
            // for 0 ms cold start without running on-device calibration sweeps.
            if let prebakedURL = PrebakedPlanRegistry.shared.lookup(
                model: identity.model, revision: identity.revision)
            {
                let prebaked: Calibration?
                if mobileDecoupled {
                    prebaked = try? Calibration.loadCompatible(from: prebakedURL, identity: identity)
                } else {
                    prebaked = try? Calibration.load(from: prebakedURL, identity: identity)
                }
                if let prebaked, prebaked.baseline == baseline {
                    return Enrollment(.cached, plan: prebaked)
                }
            }
            return nil
        }
        if let hit = try cached() { return hit }
        guard case .dynamic = mode else { return Enrollment(.baseline) }
        if case .disabled = learning { return Enrollment(.baseline) }

        let embedded =
            root.pathExtension == "aimodel"
            ? try ProgramTopology.metadata("adaptive.samples", at: root) : nil
        let bundled =
            embedded != nil || FileManager.default.fileExists(atPath: TuningInputs.sampleURL(for: root).path)
        var session: LocalLearning?
        if !bundled {
            guard case .local(let collector) = learning, await collector.accepts(identity) else {
                return Enrollment(.baseline)
            }
            guard await collector.ready else { return Enrollment(.collecting, collector: collector) }
            session = collector
        }
        // Mobile policy decouples AC/Battery power source when loading or
        // installing plans, but active calibration sweeps must still defer
        // under Low Power Mode so throttled timings never pollute portable plans.
        let powerOK = mobileDecoupled
            ? !resources.lowPower
            : (resources.lowPower == identity.hardware.lowPower
                && resources.powerSource == identity.hardware.powerSource)
        guard resources.pressure == 1, resources.thermal < 2, powerOK
        else { return Enrollment(.deferred) }

        // Do not block a foreground caller behind a long calibration. Another
        // process can keep using the reference until the next atomic publication.
        let lock: FileLock
        do {
            try FileManager.default.createDirectory(at: plans.root, withIntermediateDirectories: true)
            let targetPath = mobileDecoupled
                ? try plans.staticPath(for: identity)
                : try plans.path(for: identity)
            let file = targetPath.appendingPathExtension("lock")
            lock = try FileLock(file, wait: false)
        } catch { return Enrollment(.deferred) }
        defer { withExtendedLifetime(lock) {} }
        if let hit = try cached() { return hit }

        let inputs: TuningInputs
        do {
            if let session {
                guard let pending = try await session.take(for: identity) else { return Enrollment(.deferred) }
                inputs = pending
            } else {
                inputs = try TuningInputs.bundled(for: root, digest: identity.model, embedded: embedded)
            }
        } catch { return Enrollment(.invalidSamples) }

        let table: Calibration
        do {
            try Task.checkCancellation()
            let measured = try await fit(inputs)
            try Task.checkCancellation()
            try require(
                measured.identity == identity && measured.baseline == baseline,
                "enrollment identity changed")
            // Native errors may include a URL, a model input or other user data.
            // Retain which route and request failed without persisting the error.
            let rejections = (measured.rejections ?? []).map {
                Calibration.Rejection(
                    request: $0.request, route: $0.route,
                    reason: $0.reason == Calibrator.deferred ? Calibrator.deferred : "qualification failed")
            }
            table = try Calibration(
                identity: identity, observations: measured.observations, rounds: measured.rounds,
                baseline: baseline, failures: measured.failures.mapValues { _ in "candidate unavailable" },
                rejections: rejections, continuationMixes: measured.continuationMixes ?? [])
        } catch is CancellationError { throw CancellationError() } catch {
            try Task.checkCancellation()
            return Enrollment(.calibrationFailed)
        }
        if let hit = try cached() { return hit }
        try Task.checkCancellation()
        do {
            if mobileDecoupled {
                try plans.installPortable(table)
            } else {
                try plans.install(table)
            }
            return Enrollment(bundled ? .bundled : .local, plan: table)
        } catch { return Enrollment(.installFailed) }
    }
}
