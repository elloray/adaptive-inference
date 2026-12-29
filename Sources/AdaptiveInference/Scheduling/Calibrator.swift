import Foundation

/// Explicit, out-of-band calibration for any registered workload. Enrollment is
/// conservative. Both the development set and a separate qualification set must
/// agree with the qualification reference before timing. Production inference never runs a sweep.
public struct CalibrationSet<Input: Sendable>: Sendable {
    public let examples: [Input]
    public let qualification: [Input]
    public let digest: String
    public init(examples: [Input], qualification: [Input], sequenceDigest: String) throws {
        try require(
            !examples.isEmpty && !qualification.isEmpty && !sequenceDigest.isEmpty, "missing calibration inputs"
        )
        self.examples = examples
        self.qualification = qualification
        self.digest = sequenceDigest
    }
}

public enum Calibrator {
    static let deferred = "deferred by timing budget"
    public typealias Meter = @Sendable (Window) async throws -> Power?
    public struct Window: Sendable {
        public let start, end: Date
        public let ms: Double
        public let requests: Int

        /// The wall clock locates samples. Use a monotonic clock for elapsed ms.
        public init(start: Date, end: Date, ms: Double, requests: Int) throws {
            try require(
                requests > 0 && end > start && ms.isFinite && ms > 0
                    && abs(end.timeIntervalSince(start) * 1000 - ms) <= 20,
                "invalid measurement window or wall clock discontinuity")
            self.start = start
            self.end = end
            self.ms = ms
            self.requests = requests
        }

        public var meanMS: Double { ms / Double(requests) }
    }
    public struct Power: Sendable {
        public let meanWatts: Double
        public let samples: Int
        public init(meanWatts: Double, samples: Int) throws {
            try require(meanWatts.isFinite && meanWatts > 0 && samples >= 10, "insufficient power coverage")
            self.meanWatts = meanWatts
            self.samples = samples
        }

        public func meanMJ(in window: Window) -> Double { meanWatts * window.meanMS }
    }

    public static func fit<M: Workload>(
        _ model: M, sets: [CalibrationSet<M.Input>], preset: CalibrationPreset,
        power: Meter? = nil, excluded: [String: String] = [:],
        screen: (@Sendable ([M.Input]) async throws -> [String: String])? = nil,
        equivalent: @Sendable (M.Output, M.Output) throws -> Bool
    ) async throws -> Calibration {
        try await fit(
            model, sets: sets, rounds: preset.rounds, minimumMS: preset.minimumWindowMS,
            warmupMS: preset.warmupMS, minimumWarmups: preset.minimumWarmups,
            power: power, excluded: excluded, screen: screen, equivalent: equivalent)
    }

    public static func fit<M: Workload>(
        _ model: M, sets: [CalibrationSet<M.Input>], rounds: Int = 3,
        minimumMS: Double = 2000, warmupMS: Double = 450, minimumWarmups: Int = 12,
        power: Meter? = nil, excluded: [String: String] = [:],
        screen: (@Sendable ([M.Input]) async throws -> [String: String])? = nil,
        equivalent: @Sendable (M.Output, M.Output) throws -> Bool
    ) async throws -> Calibration {
        try require(
            (3...10000).contains(rounds) && !sets.isEmpty && minimumMS.isFinite && minimumMS > 0
                && warmupMS.isFinite && warmupMS >= 0 && minimumWarmups >= 0, "invalid calibration protocol")
        var data = [RequestMeasurement]()
        var failed = excluded
        var rejected = [Calibration.Rejection]()
        var seen = Set<RequestClass>()
        for set in sets {
            try Task.checkCancellation()
            let inputs = set.examples + set.qualification
            let key = try model.classify(inputs[0])
            for input in inputs {
                let current = try model.classify(input)
                try require(current == key, "mixed request class")
            }
            try require(seen.insert(key).inserted, "duplicate request set")
            let admitted = await model.available(for: key)
            let order = model.identity.routes.map(\.id).filter { admitted.contains($0) && failed[$0] == nil }
            try require(order.contains(model.baseline), "reference unavailable")
            let anchor = try await model.bindReference(key, resources: .current())
            var reference = [M.Output]()
            for input in inputs { reference.append(try await anchor.run(input)) }
            let work = reference.prefix(set.examples.count).compactMap { model.variableWork($0) }
            let meanUnits =
                work.count == set.examples.count
                ? work.reduce(0.0) { $0 + Double($1.units) } / Double(set.examples.count) : nil
            // A final label or generated token can hide a large intermediate
            // error. The optional screen runs only during enrollment and
            // returns reasons per route for this class, never timing data.
            let issues = try await screen?(inputs) ?? [:]
            try require(
                issues[model.baseline] == nil && issues.keys.allSatisfy(admitted.contains)
                    && issues.values.allSatisfy { !$0.isEmpty }, "invalid qualification result")
            var mismatches = Set(issues.keys)
            func recordFailure(_ error: Error, for name: String) throws {
                if error is CancellationError || name == model.baseline { throw error }
                try Task.checkCancellation()
                let reason = String(describing: error)
                if error is AdmissionFailure || error is RegionExecutionFailure {
                    // One shape may fail to compile or need too much workspace.
                    // Keep all independent, qualified shapes of the same route.
                    mismatches.insert(name)
                    rejected.append(.init(request: key, route: name, reason: reason))
                } else {
                    failed[name] = reason
                }
            }
            for name in order {
                if let reason = issues[name] {
                    rejected.append(.init(request: key, route: name, reason: reason))
                    continue
                }
                do {
                    let bound = try await model.bind(key, route: name, resources: .current())
                    for (input, truth) in zip(inputs, reference) {
                        let output = try await bound.run(input)
                        if try !equivalent(output, truth) {
                            try require(name != model.baseline, "baseline disagrees with qualification reference")
                            mismatches.insert(name)
                            rejected.append(.init(request: key, route: name, reason: "numerical gate"))
                            break
                        }
                    }
                } catch { try recordFailure(error, for: name) }
            }

            // Preserve the same ordered input distribution. Repeat only whole
            // cycles, recording the actual denominator per window. Forcing the
            // fastest route's repeat count onto a much slower one can cost minutes.
            // Rejected entries must not absorb a rotation and leave the same
            // route first in consecutive rounds. Spread starts across larger sets.
            var timingOrder = order.filter { failed[$0] == nil && !mismatches.contains($0) }
            if power == nil {
                // A latency estimate cannot eliminate a possible energy winner.
                // Keep independent qualification inputs out of the cost fit.
                let qualified = Set(timingOrder)
                let selected = try await model.calibrationRoutes(set.examples[0], candidates: qualified)
                try require(
                    selected.contains(model.baseline) && selected.isSubset(of: qualified),
                    "invalid timing shortlist")
                for name in timingOrder where !selected.contains(name) {
                    rejected.append(.init(request: key, route: name, reason: deferred))
                }
                timingOrder.removeAll { !selected.contains($0) }
            }
            for round in 0..<rounds {
                try Task.checkCancellation()
                let sequence = Evidence.digest(Data("\(set.digest)/\(set.examples.count)/\(round)".utf8))
                let shift = timingOrder.count > rounds ? round * timingOrder.count / rounds : round
                for i in timingOrder.indices {
                    let name = timingOrder[(i + shift) % timingOrder.count]
                    if failed[name] != nil || mismatches.contains(name) { continue }
                    do {
                        let bound = try await model.bind(key, route: name, resources: .current())
                        let before = ContinuousClock.now
                        var warm = 0
                        repeat {
                            try Task.checkCancellation()
                            let i = warm % set.examples.count
                            _ = try await bound.run(set.examples[i])
                            warm += 1
                        } while warm < minimumWarmups || milliseconds(.now - before) < warmupMS
                        let warmMS = milliseconds(.now - before)
                        var results = [M.Output]()
                        results.reserveCapacity(set.examples.count)
                        let start = Date(), tick = ContinuousClock.now
                        var count = 0
                        repeat {
                            try Task.checkCancellation()
                            results.removeAll(keepingCapacity: true)
                            for input in set.examples {
                                results.append(try await bound.run(input))
                                count += 1
                            }
                        } while milliseconds(.now - tick) < minimumMS
                        let end = Date(), duration = milliseconds(.now - tick)
                        // Validate the last complete cycle outside the timed interval.
                        for (result, truth) in zip(results, reference) {
                            if try !equivalent(result, truth) {
                                try require(name != model.baseline, "baseline disagrees with reference during timing")
                                mismatches.insert(name)
                                rejected.append(.init(request: key, route: name, reason: "unstable output"))
                                break
                            }
                        }
                        if mismatches.contains(name) { continue }
                        let window = try Window(start: start, end: end, ms: duration, requests: count)
                        let measured = try await power?(window)
                        let ms = window.meanMS
                        data.append(
                            .init(
                                name, request: key, round: round, sequence: sequence, ms: ms,
                                mj: measured?.meanMJ(in: window), samples: measured?.samples ?? 0,
                                correct: true, loadMS: bound.setupMS, requestCount: count,
                                timing: .init(
                                    start: start.timeIntervalSince1970, end: end.timeIntervalSince1970,
                                    warmMS: warmMS, warmups: warm), meanUnits: meanUnits))
                    } catch { try recordFailure(error, for: name) }
                }
            }
        }
        let live = Resources.current()
        try require(
            live.powerSource == model.identity.hardware.powerSource
                && live.lowPower == model.identity.hardware.lowPower, "supply changed during calibration")
        data.removeAll { row in
            rejected.contains { $0.request == row.request && $0.route == row.route }
        }
        let measured = Set(data.map(\.route))
        for rejection in rejected where !measured.contains(rejection.route) && failed[rejection.route] == nil {
            // A qualified route outside this request's timing budget did
            // not fail and may be timed for another shape in a later plan.
            if rejection.reason != deferred { failed[rejection.route] = rejection.reason }
        }
        return try Calibration(
            identity: model.identity, observations: data, rounds: rounds,
            baseline: model.baseline, failures: failed, rejections: rejected)
    }
}
