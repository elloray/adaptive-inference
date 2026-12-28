import AdaptiveInference
import Foundation

/// The log samples more slowly than a single decode request. Choose once at
/// the boundary of a group of homogeneous requests. Do not copy the same
/// measured energy into each of the group's individual observations.
struct FeedbackRun {
    struct Choice: Codable {
        let plan: String
        let live: Bool
        let shared: Bool?
        let request: RequestClass
        let resources: Resources
        let decision: Decision
    }

    struct Reading: Codable {
        let choice: Choice
        let meanWatts: Double
        let samples: Int
        let ms, mj: Double
        let update: Scheduler.PowerUpdate?
    }

    let plans: [String]
    var controllers = [String: Scheduler]()
    let available: Set<String>

    init(identity: PlanIdentity, first: URL, second: URL) throws {
        let codes = try [first, second].map { try Evidence.digest(file: $0) }
        try check(codes[0] != codes[1], "feedback expects two separate plans")
        plans = codes
        available = Set(identity.routes.map(\.id))
        for (code, url) in zip(codes, [first, second]) {
            let plan = try Calibration.load(from: url, identity: identity)
            try check(plan.qualified == available, "expected fully enrolled routes")
            controllers[Self.key(code, true, true)] = try Scheduler(
                identity: identity, baseline: plan.baseline, calibration: plan)
            for live in [true, false] {
                controllers[Self.key(code, live, false)] = try Scheduler(
                    identity: identity, baseline: plan.baseline, calibration: plan, adaptive: live)
            }
        }
    }

    private static func key(_ plan: String, _ live: Bool, _ shared: Bool) -> String {
        plan + (shared ? "/shared" : live ? "/live" : "/frozen")
    }

    mutating func choose(
        source: Int, live: Bool, shared: Bool, request: RequestClass,
        resources: Resources = .current()
    ) throws -> Choice {
        try check(plans.indices.contains(source), "unknown feedback plan")
        let plan = plans[source]
        guard
            let decision = try controllers[Self.key(plan, live, shared)]?.choose(
                request, goal: .energy, resources: resources, resident: available, allowed: available)
        else { throw AdaptiveError("missing feedback controller") }
        try check(decision.calibrated && decision.objective == .energy, "no energy calibration")
        return Choice(
            plan: plan, live: live, shared: shared ? true : nil,
            request: request, resources: resources, decision: decision)
    }

    mutating func observe(_ choice: Choice, window: Calibrator.Window, power: Calibrator.Power) -> Reading {
        let ms = window.meanMS
        let mj = power.meanMJ(in: window)
        let key = Self.key(choice.plan, choice.live, choice.shared == true)
        let update: Scheduler.PowerUpdate?
        if choice.shared == true {
            update = controllers[key]?.observeSharedPower(
                choice.decision, for: choice.request, window: window, power: power)
        } else {
            controllers[key]?.observe(choice.decision, for: choice.request, ms: ms, mj: mj)
            update = nil
        }
        return Reading(
            choice: choice, meanWatts: power.meanWatts, samples: power.samples, ms: ms, mj: mj,
            update: update)
    }

    /// The replay has no device, date-dependent or audio inputs. It reconstructs
    /// decisions from the preceding observations, never from the next outcome.
    static func replay(_ url: URL, _ first: URL, _ second: URL) throws {
        struct Report: Decodable {
            struct Window: Decodable {
                struct Entry: Decodable { let decision: Decision }
                let observation: Reading
                let ms, start, end: Double
                let results: [Entry]
            }
            let identity: PlanIdentity
            let windows: [Window]
        }
        let report = try Evidence.read(Report.self, at: url)
        var controls = try Self(identity: report.identity, first: first, second: second)
        // For older traces, compare only while the proposed route is the
        // actual measured route. After a difference, its cost is unknown.
        struct Stream: Hashable {
            let source: Int
            let request: RequestClass
        }
        let historical = !report.windows.contains { $0.observation.choice.shared == true }
        var stopped = Set<Stream>()
        var matching = [Stream: Int]()
        try check(!report.windows.isEmpty, "empty feedback trace")
        for record in report.windows {
            let original = record.observation
            let choice = original.choice
            guard let index = controls.plans.firstIndex(of: choice.plan) else {
                throw AdaptiveError("wrong feedback plan")
            }
            let decision = try controls.choose(
                source: index, live: choice.live, shared: choice.shared == true,
                request: choice.request, resources: choice.resources)
            try check(
                record.results.allSatisfy { $0.decision.route == decision.decision.route },
                "mixed routes inside a power window")
            let window = try Calibrator.Window(
                start: Date(timeIntervalSince1970: record.start),
                end: Date(timeIntervalSince1970: record.end), ms: record.ms, requests: record.results.count)
            let power = try Calibrator.Power(meanWatts: original.meanWatts, samples: original.samples)
            let replayed = controls.observe(decision, window: window, power: power)
            try check(try Evidence.data(replayed) == Evidence.data(original), "different replay decision")
            let key = Stream(source: index, request: choice.request)
            if historical && choice.live && !stopped.contains(key) {
                let other = try controls.choose(
                    source: index, live: true, shared: true,
                    request: choice.request, resources: choice.resources)
                if other.decision.route == choice.decision.route {
                    _ = controls.observe(other, window: window, power: power)
                    matching[key, default: 0] += 1
                } else {
                    stopped.insert(key)
                    print(
                        "After \(matching[key, default: 0]) matching windows for plan \(index), "
                            + "\(choice.request.expectedSteps) steps, recorded \(choice.decision.route), "
                            + "shared-power proposal \(other.decision.route). Stopped this comparison.")
                }
            }
        }
        print("Verified \(report.windows.count) power windows in submission order")
    }
}
