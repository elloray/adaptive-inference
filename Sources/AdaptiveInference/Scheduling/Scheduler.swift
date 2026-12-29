import Foundation

/// A scheduler never sees tensors, prompts, model names or future output tokens.
/// Make one decision per request or at an explicitly compatible state boundary.
public struct Scheduler: Sendable {
    private static let regressionFactor = 1.12

    fileprivate struct Key: Hashable, Sendable {
        let request: RequestClass
        let goal: Goal
    }

    /// One immutable set of comparisons per eligible request and route.
    /// A nonresident load with a real setup cost still needs the live reuse estimate.
    private struct Candidate: Sendable {
        let rows: [RequestMeasurement]
        let warm: [Goal: Series]
        let setup: Bool
        let observationsPerBlock: Int

        init(_ rows: [RequestMeasurement]) {
            self.rows = rows
            setup = rows.contains { $0.loadMS > 0 || ($0.loadMJ ?? 0) != 0 }
            var warm = [Goal: Series]()
            for goal in Goal.allCases {
                warm[goal] = Series(rows[0].route, rows: rows, goal: goal, resident: true, uses: 1)
            }
            self.warm = warm
            // A handful of microsecond requests is not comparable to the
            // mean of thousands. Group 1% of the shortest round, capped to
            // preserve responsiveness for infrequent workloads and old plans.
            let minimum = rows.map { $0.requestCount ?? 1 }.min() ?? 1
            observationsPerBlock = min(1024, max(1, minimum / 100))
        }

        func score(_ objective: Goal, resident: Bool, uses: Int) -> Series? {
            guard !resident && setup else { return warm[objective] }
            return Series(rows[0].route, rows: rows, goal: objective, resident: false, uses: uses)
        }
    }

    fileprivate struct History: Equatable, Sendable {
        var route: String
        // Latency observations must never be compared with joules or EDP,
        // even for the same requested goal and unchanged route.
        let objective: Goal?
        var recent = [Double]()
        var previous = Set<String>()
        var trial: Trial?
        var dwell = 0
        var missing = 0
        var accumulated = 0.0
        var observed = 0
        // A failed alternative can recover. Require two complete observation
        // windows before reconsidering it, and only on a fresh regression.
        func canRetry(_ candidate: String) -> Bool {
            !previous.contains(candidate) || dwell >= 6
        }

        struct Trial: Equatable, Sendable {
            let from: String
            let observed: Double
        }
    }

    public let identity: PlanIdentity
    public let baseline: String
    public let adaptive: Bool
    public let policy: AdaptationPolicy
    private var measurements: [RequestClass: [String: Candidate]] = [:]
    private var continuationMixes = [RequestClass: Calibration.ContinuationMix]()
    private var blocked = Set<String>()
    private var history: [Key: History] = [:]
    private let graphExecutions: [String: GraphExecution]
    private var warmScreens = [Key: GraphScreen]()
    private let fallbackReason: String

    // The identity of a placement includes the logical stage and requested
    // backend, but not the algorithm used by that stage. Never parse route IDs.
    private struct Placement: Hashable, Sendable {
        let roles: [String]
        let devices: [Backend]
        let parallel: [Backend?]
        init(_ route: Route) {
            roles = route.stages.map(\.name)
            // The same prompt placement can lead into distinct decode
            // implementations. Do not equate them for placement reuse.
            let stages = route.stages + (route.decodeStages ?? route.stages)
            devices = stages.map(\.backend)
            parallel = stages.map(\.parallelBackend)
        }
    }
    private var placements = [String: Placement]()
    private var mixedPhases = Set<String>()
    private var completed: (phase: String, goal: Goal, objective: Goal, placement: Placement)?

    /// Supply this only after a successful call, in completion order. A proposal,
    /// rejected admission, delayed meter callback or failed execution is not a use.
    /// Engine does this automatically. No inputs or mutable state are retained.
    public mutating func recordCompletion(_ decision: Decision, for request: RequestClass) {
        guard adaptive, !mixedPhases.isEmpty else { return }
        guard let measured = decision.measuredGoal, mixedPhases.contains(request.phase),
            measurements[request]?[decision.route] != nil, let placement = placements[decision.route]
        else { completed = nil; return }
        completed = (request.phase, decision.requested, measured, placement)
    }

    /// Isolated timings contain no cost for moving between program handles.
    /// Keep a qualified algorithm on the last placement when the proposed
    /// change cannot beat it by the noise margin in every matched round.
    private func localAlternative(
        to pick: Series, options: [Series], request: RequestClass, goal: Goal, objective: Goal,
        resident: Set<String>
    ) -> Series? {
        guard let completed, completed.phase == request.phase, completed.goal == goal,
            completed.objective == objective,
            let proposed = placements[pick.name], proposed.roles == completed.placement.roles,
            proposed != completed.placement,
            let base = options.first(where: { $0.name == baseline })
        else { return nil }

        var best: Series?
        for candidate in options
        where resident.contains(candidate.name)
            && placements[candidate.name] == completed.placement
        {
            if let best, best.score <= candidate.score { continue }
            if candidate.name == baseline || candidate.improvement(over: base) != nil {
                best = candidate
            }
        }
        guard let best, !pick.consistentlyBeats(best) else { return nil }
        return best
    }

    public init(
        identity: PlanIdentity, baseline: String, calibration: Calibration? = nil,
        adaptive: Bool = true, fallbackReason: String = "no matching calibration",
        graphExecutions: [String: GraphExecution] = [:],
        policy: AdaptationPolicy = .defaultForCurrentPlatform
    ) throws {
        try identity.validate()
        try require(identity.routes.contains { $0.id == baseline }, "unknown baseline")
        try require(
            graphExecutions.isEmpty || (graphExecutions[baseline] == .whole
                && Set(graphExecutions.keys) == Set(identity.routes.map(\.id))),
            "a graph needs one execution type per route and an intact reference")
        self.graphExecutions = graphExecutions
        self.identity = identity
        self.baseline = baseline
        self.adaptive = adaptive
        self.policy = policy
        self.fallbackReason = fallbackReason
        if let plan = calibration {
            try plan.validate()
            let identityMatches: Bool
            if policy == .mobileAdaptive {
                identityMatches = plan.identity.model == identity.model
                    && plan.identity.revision == identity.revision
                    && plan.identity.routes == identity.routes
                    && plan.identity.hardware.matchesStaticHardware(identity.hardware)
                    && plan.baseline == baseline
            } else {
                identityMatches = plan.identity == identity && plan.baseline == baseline
            }
            try require(identityMatches, "stale calibration")
            blocked = Set(plan.failures.keys)
            for mix in plan.continuationMixes ?? [] { continuationMixes[mix.request] = mix }
            measurements = plan.matched.mapValues { $0.mapValues(Candidate.init) }
            if adaptive && measurements.count > 1 {
                let phases = Dictionary(grouping: measurements.keys, by: \.phase)
                mixedPhases = Set(phases.filter { $0.value.count > 1 }.keys)
                placements = Dictionary(uniqueKeysWithValues: identity.routes.map { ($0.id, Placement($0)) })
            }
        }
    }

    /// One capped session may exclude longer samples without invalidating
    /// the measured distribution for other sessions sharing this scheduler.
    func continuationFallback(
        for request: RequestClass, sourcePhase: String, maximumSteps: Int
    ) -> String? {
        guard measurements[request] != nil else { return nil }
        guard let mix = continuationMixes[request], mix.bins.allSatisfy({ $0.source.phase == sourcePhase }) else {
            return "no qualified continuation mix"
        }
        guard mix.bins.allSatisfy({ $0.source.expectedSteps <= maximumSteps }) else {
            return "continuation mix exceeds session capacity"
        }
        return nil
    }

    public mutating func exclude(_ route: String) { blocked.insert(route) }

    func permits(_ route: String) -> Bool { !blocked.contains(route) }

    // Engine admission may suspend. A declined placement must not enter
    // feedback history or count as a switch. Never replace observations
    // received from another request while an admission was outstanding.
    struct Proposal: Sendable {
        let decision: Decision
        fileprivate let key: Key
        fileprivate let prior, update: History?
    }

    mutating func accept(_ proposal: Proposal) -> Bool {
        guard !blocked.contains(proposal.decision.route) else { return false }
        if let update = proposal.update, history[proposal.key] == proposal.prior {
            history[proposal.key] = update
        }
        return true
    }

    public mutating func choose(
        _ request: RequestClass, goal: Goal,
        resources: Resources = .current(), resident: Set<String> = [],
        allowed: Set<String>? = nil, expectedUses: Int = 1
    ) throws -> Decision {
        let proposal = try propose(
            request, goal: goal, resources: resources, resident: resident, allowed: allowed,
            expectedUses: expectedUses)
        guard accept(proposal) else { throw AdaptiveError("route no longer available") }
        return proposal.decision
    }

    mutating func propose(
        _ request: RequestClass, goal: Goal,
        resources: Resources = .current(), resident: Set<String> = [],
        allowed: Set<String>? = nil, expectedUses: Int = 1, referenceReason: String? = nil
    ) throws -> Proposal {
        try require(expectedUses > 0, "invalid reuse estimate")
        let hw = identity.hardware
        let key = Key(request: request, goal: goal)
        let prior = history[key]
        let thermalTier = ThermalTier(rawThermal: resources.thermal)
        let mobile = policy == .mobileAdaptive
        let gpuContended = mobile && (resources.gpuQueueWaitMS ?? 0) >= 2.5
        let feasible = identity.routes.filter { route in
            guard !blocked.contains(route.id) && allowed?.contains(route.id) != false else { return false }
            if resident.contains(route.id) || route.additionalBytes == 0 { return true }
            guard route.additionalBytes <= resources.available && resources.pressure == 1 else { return false }
            if mobile {
                // On iPhone 18 Pro+ / iPadOS 27, keep low-power ANE routes admissible
                // under `.serious` thermal load so we steer to ANE instead of hot CPU.
                if thermalTier == .critical { return route.targetsANE }
                if thermalTier == .serious { return route.targetsANE || !route.usesHeavyGPU }
                return true
            }
            return resources.thermal < 2
        }
        let powerChanged = !mobile && (hw.powerSource != resources.powerSource || hw.lowPower != resources.lowPower)
        let effectiveGoal: Goal = (mobile && resources.lowPower && goal != .energy) ? .energy : goal
        guard let groups = measurements[request], !powerChanged, referenceReason == nil else {
            // Never route an uncalibrated request class to an unverified accelerator.
            // Preserve the baseline safety invariant and apply pacing if thermally elevated.
            guard feasible.contains(where: { $0.id == baseline }) else {
                throw AdaptiveError("no safe fallback")
            }
            // Unseen shapes may be unbounded. Only retain feedback for known classes.
            let update = measurements[request] == nil || referenceReason != nil
                ? nil : History(route: baseline, objective: nil)
            let reason = powerChanged ? "power conditions changed" : (referenceReason ?? fallbackReason)
            var decision = Decision(
                route: baseline, requested: goal, objective: .performance, calibrated: false,
                reason: goal == .performance ? reason : "power uncalibrated, reference only. " + reason,
                switched: prior.map { $0.route != baseline } ?? false, estimatedMS: nil, estimatedMJ: nil)
            if mobile && thermalTier.recommendedPacingMS > 0 {
                decision.recommendedPacingMS = thermalTier.recommendedPacingMS
            }
            return Proposal(decision: decision, key: key, prior: prior, update: update)
        }

        func scores(_ objective: Goal) -> [Series] {
            feasible.compactMap { route in
                groups[route.id]?.score(objective, resident: resident.contains(route.id), uses: expectedUses)
            }
        }

        var objective = effectiveGoal
        var options = scores(effectiveGoal)
        var skippedCold = false
        if effectiveGoal != .performance {
            // An unmetered intact graph must not leave only a slower
            // reference and a partition in the energy comparison.
            // A reading for only one of several qualified routes cannot
            // establish an energy winner. Compare against the reference
            // whenever it is available. Never fill gaps with estimated W.
            let missingReference = !options.contains { $0.name == baseline }
                && feasible.contains { $0.id == baseline }
            if !graphExecutions.isEmpty || missingReference || options.count < 2 {
                let timed = scores(.performance)
                let measured = Set(options.map(\.name))
                let missing = timed.filter { !measured.contains($0.name) }
                if !missingReference, options.count >= 2, !missing.isEmpty,
                    missing.allSatisfy({ !resident.contains($0.name) && groups[$0.name]?.warm[effectiveGoal] != nil })
                {
                    // All routes have warm energy evidence. A cold alternative
                    // without setup joules cannot enter the measured comparison.
                    skippedCold = true
                } else if missingReference || !missing.isEmpty {
                    objective = .performance
                    options = timed
                }
            }
        }
        // Screen matched controls before hysteresis, local placement reuse
        // or online probes can promote an unqualified parallel route.
        var pairs = [String: GraphDecision.ParallelControl]()
        for route in feasible {
            guard let control = route.pairedControl,
                let candidate = options.first(where: { $0.name == route.id }) else { continue }
            let peer = options.first { $0.name == control }
            let host = options.first { $0.name == baseline }
            let comparison = peer.flatMap { GraphDecision.Comparison.evaluate(candidate, against: [$0]) }
            let base = host.flatMap { GraphDecision.Comparison.evaluate(candidate, against: [$0]) }
            let evidence = GraphDecision.ParallelControl(unsplit: control, comparison: comparison, reference: base)
            pairs[route.id] = evidence
            if !evidence.accepted { options.removeAll { $0.name == route.id } }
        }
        var screen: GraphScreen?
        if !graphExecutions.isEmpty, !options.isEmpty {
            let warm = !options.contains { groups[$0.name]?.setup == true && !resident.contains($0.name) }
            let screenKey = Key(request: request, goal: objective)
            if warm, let saved = warmScreens[screenKey], saved.names.elementsEqual(options.lazy.map(\.name)) {
                screen = saved
            } else {
                screen = GraphScreen(options: options, executions: graphExecutions, baseline: baseline)
                if warm { warmScreens[screenKey] = screen }
            }
            // Apply this before placement reuse, online trials and rollback.
            // None may silently reinstate a screened partition.
            guard let screen else { throw AdaptiveError("no qualified graph placement fits") }
            options.removeAll { screen.excluded.contains($0.name) }
        }
        let old = prior?.objective == objective ? prior : nil
        guard let best = options.min(by: { $0.score < $1.score }) else {
            throw AdaptiveError("no qualified route fits")
        }
        var pick = best
        var reason = "minimum matched request cost"
        var trial: History.Trial?
        var rolledBack = false
        var endTrial = false
        let routeByID = Dictionary(uniqueKeysWithValues: identity.routes.map { ($0.id, $0) })
        // A low median may be explained by one lucky round. Screen *each*
        // contender against the paired reference before deciding to stay put.
        if let screen {
            guard let preferred = options.first(where: { $0.name == screen.preferred }) else {
                throw AdaptiveError("inconsistent graph placement")
            }
            pick = preferred
            if pick.name == baseline {
                reason = best.name == baseline ? "baseline leads" : "retained baseline within noise margin"
            }
        } else if let base = options.first(where: { $0.name == baseline }) {
            pick = base
            reason = best.name == base.name ? "baseline leads" : "retained baseline within noise margin"
            for candidate in options where candidate.score < pick.score {
                guard let gain = candidate.improvement(over: base) else { continue }
                pick = candidate
                switch gain {
                case .objective:
                    reason =
                        pick.name == best.name
                        ? "minimum matched request cost" : "lowest cost passing paired comparison"
                case .both:
                    reason = "lower latency and energy in every matched round"
                }
            }
        }
        // Mobile thermal & 120Hz UI contention steering: when GPU is contended
        // or the device enters `.serious`/`.critical` thermal tier (or Low Power
        // Mode without metered joules), steer qualified GPU/parallel routes onto
        // the independent, high-efficiency Dual ANE instead of degrading to CPU.
        var mobileSteered = false
        if mobile {
            let needsANE = gpuContended || thermalTier.avoidsSustainedGPU
                || (resources.lowPower && effectiveGoal != objective)
            if needsANE, let currentRoute = routeByID[pick.name],
                currentRoute.usesHeavyGPU || currentRoute.isParallelSplit
            {
                let aneCandidates = options.filter { item in
                    guard let r = routeByID[item.name] else { return false }
                    return r.targetsANE && !r.isParallelSplit
                }
                if let bestANE = aneCandidates.min(by: { $0.score < $1.score }) {
                    pick = bestANE
                    mobileSteered = true
                    if gpuContended {
                        reason = "diverted to ANE under 120Hz UI GPU contention"
                    } else if thermalTier.avoidsSustainedGPU {
                        reason = "steered to ANE under elevated thermal state"
                    } else {
                        reason = "biased to ANE in Low Power Mode"
                    }
                }
            }
        }
        if !mobileSteered, let screen, let execution = graphExecutions[pick.name] {
            switch execution {
            case .whole where !screen.excluded.isEmpty:
                reason = "intact graph retained after paired partition comparison"
            case .staged where screen.staged?.accepted == true:
                reason = "same-preference stages beat the intact graph"
            case .mixed where screen.mixed?.accepted == true:
                reason = "mixed placement beat the single-preference alternatives"
            default: break
            }
        }
        var retainedPlacement = false
        if adaptive && !mobileSteered,
            let local = localAlternative(
                to: pick, options: options, request: request, goal: goal, objective: objective,
                resident: resident),
            old?.previous.contains(local.name) != true
        {
            pick = local
            retainedPlacement = true
            reason = "retained placement across request classes"
        }

        if adaptive && !mobileSteered, let old, let active = options.first(where: { $0.name == old.route }) {
            // Require three consistent observations, a margin over the new cost and
            // a minimum residence. Do not infer measured joules from latency.
            let recent = old.recent
            if let trial = old.trial,
                old.missing >= 3 || (recent.count == 3 && median(recent) >= trial.observed * 0.97)
            {
                endTrial = true
                if let original = options.first(where: { $0.name == trial.from }) {
                    pick = original
                    rolledBack = true
                    reason =
                        old.missing >= 3
                        ? "trial feedback unavailable, returned to qualified route"
                        : "trial failed to improve observed cost, rolled back"
                } else {
                    reason = "trial ended, former route no longer eligible"
                }
            } else if old.trial != nil && recent.count < 3 {
                pick = active
                reason = "measuring trial route"
            } else if recent.count == 3, old.dwell >= 3,
                recent.allSatisfy({ $0 > active.score * Self.regressionFactor }),
                let next = options.filter({ $0.name != active.name && old.canRetry($0.name) })
                    .min(by: { $0.score < $1.score }), next.score * 1.08 < median(recent)
            {
                pick = next
                trial = .init(from: active.name, observed: median(recent))
                reason = "sustained regression, switched at request boundary"
            } else if !retainedPlacement && !mobileSteered && previousUsable(old, active: active, best: pick) {
                pick = active
                reason = "retained resident route"
            }
        }

        let switched = prior.map { $0.route != pick.name } ?? false
        var update: History?
        if old == nil || switched {
            var next = History(route: pick.name, objective: objective)
            next.trial = trial
            if let old, trial != nil || rolledBack {
                next.previous = old.previous.union([old.route]).subtracting([pick.name])
            }
            update = next
        } else if var next = old, next.trial != nil, endTrial || next.recent.count == 3 {
            next.trial = nil
            next.missing = 0
            update = next
        }
        if skippedCold { reason += ". Cold alternatives without setup energy excluded" }
        let effectiveCalibrated = effectiveGoal == objective
        let reasonPrefix: String
        if !effectiveCalibrated {
            reasonPrefix = "power uncalibrated, latency fallback. "
        } else if effectiveGoal != goal {
            reasonPrefix = "low power mode biased to energy. "
        } else {
            reasonPrefix = ""
        }
        var decision = Decision(
            route: pick.name, requested: goal, objective: objective,
            calibrated: effectiveCalibrated,
            reason: reasonPrefix + reason,
            switched: switched, estimatedMS: pick.ms, estimatedMJ: effectiveCalibrated ? pick.mj : nil)
        if mobile && thermalTier.recommendedPacingMS > 0 {
            decision.recommendedPacingMS = thermalTier.recommendedPacingMS
        }
        if let screen, let execution = graphExecutions[pick.name] {
            decision.graph = screen.receipt(for: execution)
            if !pairs.isEmpty { decision.graph?.parallelControls = pairs }
        } else if !pairs.isEmpty {
            decision.stageControls = pairs
        }
        decision.continuationMix = continuationMixes[request]
        return Proposal(decision: decision, key: key, prior: prior, update: update)
    }

    private func previousUsable(_ old: History, active: Series, best: Series) -> Bool {
        old.previous.contains(best.name) || best.improvement(over: active) == nil
    }

    // Whole-chip power cannot distinguish a longer generation from a
    // regression. Decline variable work unless its count matches calibration.
    func comparableWork(for decision: Decision, request: RequestClass, work: VariableWork?) -> Bool {
        guard let candidate = measurements[request]?[decision.route] else { return false }
        let typical = candidate.rows.first?.meanUnits
        return typical == work.map { Double($0.units) }
    }

    public enum PowerUpdate: String, Sendable, Codable {
        case observed, uncorroborated, missing, ignored
    }

    /// Whole-chip power includes competing workloads. Submit one reading per
    /// homogeneous window of completed, equal-work requests. An energy spike
    /// alone cannot initiate a switch. Once a trial starts, retain all of its
    /// valid energy readings, including those from faster work, for rollback.
    /// Use observe(ms:mj:) directly for an attributable request energy meter.
    @discardableResult
    public mutating func observeSharedPower(
        _ decision: Decision, for request: RequestClass,
        window: Calibrator.Window, power: Calibrator.Power?
    ) -> PowerUpdate {
        let key = Key(request: request, goal: decision.requested)
        guard adaptive, decision.calibrated, decision.objective == .energy,
            let previous = history[key], previous.objective == .energy, previous.route == decision.route,
            let estimatedMS = decision.estimatedMS, let estimatedMJ = decision.estimatedMJ
        else { return .ignored }
        let ms = window.meanMS
        guard let mj = power?.meanMJ(in: window), mj.isFinite, mj > 0 else {
            observe(decision, for: request, ms: ms)
            return .missing
        }
        if previous.trial == nil && mj > estimatedMJ * Self.regressionFactor
            && ms <= estimatedMS * Self.regressionFactor
        {
            // A suppressed reading breaks the consecutive regression streak.
            history[key]?.recent.removeAll(keepingCapacity: true)
            return .uncorroborated
        }
        observe(decision, for: request, ms: ms, mj: mj)
        return .observed
    }

    /// Compare like amounts of work. For a known repeatable stage, rescale
    /// just that stage to the calibration mix. Ranking, receipts, and actual
    /// power measurements always refer to the unmodified complete request.
    @discardableResult
    public mutating func observe(
        _ decision: Decision, for request: RequestClass, ms: Double,
        mj: Double? = nil, valid: Bool = true, work: VariableWork? = nil
    ) -> Double? {
        guard valid else { exclude(decision.route); return nil }
        guard adaptive, let measured = decision.measuredGoal else { return nil }
        let key = Key(request: request, goal: decision.requested)
        guard var entry = history[key], entry.objective == measured, entry.route == decision.route else {
            return nil
        }
        func interrupted(_ source: History) -> History {
            var updated = source
            updated.recent.removeAll(keepingCapacity: true)
            updated.accumulated = 0
            updated.observed = 0
            if source.trial != nil { updated.missing = min(3, source.missing + 1) }
            return updated
        }
        guard let candidate = measurements[request]?[decision.route] else { return nil }
        var duration = ms
        if decision.objective == .performance,
            let typical = candidate.rows.first?.meanUnits
        {
            guard let work, work.elapsedMS <= ms else {
                history[key] = interrupted(entry)
                return nil
            }
            duration = (ms - work.elapsedMS) + work.elapsedMS * (typical / Double(work.units))
        }
        guard let value = decision.objective.cost(duration, mj) else {
            if entry.trial != nil || !entry.recent.isEmpty { history[key] = interrupted(entry) }
            return nil
        }
        let count = decision.objective == .performance ? candidate.observationsPerBlock : 1
        entry.observed += 1
        entry.accumulated += (value - entry.accumulated) / Double(entry.observed)
        if entry.observed == count {
            entry.dwell = min(entry.dwell + 1, 1000)
            if entry.recent.count == 3 { entry.recent.removeFirst() }
            entry.recent.append(entry.accumulated)
            entry.observed = 0
            entry.accumulated = 0
        }
        history[key] = entry
        return decision.objective == .performance ? duration : nil
    }
}
