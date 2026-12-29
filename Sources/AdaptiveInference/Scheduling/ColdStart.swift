import Foundation

/// These describe the uncalibrated path only. Passing generated checks
/// never enrolls a route in the calibrated scheduler.
public enum ColdStartStatus: String, Codable, Sendable {
    case reference, awaitingReuse, checking, admitted, declined, regressed, constrained
}

enum ColdScope: Hashable, Sendable {
    case request
    case session(capacity: Int?)
    case generation(predicted: Int)
    case program(ProgramResponse)
}

struct ColdSnapshot: Sendable {
    let costs: ColdCosts
    let resident: Set<String>
    let blocks: Set<String>
    var alternatives: [ColdStartEstimate.Candidate] = []
    var dpCoarsePlan: TensorGraph.CoarsePlacementPlan? = nil

    func rank(
        resources: Resources, uses: Int, excluding: Set<String> = [],
        policy: AdaptationPolicy = .defaultForCurrentPlatform
    ) throws -> ColdStartEstimate {
        var result = try costs.rank(
            resources: resources, resident: resident, expectedUses: uses, excluding: excluding,
            residentBlocks: blocks, policy: policy)
        if !alternatives.isEmpty { result.unqualified = alternatives }
        if let dpCoarsePlan { result.dpCoarsePlan = dpCoarsePlan }
        return result
    }
}

protocol ColdStartSource: Sendable {
    var identity: PlanIdentity { get }
    var baseline: String { get }
    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot
    func checkColdRoute(_ id: String, for request: RequestClass, resources: Resources) async throws
}

extension TensorGraph: ColdStartSource {
    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot {
        guard scope == .request, request.phase == "forward", let rows = request.shape.first else {
            throw AdmissionFailure.unavailable
        }
        let costs = try cached ?? ColdCosts(self, request: request)
        let blocks = await residentBlocks(rows: rows)
        let dpPlan = try? dpCoarsePlacement(rows: rows)
        return ColdSnapshot(
            costs: costs, resident: residentRoutes(readyBlocks: blocks), blocks: blocks,
            dpCoarsePlan: dpPlan)
    }
}

public extension ModelHandle {
    /// Forecast a fixed forward shape without submitting any inference.
    /// For an image use its pixel count. Inputs and outputs remain NCHW.
    func estimatePlacement(
        rows: Int, expectedUses: Int = 1, resources: Resources = .current()
    ) async throws -> ColdStartEstimate {
        guard case .editable(let engine) = self else { throw AdaptiveError("expected a visible tensor graph") }
        guard rows <= engine.model.summary.maxRows else { throw AdmissionFailure.insufficientMemory }
        return try await engine.model.graph.estimatePlacement(
            rows: rows, expectedUses: expectedUses, resources: resources)
    }
}

/// A small engine-local ledger. It contains costs, counters and elapsed
/// service times only. Nothing here holds a caller's input or model result.
struct ColdHistory: Sendable {
    private(set) var completed = 0
    private(set) var reference = [Double]()
    private var recent = [Double]()
    private(set) var admitted: String?
    private(set) var declined: ColdStartStatus?
    private(set) var last: String?

    func coversCheck(_ forecast: ColdStartEstimate) -> Bool {
        guard let minimum = forecast.minimumUsesForCheck else { return false }
        return reference.count >= 3 && completed >= minimum
    }

    mutating func admit(_ name: String) {
        guard admitted != name else { return }
        admitted = name
        recent.removeAll()
    }

    mutating func releaseVeto() { declined = nil }

    mutating func decline(_ status: ColdStartStatus) {
        admitted = nil
        declined = status
        recent.removeAll()
    }

    mutating func observe(
        route: String, baseline: String, ms: Double, comparable: Bool = true, controlRatio: Double = 1
    ) {
        last = route
        guard comparable, ms > 0 && ms.isFinite else { return }
        completed = min(4096, completed + 1)
        if route == baseline {
            guard admitted == nil else { return }
            reference.append(ms)
            if reference.count > 5 { reference.removeFirst() }
        } else if route == admitted && reference.count >= 3 {
            recent.append(ms)
            if recent.count > 3 { recent.removeFirst() }
            // Only a veto. Production service times are not paired timings
            // and cannot nominate a different winner or infer energy.
            if recent.count == 3 && median(recent) >= median(reference) * controlRatio * 0.97 {
                decline(.regressed)
            }
        }
    }
}

/// No plan at all. Missing classes and rejected routes in a measured
/// plan remain authoritative. Never pool closed calls with interactive steps.
actor ColdStartRouter {
    private let source: any ColdStartSource
    private let readResources: @Sendable () -> Resources
    private let policy: AdaptationPolicy
    private struct Key: Hashable {
        let request: RequestClass
        let scope: ColdScope
    }
    private struct Entry {
        var cached: ColdCosts?
        var history = ColdHistory()
        var lengths = ContinuationHistory()
        var normalization: Int?
        var programTrial: ProgramTrial?
        var expertTrial: ExpertTrial?
        var stageTrial: EncoderDecoderTrial?
        var vetoStageSplit = false
        var vetoParallel = false
        var recentGPU = [Double]()
        var response: ProgramResponse?
        var reason: String?
    }
    private var entries = [Key: Entry]()
    private var order = [Key]()
    private var pending: Key?
    private var checks = 0

    init(
        _ source: any ColdStartSource, resources: @escaping @Sendable () -> Resources,
        policy: AdaptationPolicy = .defaultForCurrentPlatform
    ) {
        self.source = source
        self.readResources = resources
        self.policy = policy
    }

    func choose(
        _ request: RequestClass, goal: Goal, resources: Resources, allowed: Set<String>,
        scope: ColdScope = .request
    ) async throws -> Decision? {
        guard allowed.contains(source.baseline) else { return nil }
        let key = Key(request: request, scope: scope)
        // Cache structural work only. The source refreshes the admission
        // footprint and warm components before every decision.
        let planning: ColdScope
        if let observed = entries[key]?.response {
            planning = .program(observed)
        } else if source is TextWorkload, let expected = entries[key]?.lengths.remaining(after: 0) {
            planning = .generation(predicted: min(expected, request.expectedSteps))
        } else {
            planning = scope
        }
        guard let snapshot = try? await source.coldSnapshot(
            request, scope: planning, resources: resources, cached: entries[key]?.cached)
        else { return nil }
        try Task.checkCancellation()
        if entries[key] == nil {
            if order.count >= 8 {
                guard let i = order.firstIndex(where: { $0 != pending }) else { return nil }
                entries.removeValue(forKey: order.remove(at: i))
            }
            order.append(key)
            entries[key] = Entry()
        }
        entries[key]?.cached = snapshot.costs
        guard let history = entries[key]?.history else { return nil }
        // Once checked, do not rotate into a new unverified implementation
        // just because a longer reuse horizon amortizes more compilation.
        let menu = entries[key]?.expertTrial == nil && entries[key]?.stageTrial == nil
            ? history.admitted.map { allowed.intersection([$0, source.baseline]) } ?? allowed : allowed
        let excluded = Set(source.identity.routes.map(\.id)).subtracting(menu)
        guard let estimate = try? snapshot.rank(
            resources: resources, uses: max(1, history.completed), excluding: excluded, policy: policy)
        else { return nil }
        let proposal = estimate.recommendation
        var programTrial = entries[key]?.programTrial
        var expertTrial = entries[key]?.expertTrial
        var stageTrial = entries[key]?.stageTrial
        func decision(
            _ status: ColdStartStatus, _ reason: String, checkedRoute: String? = nil
        ) -> Decision {
            let actual = status == .admitted ? (checkedRoute ?? proposal.route) : source.baseline
            let prefix = goal == .performance ? "" : "power uncalibrated, using latency policy. "
            var result = Decision(
                route: actual, requested: goal, objective: .performance, calibrated: false,
                reason: prefix + reason, switched: history.last.map { $0 != actual } ?? false,
                estimatedMS: nil, estimatedMJ: nil)
            result.coldStart = estimate
            result.coldStatus = status
            result.programTrial = programTrial
            result.expertTrial = expertTrial
            result.encoderDecoderTrial = stageTrial
            return result
        }
        if let status = history.declined {
            if let reason = entries[key]?.reason { return decision(status, reason) }
            return decision(status, status == .regressed
                ? "analytical route did not improve recent service times" : "analytical route unavailable")
        }
        let powerMismatch = policy == .mobileAdaptive
            ? false
            : (resources.powerSource != source.identity.hardware.powerSource
                || resources.lowPower != source.identity.hardware.lowPower)
        if resources.pressure != 1 || resources.thermal >= 2 || resources.lowPower || powerMismatch {
            return decision(.constrained, "resource limits or power conditions preclude speculation")
        }
        if let model = source as? EncoderDecoder {
            var ready = snapshot.resident
            if stageTrial == nil {
                guard let offer = EncoderDecoderOffer(estimate, available: resources.available) else {
                    return decision(.reference, "no affordable encoder-decoder comparison")
                }
                guard history.reference.count >= 3, history.completed >= offer.minimumUses else {
                    return decision(.awaitingReuse, "reference until reuse covers a joint stage comparison")
                }
                guard pending == nil else { return decision(.checking, "another comparison is in progress") }
                guard checks < 8 else { return decision(.constrained, "automatic comparison budget exhausted") }
                pending = key
                checks += 1
                defer { pending = nil }
                do {
                    let result = try await model.compare(offer, request: request, current: readResources)
                    try Task.checkCancellation()
                    stageTrial = result
                    entries[key]?.stageTrial = result
                    ready = await model.residentRoutes(for: request)
                } catch is CancellationError {
                    throw CancellationError()
                } catch AdmissionFailure.busy {
                    checks -= 1
                    return decision(.constrained, "conditions changed during stage comparison")
                } catch {
                    try Task.checkCancellation()
                    entries[key]?.history.decline(.declined)
                    entries[key]?.reason = "encoder-decoder comparison or independent reference failed"
                    return decision(.declined, "encoder-decoder comparison or independent reference failed")
                }
            }
            guard let trial = stageTrial, let winner = trial.selected else {
                return decision(.reference, "no stable end-to-end gain over intact routes")
            }
            let live = readResources()
            guard live.permitsExploration(on: model.identity.hardware, policy: policy) else {
                return decision(.constrained, "conditions changed after stage comparison")
            }
            let feasible = Set((estimate.encoderDecoderCandidates ?? [])
                .filter { $0.peakBytes <= live.available }.map(\.route))
            let warm = ready.intersection(allowed).intersection(feasible)
            let veto = entries[key]?.vetoStageSplit ?? false
            guard let route = trial.choose(uses: history.completed, ready: warm, vetoSplit: veto) else {
                if veto && trial.singleDevice == nil {
                    return decision(.regressed, "mixed stages regressed against intact control")
                }
                if let minimum = trial.minimumUses, history.completed < minimum {
                    return decision(.awaitingReuse, "amortizing joint preparation and comparisons")
                }
                return decision(.constrained, "checked stage pair unavailable or no longer warm")
            }
            entries[key]?.history.admit(route)
            let split = route == winner && route != trial.singleDevice
            return decision(
                .admitted, split ? "mixed stages beat matched controls including handoff and KV"
                    : "using checked single-device encoder and decoder", checkedRoute: route)
        }
        let editable = source as? EditableModel
        if request.phase == "forward" || request.phase == StreamCompiler.phase,
            let graph = (source as? TensorGraph) ?? editable?.graph,
            expertTrial != nil || estimate.expertCandidates != nil
        {
            var ready = snapshot.resident
            if expertTrial == nil {
                guard let offer = ExpertOffer(estimate, available: resources.available) else {
                    return decision(.reference, "expert work does not cover dispatch and comparison costs")
                }
                guard history.reference.count >= 3, history.completed >= offer.minimumUses else {
                    return decision(.awaitingReuse, "reference until reuse warrants an expert comparison")
                }
                guard pending == nil else { return decision(.checking, "another comparison is in progress") }
                guard checks < 8, offer.peak <= resources.available / 4 else {
                    return decision(.constrained, "expert comparison budget unavailable")
                }
                pending = key
                checks += 1
                defer { pending = nil }
                do {
                    let result = try await graph.compareExperts(
                        offer, for: request, streaming: editable?.streaming, scope: scope, current: readResources)
                    try Task.checkCancellation()
                    expertTrial = result
                    entries[key]?.expertTrial = result
                    let refreshed = try await source.coldSnapshot(
                        request, scope: planning, resources: readResources(), cached: entries[key]?.cached)
                    ready = refreshed.resident
                    try Task.checkCancellation()
                } catch is CancellationError {
                    throw CancellationError()
                } catch AdmissionFailure.busy {
                    checks -= 1
                    return decision(.constrained, "conditions changed during expert comparison")
                } catch {
                    try Task.checkCancellation()
                    entries[key]?.history.decline(.declined)
                    entries[key]?.reason = "expert comparison or GPU control failed"
                    return decision(.declined, "expert comparison or GPU control failed")
                }
            }
            guard let trial = expertTrial, trial.selected != nil else {
                return decision(.reference, "no stable expert gain over intact controls")
            }
            let live = readResources()
            guard live.permitsExploration(on: source.identity.hardware, policy: policy) else {
                return decision(.constrained, "conditions changed after expert comparison")
            }
            let feasible = Set((estimate.expertCandidates ?? []).filter { $0.peakBytes <= live.available }.map(\.route))
            let warm = ready.intersection(allowed).intersection(feasible)
            let veto = entries[key]?.vetoParallel ?? false
            guard let route = trial.route(uses: history.completed, ready: warm, vetoParallel: veto) else {
                if veto && trial.gpuMinimumUses == nil { return decision(.regressed, "parallel expert latency regressed") }
                if let min = trial.minimumUses, history.completed < min {
                    return decision(.awaitingReuse, "expert setup and comparison have not been amortized")
                }
                return decision(.constrained, "checked expert specialization unavailable or no longer resident")
            }
            entries[key]?.history.admit(route)
            let reason = route == trial.parallel ? "parallel experts beat both intact controls"
                : (veto ? "parallel experts regressed, using checked GPU" : "using checked GPU expert route")
            return decision(.admitted, reason, checkedRoute: route)
        }
        if let model = source as? any ProgramSource, let search = model.exploration {
            if programTrial == nil {
                guard history.reference.count >= 3, history.completed >= 3 else {
                    return decision(.awaitingReuse, "reference until repeated requests warrant a program comparison")
                }
                guard pending == nil else { return decision(.checking, "another comparison is in progress") }
                guard checks < 8 else { return decision(.constrained, "automatic comparison budget exhausted") }
                pending = key
                defer { pending = nil }
                do {
                    let probe = try model.makeProbe(request, observed: entries[key]?.response)
                    checks += 1
                    let result = try await search.compare(
                        model, key: request, probe: probe, forecast: estimate, resources: resources,
                        current: readResources)
                    try Task.checkCancellation()
                    guard entries[key]?.history.declined == nil else {
                        return decision(.declined, "response changed during comparison")
                    }
                    entries[key]?.programTrial = result
                    programTrial = result
                } catch is CancellationError {
                    throw CancellationError()
                } catch ProbeFailure.unavailable {
                    checks -= 1
                    return decision(.constrained, ProbeFailure.unavailable.rawValue)
                } catch let failure as ProbeFailure {
                    try Task.checkCancellation()
                    entries[key]?.history.decline(.declined)
                    entries[key]?.reason = failure.rawValue
                    return decision(.declined, failure.rawValue)
                } catch {
                    try Task.checkCancellation()
                    entries[key]?.history.decline(.declined)
                    return decision(.declined, "unsupported generated inputs or unsuccessful program comparison")
                }
            }
            guard let trial = programTrial, let target = trial.selected,
                let minimum = trial.minimumUses else {
                return decision(.reference, "no stable program advantage after comparison")
            }
            let current = readResources()
            guard current.permitsExploration(on: model.identity.hardware, policy: policy),
                estimate.reference.peakBytes <= current.available / 4 else {
                return decision(.constrained, "resources changed after program comparison")
            }
            guard history.completed >= minimum else {
                return decision(.awaitingReuse, "estimated reuse does not yet cover specialization and comparison")
            }
            entries[key]?.history.admit(target)
            return decision(.admitted, "program passed generated comparisons and reuse gate", checkedRoute: target)
        }
        guard proposal.route != source.baseline else {
            return decision(.reference, estimate.reason)
        }
        if let known = history.admitted {
            guard known == proposal.route, snapshot.resident.contains(known) else {
                return decision(.constrained, "checked implementation no longer preferred or resident")
            }
            return decision(.admitted, "reusing numerically checked analytical route")
        }
        guard history.coversCheck(estimate) else {
            return decision(.awaitingReuse, "reference until reuse covers numerical checks")
        }
        guard pending == nil else { return decision(.checking, "another shape check is in progress") }
        guard checks < 8, max(proposal.peakBytes, estimate.reference.peakBytes) <= resources.available / 3 else {
            return decision(.constrained, "automatic check budget unavailable")
        }
        // No other route for this class can be promoted during this await.
        pending = key
        checks += 1
        defer { pending = nil }
        do {
            try await source.checkColdRoute(proposal.route, for: request, resources: resources)
            try Task.checkCancellation()
            let current = readResources()
            let powerStable = policy == .mobileAdaptive || current.powerSource == resources.powerSource
            guard current.thermal < 2, current.pressure == 1, !current.lowPower,
                powerStable, current.available >= proposal.peakBytes,
                let refreshed = try? await source.coldSnapshot(
                    request, scope: planning, resources: current, cached: entries[key]?.cached),
                refreshed.resident.contains(proposal.route)
            else {
                try Task.checkCancellation()
                return decision(.constrained, "resources or residency changed during numerical checks")
            }
            try Task.checkCancellation()
            entries[key]?.history.admit(proposal.route)
            return decision(.admitted, "analytical route passed two generated comparisons")
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            try Task.checkCancellation()
            entries[key]?.history.decline(.declined)
            return decision(.declined, "generated comparison or preparation failed")
        }
    }

    func observe(
        _ decision: Decision, for request: RequestClass, ms: Double, scope: ColdScope = .request,
        work: VariableWork? = nil, routingMS: Double = 0, response: ProgramResponse? = nil
    ) {
        guard let status = decision.coldStatus, request.phase != StreamCompiler.openPhase else { return }
        let key = Key(request: request, scope: scope)
        let comparable = status == .admitted || status == .reference || status == .awaitingReuse
        if let model = source as? any ProgramSource, model.exploration != nil,
            var entry = entries[key], entry.history.declined == nil {
            guard let response, entry.response == nil || entry.response == response else {
                entry.history.decline(.declined)
                entry.reason = ProbeFailure.unknownOutput.rawValue
                entries[key] = entry
                return
            }
            entry.response = response
            entries[key] = entry
        }
        var service = ms
        if source is TextWorkload, request.expectedSteps > 0 {
            guard comparable, var entry = entries[key] else { return }
            entry.lengths.record(work?.units ?? 0)
            if entry.normalization == nil, let n = entry.lengths.remaining(after: 0), n > 0 {
                entry.normalization = n
            }
            entries[key] = entry
            // Compare fixed work plus a common number of steps. A first
            // token stop informs the horizon but supplies no decode rate.
            guard decision.transfers == nil, let work, let n = entry.normalization,
                work.elapsedMS <= ms, routingMS >= 0, routingMS < work.elapsedMS else { return }
            // Keep the full cost in the receipt. A one-off routing probe
            // must not inflate the relative cost of the reference decoder.
            service = ms - work.elapsedMS + Double(n) * (work.elapsedMS - routingMS) / Double(work.units)
        }
        guard var entry = entries[key] else { return }
        if comparable, decision.route == entry.expertTrial?.gpu, service.isFinite, service > 0 {
            entry.recentGPU.append(service)
            if entry.recentGPU.count > 3 { entry.recentGPU.removeFirst() }
        }
        var ratio = 1.0
        if let trial = entry.expertTrial, decision.route == trial.parallel,
            let host = trial.samplesMS[trial.reference], let gpu = trial.samplesMS[trial.gpu],
            !host.isEmpty, !gpu.isEmpty
        {
            // Prefer a live GPU control when it amortized before the split.
            // Otherwise scale the host reference by the paired generated ratio.
            if entry.recentGPU.count == 3 && !entry.history.reference.isEmpty {
                ratio = min(1, median(entry.recentGPU) / median(entry.history.reference))
            } else {
                ratio = min(1, median(gpu) / median(host))
            }
        }
        if let trial = entry.stageTrial, decision.route == trial.selected, decision.route != trial.singleDevice,
            let control = trial.singleDevice, let times = trial.samplesMS[control],
            let host = trial.samplesMS[trial.reference], !host.isEmpty, !times.isEmpty {
            ratio = min(1, median(times) / median(host))
        }
        entry.history.observe(
            route: decision.route, baseline: source.baseline, ms: service, comparable: comparable,
            controlRatio: ratio)
        if entry.history.declined == .regressed, let trial = entry.stageTrial,
            decision.route == trial.selected, decision.route != trial.singleDevice {
            entry.vetoStageSplit = true
            entry.history.releaseVeto()
        }
        if entry.history.declined == .regressed, decision.route == entry.expertTrial?.parallel {
            entry.vetoParallel = true
            entry.history.releaseVeto()
        }
        entries[key] = entry
    }

    func failed(_ request: RequestClass, route: String, scope: ColdScope = .request) {
        let key = Key(request: request, scope: scope)
        if entries[key]?.history.admitted == route {
            entries[key]?.history.decline(.declined)
        }
    }
}

extension TensorGraph {
    /// Neither the probe generator nor this method accepts application data.
    /// Index columns are generated in their declared domains. Compare every
    /// output row, including near-zero rows, with the original host graph.
    func checkColdRoute(_ id: String, for request: RequestClass, resources: Resources) async throws {
        let reference = try await bind(request, route: baseline, resources: resources)
        let candidate = try await bind(request, route: id, resources: resources)
        let rows = request.shape[0]
        for pass in 0..<2 {
            try Task.checkCancellation()
            let x = try program.probe(rows: rows, pass: pass)
            let y = try await reference.run(x)
            let value = try await candidate.run(x)
            guard try value.tensor.worstRowError(to: y.tensor) < 0.005 else {
                throw AdaptiveError("analytical route disagrees with host")
            }
        }
    }
}

extension TensorProgram {
    func probe(rows: Int, pass: Int) throws -> Matrix {
        let count = try product([rows, inputWidth])
        try require(count <= (1 << 24), "generated input exceeds budget")
        var data = [Float](repeating: 0, count: count)
        var rng: UInt64 = pass == 0 ? 45_017 : 389_219
        if pass > 1 { rng &+= UInt64(pass) &* 0x9E3779B97F4A7C15 }
        for row in 0..<rows {
            if row.isMultiple(of: 64) { try Task.checkCancellation() }
            var i = row * inputWidth
            for port in inputs {
                if let mapping = indexMappings[port.name] {
                    rng = rng &* 6_364_136_223_846_793_005 &+ 1
                    let domain = mapping.domain
                    // All columns must come from the same raw value.
                    // Include both endpoints over the two comparisons.
                    let span = UInt64(domain.upper - domain.lower + 1)
                    let raw = row == 0 ? (pass.isMultiple(of: 2) ? domain.lower : domain.upper)
                        : domain.lower + Int64((rng >> 32) % span)
                    try mapping.write(raw, into: &data, at: i)
                    i += mapping.transforms.count
                    continue
                }
                for _ in 0..<port.width {
                    rng = rng &* 6_364_136_223_846_793_005 &+ 1
                    let u = Float(rng >> 40) / 16_777_216
                    data[i] = pass.isMultiple(of: 2) ? u * 2 - 1 : (u + 0.125) * 0.25
                    i += 1
                }
            }
        }
        return try Matrix(rows: rows, columns: inputWidth, data)
    }
}
