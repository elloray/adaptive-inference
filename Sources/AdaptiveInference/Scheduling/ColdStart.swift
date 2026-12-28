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

    func rank(resources: Resources, uses: Int, excluding: Set<String> = []) throws -> ColdStartEstimate {
        var result = try costs.rank(
            resources: resources, resident: resident, expectedUses: uses, excluding: excluding,
            residentBlocks: blocks)
        if !alternatives.isEmpty { result.unqualified = alternatives }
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
        return ColdSnapshot(costs: costs, resident: residentRoutes(readyBlocks: blocks), blocks: blocks)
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

    mutating func decline(_ status: ColdStartStatus) {
        admitted = nil
        declined = status
        recent.removeAll()
    }

    mutating func observe(route: String, baseline: String, ms: Double, comparable: Bool = true) {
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
            if recent.count == 3 && median(recent) >= median(reference) * 0.97 {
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
        var response: ProgramResponse?
        var reason: String?
    }
    private var entries = [Key: Entry]()
    private var order = [Key]()
    private var pending: Key?
    private var checks = 0

    init(_ source: any ColdStartSource, resources: @escaping @Sendable () -> Resources) {
        self.source = source
        self.readResources = resources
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
        let menu = history.admitted.map { allowed.intersection([$0, source.baseline]) } ?? allowed
        let excluded = Set(source.identity.routes.map(\.id)).subtracting(menu)
        guard let estimate = try? snapshot.rank(
            resources: resources, uses: max(1, history.completed), excluding: excluded)
        else { return nil }
        let proposal = estimate.recommendation
        var programTrial = entries[key]?.programTrial
        func decision(
            _ status: ColdStartStatus, _ reason: String, programRoute: String? = nil
        ) -> Decision {
            let actual = status == .admitted ? (programRoute ?? proposal.route) : source.baseline
            let prefix = goal == .performance ? "" : "power uncalibrated, using latency policy. "
            var result = Decision(
                route: actual, requested: goal, objective: .performance, calibrated: false,
                reason: prefix + reason, switched: history.last.map { $0 != actual } ?? false,
                estimatedMS: nil, estimatedMJ: nil)
            result.coldStart = estimate
            result.coldStatus = status
            result.programTrial = programTrial
            return result
        }
        if let status = history.declined {
            if let reason = entries[key]?.reason { return decision(status, reason) }
            return decision(status, status == .regressed
                ? "analytical route did not improve recent service times" : "analytical route unavailable")
        }
        if resources.pressure != 1 || resources.thermal >= 2 || resources.lowPower
            || resources.powerSource != source.identity.hardware.powerSource
            || resources.lowPower != source.identity.hardware.lowPower
        {
            return decision(.constrained, "resource limits or power conditions preclude speculation")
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
            guard current.permitsExploration(on: model.identity.hardware),
                estimate.reference.peakBytes <= current.available / 4 else {
                return decision(.constrained, "resources changed after program comparison")
            }
            guard history.completed >= minimum else {
                return decision(.awaitingReuse, "estimated reuse does not yet cover specialization and comparison")
            }
            entries[key]?.history.admit(target)
            return decision(.admitted, "program passed generated comparisons and reuse gate", programRoute: target)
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
            guard current.thermal < 2, current.pressure == 1, !current.lowPower,
                current.powerSource == resources.powerSource, current.available >= proposal.peakBytes,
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
        entries[key]?.history.observe(
            route: decision.route, baseline: source.baseline, ms: service, comparable: comparable)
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
                    data[i] = pass == 0 ? u * 2 - 1 : (u + 0.125) * 0.25
                    i += 1
                }
            }
        }
        return try Matrix(rows: rows, columns: inputWidth, data)
    }
}
