import CoreAI
import Foundation

/// Unpaired service feedback can veto this result, never certify it as a
/// measurement of application data or an energy plan.
public struct ProgramTrial: Codable, Sendable {
    public let reference: String
    public let selected: String?
    public let mediansMS: [String: Double]
    public let rejected: [String: String]
    public let preparationAndChecksMS: Double
    public let minimumUses: Int?
    public let rounds: Int
    public internal(set) var hasIntegerInputs: Bool?
    public internal(set) var dynamicOutputBytes: Int?
    /// Safe generated ranges by qualified port, excluding any user
    /// override or sample values. Nothing is learned from tensor contents.
    public internal(set) var inferredIntegerInputs: [String: ProgramIntegerInput]?
    /// A separately timed first-entry / continuation candidate, if qualified.
    public internal(set) var phases: PhaseComparison?

    static func beats(_ candidate: [Double], _ control: [Double]) -> Bool {
        guard candidate.count >= 4, candidate.count == control.count,
            (candidate + control).allSatisfy({ $0.isFinite && $0 > 0 }) else { return false }
        let gains = zip(candidate, control).map { 1 - $0 / $1 }
        let middle = median(gains)
        let noise = median(gains.map { abs($0 - middle) })
        return gains.filter { $0 > 0 }.count * 4 >= 3 * gains.count && middle > max(0.10, 2 * noise)
    }
}

/// A single asset and a declared family use one qualification policy.
/// Only a family can explicitly nominate a different asset as equivalent.
protocol ProgramSource: OpaqueColdSource {
    var exploration: ProgramSearch? { get }
    var graphExecutions: [String: GraphExecution] { get }
    var composedEntry: String? { get }
    func classify(_ input: FunctionInput) throws -> RequestClass
    func makeProbe(_ key: RequestClass, observed: ProgramResponse?) throws -> ProgramProbe
}

extension CoreWorkload: ProgramSource {
    func makeProbe(_ key: RequestClass, observed: ProgramResponse?) throws -> ProgramProbe {
        try ProgramProbe(model: self, key: key, observed: observed)
    }
}

/// One model's optional, shape-qualified handles. The ordinary calibrated
/// route list never sees these bindings. A live call retains its own target
/// even if this bounded cache is evicted during a later request.
actor ProgramSearch {
    enum Target: Sendable {
        case program(Program)
        case path(GraphPipeline)

        func bind(model: any ProgramSource, request: RequestClass, resources: Resources) throws
            -> BoundRoute<FunctionInput, [String: NDArray]>
        {
            switch self {
            case .program(let program):
                if request.phase == NativeSequence.phase {
                    guard let model = model as? CoreWorkload, let sequence = model.declared else {
                        throw AdmissionFailure.unavailable
                    }
                    try sequence.admit(request, program: program, budget: model.stateBudget, resources: resources)
                    return BoundRoute { input in
                        try await sequence.execute(input, on: program, budget: model.stateBudget, expected: request)
                    }
                }
                return BoundRoute { input in
                    guard try model.classify(input) == request else { throw AdmissionFailure.unavailable }
                    return try await program.run(input.entry, inputs: input.tensors)
                }
            case .path(let path):
                guard path.accepts(request.shape), request.phase == "function/" + (model.composedEntry ?? "")
                else { throw AdmissionFailure.unavailable }
                return BoundRoute { input in
                    guard try model.classify(input) == request else { throw AdmissionFailure.unavailable }
                    return try await path.run(input)
                }
            }
        }
    }

    let asset: Artifact
    let store: ProgramStore
    var comparing = false
    var streamChecks = 0
    private var retained = [RequestClass: (String, Target)]()
    private var order = [RequestClass]()

    init(asset: Artifact, store: ProgramStore) {
        self.asset = asset
        self.store = store
    }

    func target(_ id: String, for key: RequestClass) -> Target? {
        guard let (route, target) = retained[key], id == route else { return nil }
        return target
    }

    /// Respect both local hardware availability and the importer's guarded
    /// menu. In particular a stateful slice update never reaches ANE or system.
    func alternatives(for model: CoreWorkload) -> [Preference] {
        let allowed = model.identity.hardware.preferences
        let routes = Set(model.identity.routes.map(\.id))
        return [Preference.gpu, .ane, .cpu].filter {
            allowed.contains($0) && routes.contains($0.rawValue) && $0.rawValue != model.baseline
        }
    }

    private func singleTargets(
        _ model: CoreWorkload, key: RequestClass, forecast: ColdStartEstimate,
        checkSupply: @Sendable () throws -> Void
    ) async throws -> ([String: Target], [String: String]) {
        let baseline = model.baseline
        let reference = try model.stateOwner()
        var programs = [baseline: reference]
        var loading = model.loading
        var targets: [String: Target] = [baseline: .program(reference)]
        var issues = [String: String]()
        for unit in alternatives(for: model) {
            try checkSupply()
            let id = unit.rawValue
            do {
                try asset.summary.checkRecurrent(on: unit)
                let pair = try await store.open(asset, preference: unit)
                programs[id] = pair.program
                loading[id] = pair.loading
                targets[id] = .program(pair.program)
            } catch is CancellationError { throw CancellationError() } catch {
                issues[id] = "specialization unavailable"
            }
        }
        // Only declared stateless compositions, at most one low-overhead
        // proposal per class. A mixed path must beat every intact control.
        if let entry = model.composedEntry, key.phase == "function/" + entry {
            for form in [GraphExecution.staged, .mixed] {
                let menu = (forecast.unqualified ?? []).filter { $0.execution == form }
                guard let first = menu.min(by: { $0.transfer < $1.transfer }),
                    let route = model.identity.routes.first(where: { $0.id == first.route })
                else { continue }
                if let path = try? GraphPipeline(entry: entry, route: route, programs: programs, loading: loading),
                    path.accepts(key.shape) { targets[first.route] = .path(path) }
                else { issues[first.route] = "incompatible composition" }
            }
        }
        return (targets, issues)
    }

    /// The caller serializes checks with other cold comparisons. Only a
    /// classified ABI and synthetic values enter this method.
    func compare(
        _ model: any ProgramSource, key: RequestClass, probe: ProgramProbe,
        forecast: ColdStartEstimate, resources: Resources,
        current: @escaping @Sendable () -> Resources
    ) async throws -> ProgramTrial {
        // Rotated order keeps at most eight sets of results until the
        // reference completes. Leave room for scratch and live sessions.
        let required = max(forecast.reference.peakBytes, 2 * probe.workingBytes)
        guard !comparing, resources.permitsExploration(on: model.identity.hardware),
            required <= resources.available / 8 else { throw ProbeFailure.unavailable }
        comparing = true
        defer { comparing = false }
        let start = ContinuousClock.now
        let baseline = model.baseline
        @Sendable func checkSupply() throws {
            try Task.checkCancellation()
            let live = current()
            guard live.permitsExploration(on: model.identity.hardware),
                required <= live.available / 8
            else { throw ProbeFailure.unavailable }
        }
        let first = try probe.input(pass: 0)
        let targets: [String: Target]
        var issues: [String: String]
        if let core = model as? CoreWorkload {
            (targets, issues) = try await singleTargets(core, key: key, forecast: forecast, checkSupply: checkSupply)
        } else if let family = model as? FamilyWorkload {
            (targets, issues) = try await family.probeTargets(
                key, output: probe.response, pool: store, check: checkSupply)
        } else { throw AdmissionFailure.unavailable }
        guard targets[baseline] != nil else { throw AdmissionFailure.unavailable }
        let rounds = 4
        var samples = [String: [Double]]()
        let names = targets.keys.sorted()
        for round in 0..<rounds {
            try checkSupply()
            let input = try round == 0 ? first : probe.input(pass: round)
            guard try model.classify(input) == key else { throw AdmissionFailure.unavailable }
            let shift = round % names.count
            let schedule = Array(names.dropFirst(shift)) + Array(names.prefix(shift))
            var outputs = [String: [String: NDArray]]()
            for id in schedule where issues[id] == nil {
                try checkSupply()
                guard let target = targets[id] else { continue }
                do {
                    let bound = try target.bind(model: model, request: key, resources: current())
                    let before = ContinuousClock.now
                    let value = try await bound.run(input)
                    let ms = milliseconds(.now - before)
                    guard ProgramResponse(value) == probe.response else { throw ProbeFailure.unknownOutput }
                    guard ms.isFinite, ms > 0 else { throw AdmissionFailure.unavailable }
                    outputs[id] = value
                    samples[id, default: []].append(ms)
                } catch is CancellationError { throw CancellationError() } catch {
                    if id == baseline { throw error }
                    issues[id] = "binding or execution failed"
                }
            }
            guard let truth = outputs[baseline] else { throw AdmissionFailure.unavailable }
            for (id, value) in outputs where id != baseline {
                if (try? ProgramResponse.matches(value, truth)) != true { issues[id] = "numerical disagreement" }
            }
        }
        try checkSupply()
        guard let host = samples[baseline], host.count == rounds else { throw AdmissionFailure.unavailable }
        let valid = names.filter { issues[$0] == nil && samples[$0]?.count == rounds }
        let forms = model.graphExecutions
        let passing = valid.filter { id in
            guard id != baseline, let times = samples[id], ProgramTrial.beats(times, host) else { return false }
            if forms[id] == .whole { return true }
            return valid.allSatisfy { other in
                guard forms[other] == .whole || (forms[id] == .mixed && forms[other] == .staged),
                    let control = samples[other] else { return true }
                return ProgramTrial.beats(times, control)
            }
        }
        for id in valid where id != baseline && !passing.contains(id) {
            issues[id] = "insufficient paired advantage over controls"
        }
        let medians = Dictionary(uniqueKeysWithValues: valid.map { ($0, median(samples[$0] ?? [])) })
        let elapsed = milliseconds(.now - start)
        let best = passing.min { (medians[$0] ?? .infinity) < (medians[$1] ?? .infinity) }
        var selected: String?
        var uses: Int?
        if let best, let target = targets[best], let price = medians[best] {
            let saving = median(host) - price
            let threshold = elapsed / saving
            if saving > 0, threshold.isFinite, threshold >= 0, threshold < 4096 {
                selected = best
                uses = max(3, Int(threshold) + 1)
                if retained[key] == nil {
                    if order.count >= 8 { retained.removeValue(forKey: order.removeFirst()) }
                    order.append(key)
                }
                retained[key] = (best, target)
            } else {
                issues[best] = "preparation cost exceeds the reuse horizon"
            }
        }
        return ProgramTrial(
            reference: baseline, selected: selected, mediansMS: medians, rejected: issues,
            preparationAndChecksMS: elapsed, minimumUses: uses, rounds: rounds,
            hasIntegerInputs: probe.hasIntegerInputs, dynamicOutputBytes: probe.dynamicOutputBytes,
            inferredIntegerInputs: probe.inferredIntegerInputs.isEmpty ? nil : probe.inferredIntegerInputs)
    }
}
