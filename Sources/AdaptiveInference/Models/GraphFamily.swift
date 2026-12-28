import Foundation
import CoreAI

/// An optional package of equivalent, stateless Core AI functions. Physical
/// entry names may differ, for example after static shape specialization.
/// No candidate is selected automatically without a successful qualification.
public struct GraphFamily: Sendable {
    public static let filename = "adaptive-graph.json"

    public let identity: PlanIdentity
    public let function, baseline: String
    public let summaries: [ProgramSummary]
    let variants: [Variant]
    let assets: [String: Artifact]
    let inputs: [String]
    let outputs: Set<String>

    public init(at directory: URL, trustedDigest: String? = nil) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let bytes = try Data(contentsOf: AssetInventory.checkedURL(root, Self.filename))
        let digest = Evidence.digest(bytes)
        try require(trustedDigest == nil || trustedDigest == digest, "untrusted graph manifest")
        let manifest = try JSONDecoder().decode(Manifest.self, from: bytes)
        let hardware = HardwareProfile.current()
        let specs = try Self.expand(manifest, preferences: hardware.preferences)
        guard manifest.version == 1, !manifest.function.isEmpty,
            let reference = manifest.variants.first(where: { $0.id == manifest.baseline })
        else {
            throw AdaptiveError("invalid graph family or missing reference")
        }
        let routes = specs.map { v in
            let stages = v.steps.enumerated().map { index, step in
                Route.Stage(manifest.function + "/stage-\(index)", on: .coreAI(step.unit), variant: step.entry)
            }
            return Route(v.id, stages: stages)
        }
        identity = try PlanIdentity(
            model: digest, revision: "function-family-2", routes: routes, hardware: hardware)
        var verified = [String: Artifact](), descriptions = [String: ProgramSummary]()
        for spec in specs.flatMap({ $0.steps }) {
            guard spec.asset.hasSuffix(".aimodel") else { throw AdaptiveError("expected Core AI asset") }
            if let existing = verified[spec.asset] {
                try require(existing.digest == spec.digest, "conflicting asset digests")
            } else {
                let url = try AssetInventory.checkedURL(root, spec.asset, kind: .program)
                let artifact = try Artifact.open(url, expectedDigest: spec.digest)
                verified[spec.asset] = artifact
                descriptions[spec.asset] = artifact.summary
            }
        }
        guard let entry = descriptions[reference.asset]?.entries.first(where: { $0.name == reference.entry }),
            entry.states.isEmpty, !entry.inputs.isEmpty, !entry.outputs.isEmpty
        else {
            throw AdaptiveError("family requires a stateless, named reference function")
        }
        function = manifest.function
        baseline = manifest.baseline
        inputs = entry.inputs.sorted()
        outputs = Set(entry.outputs)
        assets = verified
        variants = specs
        summaries = descriptions.keys.sorted().compactMap { descriptions[$0] }
    }
}

/// Restrict calibration and execution to the subset of entries accepting this
/// exact request. Keep partial function failures local to the corresponding ID.
public struct FamilyWorkload: Workload {
    private let family: GraphFamily
    private let targets: [String: GraphPipeline]
    let exploration: ProgramSearch?
    private let probeRules: ProgramProbes
    var composedEntry: String? { entry }
    public var identity: PlanIdentity { family.identity }
    public var baseline: String { family.baseline }
    var entry: String { family.function }
    public let resident: Set<String>
    public var availableRoutes: Set<String> { resident }
    public var graphExecutions: [String: GraphExecution] {
        GraphExecution.functions(identity.routes)
    }
    public let failures: [String: String]
    public let loading: [String: [ProgramLoading]]

    init(
        _ family: GraphFamily, selected: Set<String>, required: String,
        store: ProgramStore?, explore: Bool = false, probeRules: ProgramProbes? = nil
    ) async throws {
        let pool = try store ?? ProgramStore()
        var live = [String: GraphPipeline](), failures = [String: String](),
            loading = [String: [ProgramLoading]]()
        for spec in family.variants where selected.contains(spec.id) {
            do {
                let target = try await GraphPipeline(family: family, spec: spec, pool: pool)
                live[spec.id] = target
                loading[spec.id] = target.loading
            } catch is CancellationError { throw CancellationError() } catch {
                if spec.id == required { throw error }
                failures[spec.id] = String(describing: error)
            }
        }
        try require(live[required] != nil, "requested family variant unavailable")
        if explore, required == family.baseline,
            let original = family.variants.first(where: { $0.id == required })?.steps.first,
            let asset = family.assets[original.asset],
            let rules = try? ProgramProbes.resolve(asset, override: probeRules) {
            self.probeRules = rules
            exploration = ProgramSearch(asset: asset, store: pool)
        } else {
            self.probeRules = ProgramProbes(inputs: [:])
            exploration = nil
        }
        self.family = family
        self.targets = live
        self.resident = Set(live.keys)
        self.failures = failures
        self.loading = loading
    }

    public func classify(_ input: FunctionInput) throws -> RequestClass {
        try require(
            input.entry == family.function && input.tensors.keys.sorted() == family.inputs,
            "incorrect logical function or graph family input")
        return try input.request(ordered: family.inputs)
    }

    public func available(for request: RequestClass) async -> Set<String> {
        resident.filter { targets[$0]?.accepts(request.shape) == true }
    }

    public func bind(_ request: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<FunctionInput, [String: NDArray]>
    {
        if let exploration, !resident.contains(route) {
            guard let target = await exploration.target(route, for: request) else {
                throw AdmissionFailure.unavailable
            }
            return try target.bind(model: self, request: request, resources: resources)
        }
        guard let path = targets[route], path.accepts(request.shape) else { throw AdmissionFailure.unavailable }
        return try ProgramSearch.Target.path(path).bind(model: self, request: request, resources: resources)
    }

    public func execute(_ input: FunctionInput, route: String) async throws -> [String: NDArray] {
        guard let target = targets[route] else { throw AdmissionFailure.unavailable }
        _ = try classify(input)
        return try await target.run(input)
    }
}

extension Adaptive {
    static func openFamily(_ root: URL, goal: Goal, options: LoadOptions) async throws -> ModelHandle {
        try require(options.preference == nil, "choose a registered family route")
        let family = try GraphFamily(at: root, trustedDigest: options.digest)
        let store = try options.programStore ?? ProgramStore()
        let setup = try await options.enroll(
            root, identity: family.identity, baseline: family.baseline, mode: options.mode
        ) {
            try await tune(
                family, samples: $0, store: store, power: options.enrollmentPower)
        }
        let selected: Set<String>, required: String
        if case .fixed(let id) = options.mode {
            selected = [id]
            required = id
        } else {
            required = family.baseline
            selected = setup.plan?.qualified ?? [required]
        }
        let explore: Bool
        if case .dynamic = options.mode, setup.source == .baseline, case .bundled = options.learning {
            explore = true
        } else { explore = false }
        let workload = try await FamilyWorkload(
            family, selected: selected, required: required, store: store,
            explore: explore, probeRules: options.programProbes)
        return try .family(
            setup.start(
                workload, goal: goal, mode: options.mode, options: options, sample: LearningSample.graph))
    }
}

extension FamilyWorkload: ProgramSource {
    func makeProbe(_ key: RequestClass, observed: ProgramResponse?) throws -> ProgramProbe {
        guard let call = targets[baseline]?.singleFunction,
            let spec = family.variants.first(where: { $0.id == baseline })?.steps.first,
            let asset = family.assets[spec.asset] else { throw AdmissionFailure.unavailable }
        return try ProgramProbe(
            program: call.program, key: key, observed: observed, sequence: nil,
            function: call.entry, names: family.inputs, probes: probeRules, operations: asset.summary.operations,
            singleEntry: asset.summary.entries.count == 1)
    }

    private struct Specialization: Hashable {
        let asset: String
        let preference: Preference
        init(_ step: GraphFamily.Step) {
            asset = step.asset
            preference = step.unit
        }
    }

    /// Keep a strict preparation budget. If all controls cannot be opened
    /// in this pass, only compare intact alternatives to the reference.
    func probeTargets(
        _ key: RequestClass, output: ProgramResponse, pool: ProgramStore, check: @Sendable () throws -> Void
    ) async throws -> ([String: ProgramSearch.Target], [String: String]) {
        guard let original = targets[baseline], original.accepts(key.shape) else {
            throw AdmissionFailure.unavailable
        }
        var result: [String: ProgramSearch.Target] = [baseline: .path(original)]
        var issues = [String: String]()
        let menu = family.variants.filter { $0.id != baseline }
        let distinct = Set(menu.flatMap { $0.steps.map(Specialization.init) })
        let limited = menu.count > 7 || distinct.count > 7 || menu.contains { $0.steps.count > 8 }
        var attempted = Set<Specialization>()
        var opened = [Specialization: GraphPipeline]()
        for spec in menu {
            try check()
            guard result.count < 8, let first = spec.steps.first, !limited || spec.steps.count == 1 else {
                issues[spec.id] = "outside bounded family comparison"
                continue
            }
            do {
                let path: GraphPipeline
                if spec.steps.count == 1 {
                    let unit = Specialization(first)
                    guard attempted.contains(unit) || attempted.count < 7 else {
                        issues[spec.id] = "outside family specialization budget"
                        continue
                    }
                    if let peer = opened[unit] {
                        path = try peer.sibling(first, in: family)
                    } else {
                        attempted.insert(unit)
                        path = try await GraphPipeline(family: family, spec: spec, pool: pool)
                        opened[unit] = path
                    }
                } else {
                    path = try await GraphPipeline(family: family, spec: spec, pool: pool)
                }
                guard path.accepts(key.shape), path.acceptsFamilyOutput(output) else {
                    issues[spec.id] = "different concrete input or output signature"
                    continue
                }
                result[spec.id] = .path(path)
            } catch is CancellationError { throw CancellationError() }
            catch { issues[spec.id] = "family entry unavailable" }
        }
        return (result, issues)
    }

    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot {
        let observed: ProgramResponse?
        switch scope {
        case .request: observed = nil
        case .program(let response): observed = response
        default: throw AdmissionFailure.unavailable
        }
        guard request.phase == "function/" + family.function,
            let original = targets[baseline], original.accepts(request.shape)
        else { throw AdmissionFailure.unavailable }
        return try ProgramCosts.snapshot(
            original.singleFunctionBill(baseline, shape: request.shape, observed: observed),
            hardware: identity.hardware, resources: resources)
    }
}
