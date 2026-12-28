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
        store: ProgramStore?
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
        let workload = try await FamilyWorkload(
            family, selected: selected, required: required, store: store)
        return try .family(
            setup.start(
                workload, goal: goal, mode: options.mode, options: options, sample: LearningSample.graph))
    }
}

extension FamilyWorkload: OpaqueColdSource {
    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot {
        guard scope == .request, request.phase == "function/" + family.function,
            let original = targets[baseline], original.accepts(request.shape)
        else { throw AdmissionFailure.unavailable }
        return try ProgramCosts.snapshot(
            original.singleFunctionBill(baseline, shape: request.shape), hardware: identity.hardware, resources: resources)
    }
}
