import CoreAI
import Foundation

/// A family of already qualified recurrent programs. Application-supplied
/// bindings translate a logical input into each program's public ports. A
/// stateful request receives exactly one program and one fresh session.
public struct SequenceWorkload<Input: Sendable, Value: Sendable>: Workload {
    public typealias Tensors = [String: NDArray]
    public struct Output: Sendable {
        public let value: Value
        public let prefillMS: Double
        public let decodeMS: [Double]
    }

    public struct Variant: Sendable {
        public let id: String
        public let artifact: Artifact
        public let unit: Preference
        public let contract: SequenceSession.Contract
        let supports: @Sendable (RequestClass) -> Bool
        let begin: @Sendable (Input) throws -> Tensors
        let next: @Sendable (Input, Int, Tensors) throws -> Tensors?
        let finish: @Sendable (Input, Int, Tensors) throws -> Value

        /// The zero-based step receives the previous outputs. Return nil for
        /// early termination. Recurrent and retained ports belong to the session.
        public init(
            id: String, artifact: Artifact, unit: Preference, contract: SequenceSession.Contract,
            supports: @escaping @Sendable (RequestClass) -> Bool = { _ in true },
            begin: @escaping @Sendable (Input) throws -> Tensors,
            next: @escaping @Sendable (Input, Int, Tensors) throws -> Tensors?,
            finish: @escaping @Sendable (Input, Int, Tensors) throws -> Value
        ) {
            self.id = id
            self.artifact = artifact
            self.unit = unit
            self.contract = contract
            self.supports = supports
            self.begin = begin
            self.next = next
            self.finish = finish
        }
    }

    public let identity: PlanIdentity
    public let baseline: String
    public let resident: Set<String>
    public var availableRoutes: Set<String> { resident }
    public let loading: [String: ProgramLoading]
    public let failures: [String: String]
    public let stateBytes: [String: Int]
    private let stateBudget: MemoryBudget?
    private let targets: [String: (Variant, Program)]
    private let requestClass: @Sendable (Input) throws -> RequestClass

    /// Version every binding, classifier and stop rule through revision.
    /// The plan additionally binds asset bytes, state ports and device choices.
    /// Qualify any experimental specialization in isolation before enrollment.
    public init(
        revision: String, baseline: String, variants: [Variant], store: ProgramStore? = nil,
        stateBudget: MemoryBudget? = nil, classify: @escaping @Sendable (Input) throws -> RequestClass
    ) async throws {
        try require(
            variants.contains { $0.id == baseline } && !revision.isEmpty, "no baseline or adapter revision")
        let sorted = variants.sorted { $0.id < $1.id }
        let signatures = sorted.map { spec in
            SequenceSignature(spec.id, spec.artifact.digest, spec.contract)
        }
        let digest = try Evidence.digest(Evidence.data(signatures))
        let routes = sorted.map { v in
            Route(
                v.id,
                stages: [
                    .init("prefill", on: .coreAI(v.unit), variant: v.contract.prefill),
                    .init("decode", on: .coreAI(v.unit), variant: v.contract.decode),
                ])
        }
        let plan = try PlanIdentity(model: digest, revision: revision, routes: routes)
        let programs = try store ?? ProgramStore()
        var handles = [String: (Variant, Program)]()
        var details = [String: ProgramLoading]()
        var rejected = [String: String]()
        var sizes = [String: Int]()
        for v in sorted {
            try Task.checkCancellation()
            do {
                guard plan.hardware.preferences.contains(v.unit) else { throw AdmissionFailure.unavailable }
                try v.artifact.summary.checkRecurrent(on: v.unit)
                let ready = try await programs.open(
                    v.artifact, preference: v.unit,
                    required: [v.contract.prefill, v.contract.decode])
                sizes[v.id] = try SequenceSession(program: ready.program, contract: v.contract).stateBytes
                details[v.id] = ready.loading
                handles[v.id] = (v, ready.program)
            } catch is CancellationError { throw CancellationError() } catch {
                if v.id == baseline { throw error }
                rejected[v.id] = String(describing: error)
            }
        }
        identity = plan
        self.baseline = baseline
        self.stateBudget = stateBudget
        self.stateBytes = sizes
        loading = details
        failures = rejected
        targets = handles
        resident = Set(handles.keys)
        requestClass = classify
    }

    public func classify(_ input: Input) throws -> RequestClass {
        let request = try requestClass(input)
        try require(
            !request.phase.isEmpty && request.expectedSteps >= 0 && request.shape.allSatisfy { $0 > 0 },
            "invalid recurrent request class")
        return request
    }

    public func available(for request: RequestClass) async -> Set<String> {
        resident.filter { id in
            guard let (v, _) = targets[id] else { return false }
            return request.expectedSteps <= v.contract.limit && v.supports(request)
        }
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        guard let stateBudget, let bytes = stateBytes[route] else { return }
        if bytes > stateBudget.remaining { throw AdmissionFailure.insufficientMemory }
    }

    public func variableWork(_ output: Output) -> VariableWork? {
        VariableWork(units: output.decodeMS.count, elapsedMS: output.decodeMS.reduce(0, +))
    }

    public func execute(_ input: Input, route: String) async throws -> Output {
        let key = try classify(input)
        guard let (v, program) = targets[route], key.expectedSteps <= v.contract.limit, v.supports(key)
        else { throw AdmissionFailure.unavailable }
        try Task.checkCancellation()
        let start = ContinuousClock.now
        let session = try SequenceSession(program: program, contract: v.contract, stateBudget: stateBudget)
        var current = try await session.prefill(v.begin(input))
        let initialMS = milliseconds(.now - start)
        var times = [Double]()
        for step in 0..<key.expectedSteps {
            try Task.checkCancellation()
            let tick = ContinuousClock.now
            guard let bindings = try v.next(input, step, current) else { break }
            current = try await session.decode(bindings)
            times.append(milliseconds(.now - tick))
        }
        let value = try v.finish(input, times.count, current)
        return Output(value: value, prefillMS: initialMS, decodeMS: times)
    }
}

/// Encode native names in sorted order. A Set's Codable order is not stable
/// across processes.
private struct SequenceSignature: Encodable {
    let id, asset, prefill, decode: String
    let links, retained: [String: String]
    let promptLinks: [String: String]?
    let native: [String]
    let zeroed: [String]?
    let stateShapes: [String: [Int]]?
    let limit: Int
    init(_ id: String, _ asset: String, _ contract: SequenceSession.Contract) {
        self.id = id
        self.asset = asset
        prefill = contract.prefill
        decode = contract.decode
        limit = contract.limit
        links = contract.links
        promptLinks = contract.promptLinks.isEmpty ? nil : contract.promptLinks
        retained = contract.retained
        native = contract.native.sorted()
        zeroed = contract.zeroed.isEmpty ? nil : contract.zeroed.sorted()
        stateShapes = contract.stateShapes.isEmpty ? nil : contract.stateShapes
    }
}

extension SequenceWorkload: OpaqueColdSource {
    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot {
        guard scope == .request else { throw AdmissionFailure.unavailable }
        let allowed = await available(for: request)
        var bills = [ColdCosts.Bill]()
        for id in allowed.sorted() {
            guard let (variant, program) = targets[id],
                let session = try? SequenceSession(program: program, contract: variant.contract),
                session.stateBytes <= (stateBudget?.remaining ?? Int.max),
                let cost = try? ProgramCosts.sequence(
                    program, session: session, route: id, steps: request.expectedSteps, collect: false)
            else { continue }
            bills.append(cost)
        }
        guard let reference = bills.first(where: { $0.route == baseline }) else {
            throw AdmissionFailure.unavailable
        }
        return ProgramCosts.snapshot(
            reference, hardware: identity.hardware, resources: resources,
            alternatives: bills.filter { $0.route != baseline })
    }
}
