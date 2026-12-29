import CoreAI
import Foundation

/// A system model stays intact. Only whole-function compute-unit masks
/// compete, using the same sample, plan and feedback policy as editable IR.
public struct CoreMLWorkload: Workload {
    public let identity: PlanIdentity
    public let baseline: String
    public let interface: CoreMLInterface
    public let loadFailures: [String: String]
    public let resident: Set<String>
    public var availableRoutes: Set<String> { resident }
    public var graphExecutions: [String: GraphExecution] { GraphExecution.functions(identity.routes) }
    let stateBudget: MemoryBudget
    private let handles: [String: CoreMLExecutor]

    public static func recognizes(_ url: URL) -> Bool {
        ["mlmodel", "mlpackage", "mlmodelc"].contains(url.pathExtension.lowercased())
    }

    init(
        _ info: CoreMLImport, selected: Set<String>? = nil, required: String? = nil,
        budget: MemoryBudget?, reusing prepared: CoreMLWorkload? = nil
    ) async throws {
        let all = Set(info.identity.routes.map(\.id))
        let required = required ?? info.baseline.rawValue
        let requested = selected ?? all
        try require(requested.contains(required) && requested.isSubset(of: all), "unavailable Core ML compute mask")
        try require(prepared == nil || prepared?.identity == info.identity, "changed Core ML candidates")
        var programs = [String: CoreMLExecutor]()
        var failures = [String: String]()
        for id in requested.sorted() {
            try Task.checkCancellation()
            if let ready = prepared?.handles[id] { programs[id] = ready; continue }
            guard let unit = Preference(rawValue: id) else { throw AdaptiveError("unknown Core ML preference") }
            do {
                programs[id] = try await CoreMLExecutor.prepare(info, on: unit)
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                guard id != required else { throw error }
                let failure = error as NSError
                failures[id] = "\(failure.domain) (\(failure.code))"
            }
        }
        try info.source.verify()
        try Task.checkCancellation()
        identity = info.identity
        baseline = info.baseline.rawValue
        interface = info.interface
        stateBudget = try budget ?? prepared?.stateBudget ?? MemoryBudget(bytes: Resources.current().available / 2)
        handles = programs
        loadFailures = failures
        resident = Set(programs.keys)
    }

    func stateOwner() throws -> CoreMLExecutor {
        guard !interface.states.isEmpty, let runner = handles[baseline] ?? (handles.count == 1 ? handles.values.first : nil)
        else { throw AdaptiveError("expected a stateful Core ML model with a single initial preference") }
        return runner
    }

    public func classify(_ input: FunctionInput) throws -> RequestClass { try interface.classify(input) }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        guard resident.contains(route) else { throw AdmissionFailure.unavailable }
        try interface.admit(request, budget: stateBudget, resources: resources)
    }

    public func bind(_ request: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<FunctionInput, [String: NDArray]>
    {
        try await admit(request, route: route, resources: resources)
        guard let runner = handles[route] else { throw AdmissionFailure.unavailable }
        return BoundRoute { try await runner.execute($0, expected: request, budget: self.stateBudget) }
    }

    public func execute(_ input: FunctionInput, route: String) async throws -> [String: NDArray] {
        let bound = try await bind(classify(input), route: route, resources: .current())
        return try await bound.run(input)
    }
}

extension Adaptive {
    static func tune(
        _ model: CoreMLWorkload, samples: TuningInputs, power: Calibrator.Meter?,
        preset: CalibrationPreset = .defaultForCurrentPlatform
    ) async throws -> Calibration {
        guard case .graph(let sets) = samples else { throw AdaptiveError("expected Core ML function samples") }
        return try await Calibrator.fit(model, sets: sets, preset: preset, power: power, excluded: model.loadFailures) {
            try TensorValues.equivalent($0, $1)
        }
    }

    static func openCoreML(_ root: URL, goal: Goal, options: LoadOptions) async throws -> ModelHandle {
        let info = try await CoreMLImport(at: root, options: options)
        let baseline = info.baseline.rawValue
        let mode = options.preference.map { ExecutionMode.fixed($0.rawValue) } ?? options.mode
        var warmed: CoreMLWorkload?
        let setup = try await options.enroll(root, identity: info.identity, baseline: baseline, mode: mode) { samples in
            let model = try await CoreMLWorkload(info, budget: options.stateBudget)
            warmed = model
            return try await tune(model, samples: samples, power: options.enrollmentPower, preset: options.calibrationPreset)
        }
        let selected: Set<String>
        let required: String
        if case .fixed(let id) = mode {
            selected = [id]
            required = id
        } else {
            selected = setup.plan?.qualified ?? [baseline]
            required = baseline
        }
        let model = try await CoreMLWorkload(
            info, selected: selected, required: required, budget: options.stateBudget, reusing: warmed)
        return try .coreML(setup.start(model, goal: goal, mode: mode, options: options, sample: LearningSample.graph))
    }
}
