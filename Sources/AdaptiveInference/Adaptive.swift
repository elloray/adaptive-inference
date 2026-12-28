import Foundation

/// Strongly retain the admitted implementation through the output fence.
/// The closure accepts individual requests and never captures a caller's input.
public struct BoundRoute<Input: Sendable, Output: Sendable>: Sendable {
    public let setupMS: Double
    public let run: @Sendable (Input) async throws -> Output

    public init(setupMS: Double = 0, run: @escaping @Sendable (Input) async throws -> Output) {
        self.setupMS = setupMS
        self.run = run
    }
}

/// A workload supplies legal routes and owns all model-specific interpretation.
/// A route is pinned from the first state write through the final output fence.
public protocol Workload: Sendable {
    associatedtype Input: Sendable
    associatedtype Output: Sendable
    var identity: PlanIdentity { get }
    var baseline: String { get }
    /// Opt in only for interchangeable implementations of one graph.
    /// A multi-stage workflow alone does not establish a graph partition.
    var graphExecutions: [String: GraphExecution] { get }
    var resident: Set<String> { get async }
    /// A compiled specialization may only be warm for one shape.
    func residentRoutes(for request: RequestClass) async -> Set<String>
    func bind(_ request: RequestClass, route: String, resources: Resources) async throws -> BoundRoute<Input, Output>
    var availableRoutes: Set<String> { get async }
    func available(for request: RequestClass) async -> Set<String>
    /// Optional timing shortlist during unmetered enrollment. Only qualified
    /// IDs may be returned and the reference must remain available.
    func calibrationRoutes(_ input: Input, candidates: Set<String>) async throws -> Set<String>
    /// Check readiness before any state writes. Only admission failures are retryable.
    func admit(_ request: RequestClass, route: String, resources: Resources) async throws
    /// A measured, repeatable part of an already completed request. The
    /// scheduler never needs a future output length to make a decision.
    func variableWork(_ output: Output) -> VariableWork?
    func classify(_ input: Input) throws -> RequestClass
    func execute(_ input: Input, route: String) async throws -> Output
}

public extension Workload {
    var graphExecutions: [String: GraphExecution] { [:] }
    func residentRoutes(for request: RequestClass) async -> Set<String> { await resident }
    func calibrationRoutes(_ input: Input, candidates: Set<String>) async throws -> Set<String> {
        candidates
    }
    func bind(_ request: RequestClass, route: String, resources: Resources) async throws -> BoundRoute<Input, Output> {
        try await admit(request, route: route, resources: resources)
        return BoundRoute { try await self.execute($0, route: route) }
    }
    func variableWork(_ output: Output) -> VariableWork? { nil }
    var availableRoutes: Set<String> { Set(identity.routes.map(\.id)) }
    func available(for request: RequestClass) async -> Set<String> { await availableRoutes }
    func admit(_ request: RequestClass, route: String, resources: Resources) async throws {}
}

/// Work with approximately proportional service time, e.g. completed
/// autoregressive steps. A zero-length run offers no per-unit observation.
public struct VariableWork: Sendable {
    public let units: Int
    public let elapsedMS: Double
    public init?(units: Int, elapsedMS: Double) {
        guard units > 0, elapsedMS.isFinite, elapsedMS > 0 else { return nil }
        self.units = units
        self.elapsedMS = elapsedMS
    }
}

/// Monotonic energy meter in millijoules, sampled around a completed execution.
/// Report nil if the sensor cannot currently supply a reliable value.
public typealias CumulativeEnergyMeter = @Sendable () -> Double?

public enum ExecutionMode: Sendable {
    case fixed(String)
    case frozen
    case dynamic
}

public struct Receipt: Codable, Sendable {
    public let decision: Decision
    /// How this engine acquired its plan. The decision still reports per-request coverage.
    public let planSource: PlanSource?
    public let request: RequestClass
    public let elapsedMS: Double
    public let schedulerMS: Double
    /// Service time on the same boundary as Calibrator.fit, excluding
    /// classification, admission, sensor reads and route selection.
    public let executionMS: Double?
    public let resources: Resources
    public let declined: [String: String]
    public let energyMJ: Double?
    /// Duration used by the online latency controller, if it consumed feedback.
    public let feedbackMS: Double?
}

public struct Inference<Output: Sendable>: Sendable {
    public let output: Output
    public let receipt: Receipt
}

/// The same controller is used for model adapters and user-supplied graphs.
public actor Engine<Model: Workload> {
    public nonisolated let model: Model
    public nonisolated let goal: Goal
    private let mode: ExecutionMode
    private var readingMeter = false
    private var cooldown = [RequestClass: [String: Int]]()
    private var repeated: (request: RequestClass, count: Int)?
    private var scheduler: Scheduler
    private let resources: @Sendable () -> Resources
    private let meter: CumulativeEnergyMeter?
    private let sharedPower: Calibrator.Meter?
    private var intervals = PowerIntervals()
    private var pendingPower: Task<Void, Never>?
    public nonisolated let planSource: PlanSource?
    private let completedReference: (@Sendable (Model.Input, RequestClass) async -> Void)?

    /// Optional meter returns a cumulative energy reading in mJ, or nil if unavailable.
    public init(
        _ model: Model, goal: Goal, mode: ExecutionMode = .dynamic, calibration: Calibration? = nil,
        resources: @escaping @Sendable () -> Resources = { .current() },
        meter: CumulativeEnergyMeter? = nil, sharedPower: Calibrator.Meter? = nil
    ) throws {
        try self.init(
            model, goal: goal, mode: mode, calibration: calibration, resources: resources,
            meter: meter, sharedPower: sharedPower, planSource: nil, completedReference: nil)
    }

    init(
        _ model: Model, goal: Goal, mode: ExecutionMode, calibration: Calibration?,
        resources: @escaping @Sendable () -> Resources = { .current() },
        meter: CumulativeEnergyMeter?, sharedPower: Calibrator.Meter?, planSource: PlanSource?,
        completedReference: (@Sendable (Model.Input, RequestClass) async -> Void)?
    ) throws {
        self.planSource = planSource
        self.completedReference = completedReference
        self.model = model
        self.goal = goal
        self.mode = mode
        self.resources = resources
        self.meter = meter
        let live: Bool
        switch mode {
        case .dynamic: live = true
        case .frozen: live = false
        case .fixed(let id):
            try require(model.identity.routes.contains { $0.id == id }, "unknown explicit route")
            live = false
        }
        try require(meter == nil || sharedPower == nil, "choose either cumulative or whole-chip feedback")
        self.sharedPower = live ? sharedPower : nil
        scheduler = try Scheduler(
            identity: model.identity, baseline: model.baseline,
            calibration: calibration, adaptive: live, graphExecutions: model.graphExecutions)
    }

    deinit { pendingPower?.cancel() }

    /// Wait only for a complete window already handed to the reader. A short
    /// or mixed interval can never be forced into an energy observation.
    public func powerFeedback() async -> PowerFeedback {
        await pendingPower?.value
        return intervals.status
    }

    private func interrupted(_ segment: PowerIntervals.Segment?) {
        guard let segment else { return }
        scheduler.observe(segment.decision, for: segment.request, ms: segment.service)
    }

    private func finishPower(
        _ decision: Decision, request: RequestClass, window: Calibrator.Window, power: Calibrator.Power?
    ) {
        defer { pendingPower = nil }
        let current = resources()
        let hardware = scheduler.identity.hardware
        guard current.powerSource == hardware.powerSource && current.lowPower == hardware.lowPower else {
            intervals.status.ignored += 1
            return
        }
        let update = scheduler.observeSharedPower(decision, for: request, window: window, power: power)
        intervals.status.record(update)
    }

    private func samplePower(
        _ decision: Decision, request: RequestClass, work: VariableWork?, date: Date,
        start: ContinuousClock.Instant, end: ContinuousClock.Instant
    ) {
        guard let sharedPower, pendingPower == nil else { return }
        guard !Task.isCancelled,
            scheduler.comparableWork(for: decision, request: request, work: work)
        else {
            interrupted(intervals.discard())
            return
        }
        let (dropped, window) = intervals.append(
            decision, request: request, date: date, until: Date(), start: start, end: end)
        interrupted(dropped)
        guard let window else { return }
        // The slow sensor is off the inference path. Keep at most one read
        // in flight, with no reference to the application input or result.
        pendingPower = Task(priority: .utility) { [weak self] in
            let reading = try? await sharedPower(window)
            guard !Task.isCancelled else { return }
            await self?.finishPower(decision, request: request, window: window, power: reading)
        }
    }

    /// A per-request objective reuses the loaded model and its measured plan.
    /// It does not mutate the default or retarget another request in flight.
    public func run(_ input: Model.Input, goal override: Goal? = nil) async throws -> Inference<Model.Output> {
        let goal = override ?? self.goal
        let start = ContinuousClock.now
        let request = try model.classify(input)
        let live = resources()
        guard !readingMeter else { throw AdmissionFailure.busy }
        readingMeter = meter != nil
        var completedRequest = false
        if sharedPower != nil { intervals.begin() }
        defer {
            readingMeter = false
            if sharedPower != nil {
                if !completedRequest { interrupted(intervals.discard()) }
                intervals.end()
            }
        }
        let decision: Decision
        let bound: BoundRoute<Model.Input, Model.Output>
        var allowed = await model.available(for: request)
        var declined = [String: String]()
        switch mode {
        case .fixed(let id):
            try require(allowed.contains(id), "explicit route is unavailable")
            bound = try await model.bind(request, route: id, resources: live)
            decision = Decision(
                route: id, requested: goal, objective: goal, calibrated: false,
                reason: "explicit route", switched: false, estimatedMS: nil, estimatedMJ: nil)
        case .dynamic, .frozen:
            for (id, remaining) in cooldown[request] ?? [:] where remaining > 0 {
                allowed.remove(id)
                declined[id] = "temporary admission backoff"
                cooldown[request]?[id] = remaining > 1 ? remaining - 1 : nil
            }
            if cooldown[request]?.isEmpty == true { cooldown.removeValue(forKey: request) }
            let resident = await model.residentRoutes(for: request)
            // Extrapolate only from consecutive completed calls of this shape.
            // No examples are retained and frozen plans stay deterministic.
            var expectedUses = 1
            if case .dynamic = mode, let repeated, repeated.request == request {
                expectedUses = repeated.count
            }
            while true {
                let proposal = try scheduler.propose(
                    request, goal: goal, resources: live, resident: resident, allowed: allowed,
                    expectedUses: expectedUses)
                let candidate = proposal.decision
                do {
                    let binding = try await model.bind(request, route: candidate.route, resources: live)
                    try Task.checkCancellation()
                    guard scheduler.accept(proposal) else { throw AdmissionFailure.unavailable }
                    bound = binding
                    decision = candidate
                    break
                } catch let failure as AdmissionFailure {
                    // With no matching evidence, the reference is the only
                    // safe implementation. A later request can try it again.
                    guard candidate.estimatedMS != nil else { throw failure }
                    declined[candidate.route] = String(describing: failure)
                    cooldown[request, default: [:]][candidate.route] = 3
                    allowed.remove(candidate.route)
                    guard !allowed.isEmpty else { throw failure }
                }
            }
        }
        try Task.checkCancellation()
        let ready = ContinuousClock.now
        let before = meter?()
        let windowStart =
            sharedPower != nil && decision.objective == .energy && decision.calibrated ? Date() : nil
        let submitted = ContinuousClock.now
        let result: Model.Output
        do {
            result = try await bound.run(input)
        } catch {
            // No replay of a partially submitted request. Resource failures can
            // exclude a route for the next request, input errors cannot.
            if error is ProgramFailure { scheduler.exclude(decision.route) }
            if error is RegionExecutionFailure, decision.estimatedMS != nil {
                cooldown[request, default: [:]][decision.route] = 3
            }
            throw error
        }
        let completed = ContinuousClock.now
        let elapsed = milliseconds(completed - start)
        let executionMS = milliseconds(completed - submitted)
        let energy: Double?
        if let before, let after = meter?(), before.isFinite, before >= 0, after.isFinite, after > before {
            energy = after - before
        } else {
            energy = nil
        }
        let work = model.variableWork(result)
        let feedback: Double?
        if let windowStart {
            samplePower(
                decision, request: request, work: work, date: windowStart, start: submitted, end: completed)
            feedback = nil
        } else {
            if sharedPower != nil { interrupted(intervals.discard()) }
            feedback = scheduler.observe(
                decision, for: request, ms: executionMS, mj: energy, work: work)
        }
        scheduler.recordCompletion(decision, for: request)
        if decision.graph != nil {
            let previous = repeated.flatMap { $0.request == request ? $0.count : nil } ?? 0
            repeated = (request, min(4096, previous + 1))
        } else {
            repeated = nil
        }
        completedRequest = true
        if let completedReference, decision.route == model.baseline,
            decision.estimatedMS == nil, !Task.isCancelled
        {
            await completedReference(input, request)
        }
        return Inference(
            output: result,
            receipt: Receipt(
                decision: decision, planSource: planSource, request: request,
                elapsedMS: elapsed, schedulerMS: milliseconds(ready - start), executionMS: executionMS,
                resources: live,
                declined: declined, energyMJ: energy, feedbackMS: feedback))
    }
}

public enum Adaptive {
    public static func load<W: Workload>(
        model: W, goal: Goal = .performance,
        mode: ExecutionMode = .dynamic,
        calibration: Calibration? = nil,
        meter: CumulativeEnergyMeter? = nil, sharedPower: Calibrator.Meter? = nil
    ) throws -> Engine<W> {
        try Engine(
            model, goal: goal, mode: mode, calibration: calibration, meter: meter, sharedPower: sharedPower)
    }
}
