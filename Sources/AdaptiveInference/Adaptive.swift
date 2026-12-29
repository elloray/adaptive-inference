import Foundation

/// Strongly retain the admitted implementation through the output fence.
/// The closure accepts individual requests and never captures a caller's input.
public struct BoundRoute<Input: Sendable, Output: Sendable>: Sendable {
    public let setupMS: Double
    public let run: @Sendable (Input) async throws -> Output
    // Diagnostics travel with this invocation, even if a different request
    // finishes while this actor is suspended. Never store "last run" counters.
    private let operation: @Sendable (Input, OpenRouting?) async throws -> (Output, TensorResidency?)

    func reported(_ input: Input, policy: OpenRouting? = nil) async throws -> (output: Output, residency: TensorResidency?) {
        try await operation(input, policy)
    }

    public init(setupMS: Double = 0, run: @escaping @Sendable (Input) async throws -> Output) {
        self.setupMS = setupMS
        self.run = run
        self.operation = { input, _ in (try await run(input), nil) }
    }

    init(
        reportingSetupMS: Double,
        operation: @escaping @Sendable (Input) async throws -> (output: Output, residency: TensorResidency?)
    ) {
        setupMS = reportingSetupMS
        self.operation = { input, _ in try await operation(input) }
        run = { input in try await operation(input).output }
    }

    init(
        adaptiveSetupMS: Double,
        operation: @escaping @Sendable (Input, OpenRouting?) async throws -> (Output, TensorResidency?)
    ) {
        setupMS = adaptiveSetupMS
        self.operation = operation
        run = { input in try await operation(input, nil).0 }
    }
}

/// A workload supplies legal routes and owns all model-specific interpretation.
/// State stays with its owner unless a qualified transfer completes at a step boundary.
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
    /// Optional independent control for qualification. The production baseline
    /// is still timed and must agree with this output for every example.
    func bindReference(_ request: RequestClass, resources: Resources) async throws -> BoundRoute<Input, Output>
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
    func bindReference(_ request: RequestClass, resources: Resources) async throws -> BoundRoute<Input, Output> {
        try await bind(request, route: baseline, resources: resources)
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
    /// Logical transfers visible to the tensor executor. Opaque programs
    /// return nil. A measured CPU path can report zero transfers.
    public let residency: TensorResidency?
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
    private let hasStageControls: Bool
    private var stageLengths = [RequestClass: ContinuationHistory]()
    private var scheduler: Scheduler
    private let coldRouter: ColdStartRouter?
    nonisolated let openRouting: OpenRouting?
    nonisolated let programRouting: ProgramRouting?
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
        meter: CumulativeEnergyMeter? = nil, sharedPower: Calibrator.Meter? = nil,
        policy: AdaptationPolicy = .defaultForCurrentPlatform
    ) throws {
        try self.init(
            model, goal: goal, mode: mode, calibration: calibration, resources: resources,
            meter: meter, sharedPower: sharedPower, planSource: nil, completedReference: nil,
            policy: policy)
    }

    init(
        _ model: Model, goal: Goal, mode: ExecutionMode, calibration: Calibration?,
        resources: @escaping @Sendable () -> Resources = { .current() },
        meter: CumulativeEnergyMeter?, sharedPower: Calibrator.Meter?, planSource: PlanSource?,
        completedReference: (@Sendable (Model.Input, RequestClass) async -> Void)?,
        allowColdChecks: Bool = true,
        policy: AdaptationPolicy = .defaultForCurrentPlatform
    ) throws {
        self.planSource = planSource
        hasStageControls = model.identity.routes.contains { $0.pairedControl != nil }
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
        if live, allowColdChecks, calibration == nil, completedReference == nil,
            planSource == nil || planSource == .baseline,
            let source = model as? any ColdStartSource
        {
            coldRouter = ColdStartRouter(source, resources: resources, policy: policy)
            openRouting = source is any TransitionModel ? OpenRouting(resources: resources) : nil
            if let core = source as? CoreWorkload, let search = core.exploration {
                programRouting = ProgramRouting(model: core, search: search, goal: goal, resources: resources)
            } else { programRouting = nil }
        } else {
            coldRouter = nil
            openRouting = nil
            programRouting = nil
        }
        scheduler = try Scheduler(
            identity: model.identity, baseline: model.baseline,
            calibration: calibration, adaptive: live, graphExecutions: model.graphExecutions,
            policy: policy)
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
        guard scheduler.policy == .mobileAdaptive
            || (current.powerSource == hardware.powerSource && current.lowPower == hardware.lowPower)
        else {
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

    /// Common admission for whole requests and interactive sessions. Candidate
    /// preparation may fail over before dispatch. No user operation runs here.
    private func select<Binding: Sendable>(
        _ request: RequestClass, goal: Goal, live: Resources, candidates: Set<String>,
        referenceReason: String? = nil, scope: ColdScope = .request,
        prepare: @Sendable (String) async throws -> Binding
    ) async throws -> (Decision, Binding, [String: String]) {
        let decision: Decision
        let bound: Binding
        var allowed = candidates
        var declined = [String: String]()
        switch mode {
        case .fixed(let id):
            try require(allowed.contains(id), "explicit route is unavailable")
            bound = try await prepare(id)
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
            if let coldRouter, scheduler.permits(model.baseline),
                let cold = try await coldRouter.choose(
                    request, goal: goal, resources: live, allowed: allowed, scope: scope)
            {
                do {
                    guard scheduler.permits(cold.route) else { throw AdmissionFailure.unavailable }
                    let binding = try await prepare(cold.route)
                    try Task.checkCancellation()
                    guard scheduler.permits(cold.route) else { throw AdmissionFailure.unavailable }
                    return (cold, binding, declined)
                } catch let failure as AdmissionFailure {
                    // A checked route can still be evicted or lose its
                    // workspace before binding. No user operation ran yet.
                    guard cold.route != model.baseline else { throw failure }
                    declined[cold.route] = String(describing: failure)
                    await coldRouter.failed(request, route: cold.route, scope: scope)
                    guard scheduler.permits(model.baseline) else { throw AdmissionFailure.unavailable }
                    let binding = try await prepare(model.baseline)
                    try Task.checkCancellation()
                    guard scheduler.permits(model.baseline) else { throw AdmissionFailure.unavailable }
                    var fallback = Decision(
                        route: model.baseline, requested: goal, objective: .performance, calibrated: false,
                        reason: "analytical route declined at admission", switched: !cold.switched,
                        estimatedMS: nil, estimatedMJ: nil)
                    fallback.coldStart = cold.coldStart
                    fallback.coldStatus = .declined
                    fallback.programTrial = cold.programTrial
                    fallback.expertTrial = cold.expertTrial
                    fallback.encoderDecoderTrial = cold.encoderDecoderTrial
                    return (fallback, binding, declined)
                }
            }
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
                    expectedUses: expectedUses, referenceReason: referenceReason)
                let candidate = proposal.decision
                do {
                    let binding = try await prepare(candidate.route)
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
        return (decision, bound, declined)
    }

    /// Never replay a submitted request. Input errors and cancellation do
    /// not disqualify an otherwise usable route.
    func executionFailed(
        _ error: any Error, decision: Decision, for request: RequestClass, scope: ColdScope = .request
    ) async {
        if error is ProgramFailure { scheduler.exclude(decision.route) }
        if error is RegionExecutionFailure, decision.estimatedMS != nil {
            cooldown[request, default: [:]][decision.route] = 3
        }
        if decision.coldStatus == .admitted && !(error is CancellationError) {
            await coldRouter?.failed(request, route: decision.route, scope: scope)
        }
    }

    private func recordCompletion(_ decision: Decision, for request: RequestClass) {
        scheduler.recordCompletion(decision, for: request)
        if decision.graph != nil || (hasStageControls && decision.estimatedMS != nil) {
            let previous = repeated.flatMap { $0.request == request ? $0.count : nil } ?? 0
            repeated = (request, min(4096, previous + 1))
        } else {
            repeated = nil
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
        let candidates = await model.available(for: request)
        let workload = self.model
        let (initial, bound, declined) = try await select(
            request, goal: goal, live: live, candidates: candidates
        ) { id in
            try await workload.bind(request, route: id, resources: live)
        }
        try Task.checkCancellation()
        var decision = initial
        let ready = ContinuousClock.now
        let before = meter?()
        let windowStart =
            sharedPower != nil && decision.objective == .energy && decision.calibrated ? Date() : nil
        let submitted = ContinuousClock.now
        let result: Model.Output
        let residency: TensorResidency?
        do {
            let adaptive = decision.route == model.baseline
                && (decision.coldStatus == .reference || decision.coldStatus == .awaitingReuse)
            (result, residency) = try await bound.reported(input, policy: adaptive ? openRouting : nil)
            if let generation = result as? Generation, !generation.transfers.isEmpty {
                decision.transfers = generation.transfers
            }
        } catch {
            await executionFailed(error, decision: decision, for: request)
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
        recordCompletion(decision, for: request)
        if decision.coldStatus != nil {
            let response = (model as? any ProgramSource)?.exploration == nil ? nil : ProgramResponse.describe(result)
            await coldRouter?.observe(
                decision, for: request, ms: executionMS, work: work,
                routingMS: (result as? Generation)?.routingMS ?? 0, response: response)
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
                declined: declined, energyMJ: energy, feedbackMS: feedback, residency: residency))
    }
}

extension Engine {
    // An interactive step is not a continuous whole-request meter window.
    // Exclude overlapping work on this engine and drop incomplete intervals
    // even if the step finished in the gap between two metered requests.
    nonisolated var tracksPower: Bool { meter != nil || sharedPower != nil }

    func duringInteractiveStep<T: Sendable>(
        _ operation: @Sendable () async throws -> T
    ) async throws -> T {
        guard !readingMeter else { throw AdmissionFailure.busy }
        readingMeter = meter != nil
        if sharedPower != nil {
            intervals.begin()
            interrupted(intervals.discard())
        }
        defer {
            readingMeter = false
            if sharedPower != nil { intervals.end() }
        }
        return try await operation()
    }
}

extension Engine where Model == EditableModel {
    func completedSequence(_ key: RequestClass, decision: Decision, elapsedMS: Double) async {
        guard case .dynamic = mode else { return }
        if decision.objective == .performance {
            _ = scheduler.observe(decision, for: key, ms: elapsedMS)
        }
        recordCompletion(decision, for: key)
        if decision.coldStatus != nil {
            await coldRouter?.observe(
                decision, for: key, ms: elapsedMS, scope: .session(capacity: key.shape[0] + key.expectedSteps))
        }
    }

    func streamResources() -> Resources { resources() }

    func beginSequence(
        _ key: RequestClass, capacity requested: Int?, goal override: Goal?
    ) async throws -> (Decision, StreamState, [String: String]) {
        guard let compiler = model.streaming, compiler.accepts(key) else {
            throw AdaptiveError("graph has no incremental execution contract")
        }
        let live = resources()
        guard requested != nil || key.phase == StreamCompiler.openPhase else {
            throw AdmissionFailure.unavailable
        }
        let fallback = key.phase == StreamCompiler.openPhase
            ? scheduler.continuationFallback(
                for: key, sourcePhase: StreamCompiler.phase,
                maximumSteps: (requested ?? compiler.maxRows) - key.shape[0])
            : nil
        // Filter on the minimum useful horizon. Each concrete placement
        // computes its own initial reservation after charging the workspace.
        let capacity = requested ?? (key.shape[0] + 1)
        let candidates = compiler.available(key, capacity: capacity, interactive: true)
        guard !candidates.isEmpty else { throw AdmissionFailure.insufficientMemory }
        return try await select(
            key, goal: override ?? goal, live: live, candidates: candidates, referenceReason: fallback,
            scope: .session(capacity: requested)
        ) { id in
            let binding = try await compiler.bind(
                key, route: id, capacity: capacity, resources: live, allowGrowth: requested == nil)
            return try binding.makeState()
        }
    }
}

public enum Adaptive {
    public static func load<W: Workload>(
        model: W, goal: Goal = .performance,
        mode: ExecutionMode = .dynamic,
        calibration: Calibration? = nil,
        meter: CumulativeEnergyMeter? = nil, sharedPower: Calibrator.Meter? = nil,
        policy: AdaptationPolicy = .defaultForCurrentPlatform
    ) throws -> Engine<W> {
        try Engine(
            model, goal: goal, mode: mode, calibration: calibration, meter: meter,
            sharedPower: sharedPower, policy: policy)
    }
}

extension Engine where Model == EncoderDecoder {
    /// Learn lengths, never feature values. An open request has a separate
    /// identity even if the current forecast happens to be exactly one step.
    func beginPair(_ prefix: RequestClass, expectedSteps: Int?, goal override: Goal?) async throws
        -> (RequestClass, Decision, EncoderDecoderBinding, [String: String])
    {
        let prompt = try model.shape(prefix).sequence.shape[0]
        guard let limit = model.decoder.summary.maxCollectedRows else { throw AdmissionFailure.unavailable }
        let open = expectedSteps == nil && prompt < limit
        let forecast = stageLengths[prefix]?.remaining(after: 0) ?? 1
        let initial = coldRouter == nil ? 0 : min(limit - prompt, max(1, forecast))
        var steps = open ? initial : (expectedSteps ?? 0)
        while true {
            try Task.checkCancellation()
            let key = RequestClass(
                open ? EncoderDecoder.openEntry : EncoderDecoder.entry, shape: prefix.shape, expectedSteps: steps)
            let shape = try model.shape(key)
            let live = resources()
            let available = await model.available(for: key)
            // An advisory horizon can shrink before submission. An explicit
            // capacity or placement is never silently replaced.
            let shrink = open && steps > 1
            if shrink && !available.contains(model.baseline) {
                steps = 1
                continue
            }
            guard !available.isEmpty else { throw AdmissionFailure.insufficientMemory }
            do {
                let fallback = open ? scheduler.continuationFallback(
                    for: key, sourcePhase: EncoderDecoder.entry, maximumSteps: limit - prompt) : nil
                let (decision, binding, declined) = try await select(
                    key, goal: override ?? goal, live: live, candidates: available, referenceReason: fallback,
                    scope: .session(capacity: open ? nil : shape.capacity)
                ) { id in
                    try await self.model.prepare(key, route: id, resources: live)
                }
                return (key, decision, binding, declined)
            } catch AdmissionFailure.insufficientMemory where shrink {
                steps = 1
            }
        }
    }

    func pairResources() -> Resources { resources() }

    func finishPair(_ key: RequestClass, decision: Decision, steps: Int) {
        guard case .dynamic = mode, key.phase == EncoderDecoder.openEntry else { return }
        guard coldRouter != nil else {
            // A single length cannot be compared to the mean of a mix.
            // Count reuse only for sequences covered by its measured bins.
            if decision.continuationMix?.bins.contains(where: { $0.source.expectedSteps == steps }) == true {
                recordCompletion(decision, for: key)
            }
            return
        }
        let prefix = RequestClass(EncoderDecoder.entry, shape: key.shape)
        if stageLengths[prefix] == nil, stageLengths.count >= 8, let victim = stageLengths.keys.first {
            stageLengths.removeValue(forKey: victim)
        }
        stageLengths[prefix, default: ContinuationHistory()].record(steps)
    }

    /// Inter-step think time never becomes execution latency or energy.
    /// Record exactly the prefix of work that the admission decision priced.
    func completedPair(_ key: RequestClass, decision: Decision, elapsedMS: Double, scope: ColdScope) async {
        guard case .dynamic = mode else { return }
        if decision.objective == .performance {
            _ = scheduler.observe(decision, for: key, ms: elapsedMS)
        }
        recordCompletion(decision, for: key)
        if decision.coldStatus != nil {
            await coldRouter?.observe(decision, for: key, ms: elapsedMS, scope: scope)
        }
    }
}
