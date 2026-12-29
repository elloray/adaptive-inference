import Foundation

/// A short rolling empirical distribution. At a decode boundary we know
/// another row was requested. Eliminate shorter runs before taking a lower
/// quartile. Sparse tails cannot authorize speculation.
struct ContinuationHistory: Sendable {
    private(set) var lengths = [Int]()
    private(set) var completed = 0

    mutating func record(_ steps: Int) {
        guard steps >= 0 else { return }
        completed = min(4096, completed + 1)
        lengths.append(steps)
        if lengths.count > 16 { lengths.removeFirst() }
    }

    /// Only calls likely to reach this decision can repay its setup.
    func projectedUses(after steps: Int) -> Int {
        guard !lengths.isEmpty else { return 0 }
        let surviving = lengths.filter { $0 > steps }.count
        return completed * surviving / lengths.count
    }

    func remaining(after completed: Int, nextRequested: Bool = false) -> Int? {
        let eligible = lengths.filter { nextRequested ? $0 > completed : $0 >= completed }.sorted()
        guard eligible.count >= 3 else { return nil }
        return eligible[(eligible.count - 1) / 4] - completed
    }
}

extension Resources {
    func permitsExploration(
        on hardware: HardwareProfile,
        policy: AdaptationPolicy = .defaultForCurrentPlatform
    ) -> Bool {
        guard pressure == 1 && thermal < 2 && !lowPower else { return false }
        if policy == .mobileAdaptive { return true }
        return !hardware.lowPower && powerSource == hardware.powerSource
    }
}

/// A forecast concerns future decode rows only. Neither prefill time nor
/// an application's time between calls can make a transfer look cheaper.
public struct ContinuationDecision: Codable, Sendable {
    public let target: String
    public let remaining: Int
    public let logicalBytes: Int
    /// Core AI ports handed off as ordinary immutable inputs versus
    /// explicitly copied by Adaptive. These are logical payload sizes.
    public internal(set) var forwardedBytes, copiedBytes: Int?
    /// New destination reservations before the next feedback write.
    public internal(set) var additionalStateBytes: Int?
    public let estimatedMoveMS, estimatedSavingMS: Double
    public let amortizedCheckMS: Double
    /// Positive excess of the first resumed step over the target's
    /// ordinary step time. Included once in estimatedMoveMS.
    public internal(set) var resumeOverheadMS: Double?
    public internal(set) var afterSteps: Int?
    /// Logical state at the last priced boundary. Only the current prefix
    /// crosses devices. The larger value affects projected read work.
    public internal(set) var projectedBytes: Int?
    public internal(set) var sourceCapacity, targetCapacity: Int?
    public internal(set) var reason: String
    public internal(set) var movedMS: Double?

    var profitable: Bool {
        remaining > 0 && estimatedMoveMS.isFinite && estimatedMoveMS > 0
            && estimatedSavingMS.isFinite && estimatedSavingMS > 1.5 * estimatedMoveMS
    }
}

struct TransitionRates: Sendable {
    let route: String
    let hostMS, deviceMS, uploadMS, downloadMS: Double
    let uploadBytes, downloadBytes: Int
    let qualificationMS: Double
    var firstUploadStepMS = 0.0, firstDownloadStepMS = 0.0
    var outbound, inbound: ProgramTransport?

    func offer(
        toDevice: Bool, host: String, recent: [Double], remaining: Int, bytes: Int,
        uses: Int, observedMS: Double?, projectedBytes: Int? = nil, transport: ProgramTransport? = nil
    ) -> ContinuationDecision? {
        guard recent.count >= 3, recent.allSatisfy({ $0.isFinite && $0 > 0 }),
            remaining > 0, bytes > 0, uses > 0 else { return nil }
        let current = median(recent)
        // Longer live prefixes can also increase read work per output.
        // Do not extrapolate a cheap early decode unchanged to a long tail.
        let future = max(bytes, projectedBytes ?? bytes)
        let growth = max(1, Double(future) / Double(max(1, downloadBytes)))
        let next = (toDevice ? deviceMS : hostMS) * growth
        guard next > 0 && next.isFinite else { return nil }
        let size = toDevice ? uploadBytes : downloadBytes
        let fixed = toDevice ? uploadMS : downloadMS
        guard size > 0, fixed > 0 else { return nil }
        // A shared read still pays the measured fence and first resumed
        // call. Only scale the transfer by bytes Adaptive must materialize.
        // Do not price a newly required copy from a zero-copy qualification.
        let measured = toDevice ? outbound : inbound
        let ratio: Double
        switch (measured, transport) {
        case (nil, nil): ratio = Double(bytes) / Double(size)
        case (.some(let prior), .some(let actual)):
            guard prior.logical == size, actual.logical == bytes, prior.matches(actual) else { return nil }
            ratio = prior.copied > 0 ? Double(actual.copied) / Double(prior.copied) : 1
        default: return nil
        }
        let migration = max(observedMS ?? 0, fixed * max(1, ratio))
        let first = toDevice ? firstUploadStepMS : firstDownloadStepMS
        guard first >= 0, first.isFinite else { return nil }
        let resume = max(0, first - (toDevice ? deviceMS : hostMS))
        let saving = Double(remaining) * (current - 1.15 * next)
        let setup = toDevice ? qualificationMS / Double(uses) : 0
        let cost = migration + resume + setup
        return ContinuationDecision(
            target: toDevice ? route : host, remaining: remaining, logicalBytes: bytes,
            forwardedBytes: transport?.forwarded, copiedBytes: transport?.copied,
            additionalStateBytes: transport?.additional,
            estimatedMoveMS: cost, estimatedSavingMS: saving, amortizedCheckMS: setup,
            resumeOverheadMS: resume, projectedBytes: projectedBytes,
            reason: saving > 1.5 * cost ? "remaining work covers transfer and uncertainty"
                : "insufficient savings after state transfer")
    }
}

/// Request-local counters. Only counts, timings and route IDs escape the
/// session. A second transition can only return to the original owner.
struct OpenProgress: Sendable {
    var recent = [Double]()
    var transfers = [ContinuationDecision]()
    var moves: Int { transfers.count }
    var bytes = 0
    var elapsed = 0.0
    var priorMS: Double?
    var afterMS = 0.0
    var afterSteps = 0
    var last: ContinuationDecision?
    var nextCheck = 3
    private var lastCheck = 0
    var stopped = false

    func due(after steps: Int, atCapacity: Bool) -> Bool {
        !stopped && moves < 2 && recent.count >= 3
            && (steps >= nextCheck || (atCapacity && steps - lastCheck >= 3))
    }

    mutating func checked(after steps: Int) {
        lastCheck = steps
        nextCheck = steps + min(32, max(3, steps / 2))
    }

    mutating func completed(ms: Double) {
        if moves == 1 && ms > 0 && ms.isFinite {
            afterMS += ms
            afterSteps += 1
        }
        recent.append(ms)
        if recent.count > 5 { recent.removeFirst() }
    }

    mutating func moved(_ offer: ContinuationDecision, ms: Double, after steps: Int) {
        if moves == 0 && !recent.isEmpty { priorMS = median(recent) }
        var completed = offer
        completed.movedMS = ms
        last = completed
        transfers.append(completed)
        bytes += offer.logicalBytes
        elapsed += ms
        recent.removeAll()
        nextCheck = steps + 3
    }
}

protocol TransitionModel: Sendable {
    var baseline: String { get }
    var identity: PlanIdentity { get }
    var transitionCompiler: StreamCompiler? { get }
    func probeTransition(
        _ request: RequestClass, route: String, capacity: Int, resources: Resources
    ) async throws -> TransitionRates
}

actor OpenRouting {
    private nonisolated let readResources: @Sendable () -> Resources

    init(resources: @escaping @Sendable () -> Resources) { readResources = resources }

    struct Key: Hashable, Sendable {
        let request: RequestClass
        let limit: Int
    }
    private struct Entry {
        var history = ContinuationHistory()
        var rates: TransitionRates?
        var uploadMS: Double?
        var downloadMS: Double?
        var declined = false
        var losses = 0
    }
    private var entries = [Key: Entry]()
    private var order = [Key]()
    private var pending: Key?
    private var checks = 0

    func finish(_ key: Key, steps: Int, progress: OpenProgress) {
        if entries[key] == nil {
            if order.count == 8 {
                guard let i = order.firstIndex(where: { $0 != pending }) else { return }
                entries.removeValue(forKey: order.remove(at: i))
            }
            order.append(key)
            entries[key] = Entry()
        }
        entries[key]?.history.record(steps)
        if progress.moves == 1, let prior = progress.priorMS, var entry = entries[key] {
            // A stop immediately after switching still paid for the copy.
            // Treat a small gain as inconclusive and veto repeated losses.
            let expected = Double(progress.afterSteps) * prior
            let spent = progress.elapsed + progress.afterMS
            entry.losses = spent >= 0.97 * expected ? entry.losses + 1 : 0
            if entry.losses >= 2 { entry.declined = true }
            entries[key] = entry
        }
    }

    func moved(_ key: Key, returning: Bool, ms: Double) {
        if returning {
            entries[key]?.downloadMS = ms
            entries[key]?.declined = true
        } else {
            entries[key]?.uploadMS = ms
        }
    }

    func decline(_ key: Key) { entries[key]?.declined = true }

    /// Only scalar summaries enter the actor. The source and tentative
    /// destination remain local to the session that fences each append.
    nonisolated func reconsider(
        _ key: Key, model: any TransitionModel, state: StreamState, progress prior: OpenProgress
    ) async throws -> (StreamState, OpenProgress) {
        let done = state.position - key.request.shape[0]
        guard prior.due(after: done, atCapacity: state.position == state.capacity),
            let compiler = model.transitionCompiler else { return (state, prior) }
        var progress = prior
        progress.checked(after: done)
        guard var offer = try await self.offer(
            key, model: model, position: state.position, capacity: state.capacity,
            progress: progress, resources: readResources()) else { return (state, progress) }
        offer.afterSteps = done
        offer.sourceCapacity = state.capacity
        progress.last = offer
        let live = readResources()
        guard offer.profitable else { return (state, progress) }
        guard live.permitsExploration(on: model.identity.hardware) else {
            progress.last?.reason = "power or pressure changed before transfer"
            return (state, progress)
        }
        do {
            let start = ContinuousClock.now
            let returning = offer.target == model.baseline
            let next = try await compiler.move(
                state, to: returning ? "host" : offer.target, request: key.request, resources: live,
                through: state.position + offer.remaining)
            offer.targetCapacity = next.capacity
            try Task.checkCancellation()
            let ms = milliseconds(.now - start)
            progress.moved(offer, ms: ms, after: done)
            await moved(key, returning: returning, ms: ms)
            return (next, progress)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            try Task.checkCancellation()
            // Another session may be holding the overlap budget. Keep
            // the normal backoff, and allow a later boundary to retry.
            if case AdmissionFailure.insufficientMemory = error {
                progress.last?.reason = "insufficient headroom for destination, staging and growth"
                return (state, progress)
            }
            progress.last?.reason = "transfer failed before publication, retaining the current owner"
            progress.stopped = true
            if !(error is AdmissionFailure) { await decline(key) }
            return (state, progress)
        }
    }

    private func offer(
        _ key: Key, model: any TransitionModel, position: Int, capacity: Int, progress: OpenProgress,
        resources: Resources
    ) async throws -> ContinuationDecision? {
        let done = position - key.request.shape[0]
        let outbound = progress.moves == 0
        guard let entry = entries[key], !entry.declined || !outbound,
            let remaining = entry.history.remaining(after: done, nextRequested: true),
            let compiler = model.transitionCompiler, KVTransfer.supports(compiler.schema),
            resources.permitsExploration(on: model.identity.hardware),
            let layout = try? KVTransfer(schema: compiler.schema, position: position, capacity: capacity)
        else { return nil }
        let rates: TransitionRates
        if let ready = entry.rates {
            rates = ready
        } else {
            // Qualification competes with the work it is meant to save.
            // Avoid even preparing a candidate on tiny or infrequent tails.
            guard outbound, pending == nil, checks < 4, remaining >= 6,
                key.limit - key.request.shape[0] >= TransitionSamples.steps,
                progress.recent.count >= 3, median(progress.recent) * Double(remaining) >= 2,
                let route = compiler.continuationTarget else { return nil }
            pending = key
            checks += 1
            defer { pending = nil }
            do {
                rates = try await model.probeTransition(
                    key.request, route: route,
                    capacity: key.request.shape[0] + TransitionSamples.steps, resources: resources)
                try Task.checkCancellation()
                entries[key]?.rates = rates
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                try Task.checkCancellation()
                if !(error is AdmissionFailure) { entries[key]?.declined = true }
                return nil
            }
        }
        if outbound {
            let ready = await compiler.resident(key.request)
            guard ready.contains(rates.route), entries[key]?.declined == false else { return nil }
        }
        // Price at most one new allocation interval. Never rely on
        // savings after another, as yet unadmitted growth. A fixed window
        // naturally saturates even when absolute positions keep growing.
        let horizon = min(remaining, key.limit - position, max(capacity - position, compiler.chunkRows))
        guard horizon > 0, let future = try? KVTransfer(
            schema: compiler.schema, position: position + horizon - 1, capacity: max(capacity, position + horizon))
        else { return nil }
        return rates.offer(
            toDevice: outbound, host: model.baseline, recent: progress.recent,
            remaining: horizon, bytes: layout.bytes, uses: entry.history.projectedUses(after: done),
            observedMS: outbound ? entry.uploadMS : entry.downloadMS, projectedBytes: future.bytes)
    }
}
