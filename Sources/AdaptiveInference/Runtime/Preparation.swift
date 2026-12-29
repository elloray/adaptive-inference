import Foundation

public enum Reuse: String, Sendable, Codable {
    case prepared, joined, memory
}

/// Bounded single-flight preparation. An active lease never competes for eviction.
/// The work owns no request state, and a cancelled waiter cannot cancel a shared build.
public actor PreparationPool<Key: Hashable & Sendable, Value: Sendable> {
    private struct Entry {
        let task: Task<Value, Error>
        let id: UUID
        var accesses: UInt64
        var pins: Int
        var ready: Bool
    }

    private let capacity: Int
    private let parallelism: Int
    private let budget: Int
    private let cost: @Sendable (Key) -> Int
    private var running = 0
    private var queue = [CheckedContinuation<Void, Never>]()
    private var entries = [Key: Entry]()
    private var tick: UInt64 = 0
    public private(set) var preparationMS = [Key: Double]()

    public init(capacity: Int, parallelism: Int = 1) throws {
        try require(capacity > 0 && parallelism > 0 && parallelism <= capacity, "invalid preparation budget")
        self.capacity = capacity
        self.parallelism = parallelism
        budget = capacity
        cost = { _ in 1 }
    }

    /// Keep a complete specialization together. Count a pending build
    /// against the budget immediately, just like a ready entry.
    init(capacity: Int, budget: Int, cost: @escaping @Sendable (Key) -> Int) throws {
        try require(capacity > 0 && budget > 0, "invalid preparation budget")
        self.capacity = capacity
        self.parallelism = 1
        self.budget = budget
        self.cost = cost
    }

    public var count: Int { entries.count }
    public var pendingCount: Int { entries.values.filter { !$0.ready }.count }
    public func ready(_ key: Key) -> Bool { entries[key]?.ready == true }

    private func acquireSlot() async {
        if running < parallelism { running += 1 } else { await withCheckedContinuation { queue.append($0) } }
    }

    private func releaseSlot() {
        if queue.isEmpty { running -= 1 } else { queue.removeFirst().resume() }
    }

    private func reserve(_ key: Key, build: @escaping @Sendable () async throws -> Value) throws -> (
        Entry, Reuse
    ) {
        tick &+= 1
        if var item = entries[key] {
            item.accesses = tick
            item.pins += 1
            entries[key] = item
            return (item, item.ready ? .memory : .joined)
        }
        let required = cost(key)
        guard required >= 0 && required <= budget else { throw AdmissionFailure.insufficientMemory }
        var free = entries.keys.reduce(budget) { $0 - cost($1) }
        if entries.count >= capacity || free < required {
            let victims = entries.filter { $0.value.pins == 0 && $0.value.ready }
                .sorted { $0.value.accesses < $1.value.accesses }
            var count = 0
            while entries.count - count >= capacity || free < required {
                guard count < victims.count else { throw AdmissionFailure.busy }
                free += cost(victims[count].key)
                count += 1
            }
            // Only evict when the entire incoming specialization fits.
            for victim in victims.prefix(count) {
                entries.removeValue(forKey: victim.key)
                preparationMS.removeValue(forKey: victim.key)
            }
        }
        let id = UUID()
        let task = Task {
            await self.acquireSlot()
            defer { self.releaseSlot() }
            let started = ContinuousClock.now
            do {
                let value = try await build()
                self.preparationMS[key] = milliseconds(.now - started)
                self.entries[key]?.ready = true
                return value
            } catch {
                if self.entries[key]?.id == id { self.entries.removeValue(forKey: key) }
                throw error
            }
        }
        let item = Entry(task: task, id: id, accesses: tick, pins: 1, ready: false)
        entries[key] = item
        return (item, .prepared)
    }

    private func unpin(_ key: Key, _ id: UUID) {
        if entries[key]?.id == id { entries[key]?.pins -= 1 }
    }

    @discardableResult
    public func prewarm(_ key: Key, build: @escaping @Sendable () async throws -> Value) throws -> Task<
        Value, Error
    > {
        let (entry, _) = try reserve(key, build: build)
        unpin(key, entry.id)
        return entry.task
    }

    public func withValue<Result: Sendable>(
        _ key: Key,
        build: @escaping @Sendable () async throws -> Value,
        use: @Sendable (Value, Reuse) async throws -> Result
    ) async throws -> Result {
        let (item, source) = try reserve(key, build: build)
        defer { unpin(key, item.id) }
        let value = try await item.task.value
        try Task.checkCancellation()
        return try await use(value, source)
    }

    /// A late graph must never stall a decoding step that has a general implementation.
    public func withReady<Result: Sendable>(_ key: Key, use: @Sendable (Value) async throws -> Result)
        async throws -> Result?
    {
        guard var item = entries[key], item.ready else { return nil }
        tick &+= 1
        item.pins += 1
        item.accesses = tick
        entries[key] = item
        defer { unpin(key, item.id) }
        return try await use(item.task.value)
    }

    public func evict(_ key: Key) throws {
        guard let entry = entries[key] else { return }
        guard entry.pins == 0, entry.ready else { throw AdmissionFailure.busy }
        entries.removeValue(forKey: key)
        preparationMS.removeValue(forKey: key)
    }

    /// Drops every ready entry with zero active pins (used on iOS memory warnings).
    @discardableResult
    public func evictUnpinned() -> Int {
        let victims = entries.filter { $0.value.pins == 0 && $0.value.ready }.map(\.key)
        for key in victims {
            entries.removeValue(forKey: key)
            preparationMS.removeValue(forKey: key)
        }
        return victims.count
    }
}

/// May only be thrown before dispatch or mutation. Execution errors may not be replayed.
public enum AdmissionFailure: Error, Sendable {
    case busy
    case insufficientMemory
    case unavailable
    case specialization(domain: String, code: Int)
}

public struct Lookahead: Sendable {
    public private(set) var buildMS: Double
    public private(set) var stepMS: Double

    public init(buildMS: Double, stepMS: Double) throws {
        try require(buildMS.isFinite && buildMS >= 0 && stepMS.isFinite && stepMS > 0, "invalid lead times")
        self.buildMS = buildMS
        self.stepMS = stepMS
    }

    public mutating func record(build: Double?, step: Double) throws {
        try require(step.isFinite && step > 0, "invalid step duration")
        if let build {
            try require(build.isFinite && build >= 0, "invalid preparation duration")
            buildMS = 0.75 * buildMS + 0.25 * build
        }
        stepMS = 0.75 * stepMS + 0.25 * step
    }

    public var tokens: Int {
        let duration = ceil(buildMS / stepMS)
        return duration >= Double(Int.max - 1) ? Int.max : Int(duration) + 1
    }
}
