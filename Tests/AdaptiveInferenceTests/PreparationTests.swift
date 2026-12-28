import Testing
@testable import AdaptiveInference

actor Counter {
    var value = 0
    func increment() -> Int { value += 1; return value }
}

@Test func preparationDeduplicatesAndUnpins() async throws {
    let pool = try PreparationPool<Int, Int>(capacity: 1)
    let count = Counter()
    let first = try await pool.prewarm(1) {
        try await Task.sleep(for: .milliseconds(20))
        return await count.increment()
    }
    let second = try await pool.prewarm(1) { await count.increment() }
    #expect(try await first.value == 1)
    #expect(try await second.value == 1)
    let item = try await pool.withValue(1, build: { 20 }) { value, source in
        #expect(source == .memory)
        await #expect(throws: AdmissionFailure.self) { try await pool.evict(1) }
        await #expect(throws: AdmissionFailure.self) { try await pool.prewarm(2) { 0 } }
        return value
    }
    #expect(item == 1)
    let next = try await pool.prewarm(2) { 30 }
    #expect(try await next.value == 30)
    #expect(await pool.ready(2))
    #expect(await pool.ready(1) == false)
    #expect(await pool.count == 1)
    #expect(try await pool.withReady(1) { $0 } == nil)
    #expect(try await pool.withReady(2) { $0 } == 30)
    let failure = try await pool.prewarm(3) { throw AdaptiveError("build failed") }
    await #expect(throws: AdaptiveError.self) { try await failure.value }
    let retry = try await pool.prewarm(3) { 42 }
    #expect(try await retry.value == 42)
    #expect(await pool.pendingCount == 0)
}

@Test func weightedPreparationReservesAllOrKeepsPriorEntries() async throws {
    let pool = try PreparationPool<Int, Int>(capacity: 4, budget: 10, cost: { $0 })
    for size in [3, 5] {
        _ = try await pool.withValue(size, build: { size }) { value, _ in value }
    }
    try await pool.withValue(5, build: { 0 }) { value, origin in
        #expect(value == 5 && origin == .memory)
        // Dropping 3 alone cannot fit 8 while 5 stays pinned.
        await #expect(throws: AdmissionFailure.self) {
            try await pool.withValue(8, build: { 8 }) { value, _ in value }
        }
        #expect(await pool.ready(3))
    }
    _ = try await pool.withValue(8, build: { 8 }) { value, _ in value }
    #expect(await pool.count == 1)
    #expect(await pool.ready(8))
    await #expect(throws: AdmissionFailure.self) {
        try await pool.withValue(11, build: { 11 }) { value, _ in value }
    }
    #expect(await pool.ready(8))
}
