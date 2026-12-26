import Foundation
import Synchronization

/// Shared live KV storage, in bytes. Admission is atomic across all sessions.
public final class MemoryBudget: Sendable {
    public let limit: Int
    private let used = Mutex(0)
    public var reserved: Int { used.withLock { $0 } }
    public var remaining: Int { used.withLock { limit - $0 } }

    /// Keep a lease alive for the lifetime of an application-owned allocation.
    /// The same budget can also cover native state and host-side KV pages.
    public final class Reservation: Sendable {
        private let owner: MemoryBudget
        public let bytes: Int

        fileprivate init(_ owner: MemoryBudget, bytes: Int) throws {
            try owner.acquire(bytes)
            self.owner = owner
            self.bytes = bytes
        }

        deinit { owner.release(bytes) }
    }

    public func reserve(_ bytes: Int) throws -> Reservation { try Reservation(self, bytes: bytes) }

    public init(bytes: Int) throws {
        try require(bytes >= 0, "negative memory budget")
        limit = bytes
    }

    func acquire(_ bytes: Int) throws {
        try used.withLock { count in
            guard bytes >= 0, bytes <= limit - count else { throw AdmissionFailure.insufficientMemory }
            count += bytes
        }
    }

    func release(_ bytes: Int) {
        used.withLock { count in
            precondition(bytes >= 0 && count >= bytes)
            count -= bytes
        }
    }
}

/// A capacity is a specialization of the page traversal, not a new token origin.
public struct PageKernel: Sendable {
    public let pageCount: Int
    public let attention: Attention
    public let pageSize: Int
    let spans: [Range<Int>]

    public init(pageCount: Int, pageSize: Int, attention: Attention) throws {
        _ = try product([pageCount, pageSize])
        try require(pageCount <= 65536, "excessive static page count")
        self.pageCount = pageCount
        self.attention = attention
        self.pageSize = pageSize
        self.spans = (0..<pageCount).map { $0 * pageSize..<($0 + 1) * pageSize }
    }
}

/// Each lane is token-major within a page. An append reserves its entire growth
/// before computing, then publishes the new length only after all copies finish.
public final class PagedKV: Sendable {
    private struct Page: Sendable {
        let id = UUID()
        var keys, values: [Float]
        init(elements: Int) {
            keys = [Float](repeating: 0, count: elements)
            values = [Float](repeating: 0, count: elements)
        }
    }
    private struct State: Sendable {
        var pages = [Page]()
        var length = 0
        var batch = 0
        var bytes = 0
        var valid = true
    }
    private let state = Mutex(State())
    public let budget: MemoryBudget
    public let attention: Attention
    public let pageSize, limit: Int
    public var length: Int { state.withLock { $0.length } }
    public var pageIDs: [UUID] { state.withLock { $0.pages.map(\.id) } }
    public var valid: Bool { state.withLock { $0.valid } }

    public init(attention: Attention, pageSize: Int, limit: Int, budget: MemoryBudget) throws {
        _ = try product([pageSize, attention.kvWidth, 8])
        try require(limit > 0, "invalid sequence limit")
        self.attention = attention
        self.pageSize = pageSize
        self.limit = limit
        self.budget = budget
    }
    deinit { budget.release(state.withLock { $0.bytes }) }

    public func reset() {
        state.withLock { live in
            let bytes = live.bytes
            live = State()
            budget.release(bytes)
        }
    }

    /// The caller can invalidate an entire multi-layer session after any partial write.
    public func invalidate() { state.withLock { $0.valid = false } }

    public func prefill(query: Matrix, key: Matrix, value: Matrix, batch: Int = 1) throws -> Matrix {
        try append(query, key, value, batch, replace: true, kernel: nil)
    }

    public func decode(
        query: Matrix, key: Matrix, value: Matrix, batch: Int = 1,
        kernel: PageKernel? = nil
    ) throws -> Matrix {
        try append(query, key, value, batch, replace: false, kernel: kernel)
    }

    private func append(
        _ q: Matrix, _ k: Matrix, _ v: Matrix, _ batch: Int,
        replace: Bool, kernel: PageKernel?
    ) throws -> Matrix {
        let g = attention
        try require(
            batch > 0 && q.rows.isMultiple(of: batch) && k.rows == q.rows && v.rows == q.rows
                && q.columns == g.queryWidth && k.columns == g.kvWidth && v.columns == g.kvWidth,
            "invalid KV append")
        let tokens = q.rows / batch
        let pageElements = try product([batch, pageSize, g.kvWidth])
        return try state.withLock { live in
            try require(
                replace || (live.valid && live.length > 0 && live.batch == batch),
                "prefill required before decode or batch change")
            let start = replace ? 0 : live.length
            try require(tokens <= limit - start, "KV capacity exceeded")
            let end = start + tokens, needed = (end - 1) / pageSize + 1
            if let kernel {
                try require(
                    kernel.pageSize == pageSize && kernel.attention == g && kernel.pageCount >= needed,
                    "page kernel does not cover the request")
            }
            let bytes = try product([needed, pageElements, 8])
            let extra = max(0, bytes - live.bytes)
            try budget.acquire(extra)
            var committed = false
            defer { if !committed { budget.release(extra) } }

            var output = [Float](repeating: 0, count: q.elements.count)
            let factor = 1 / sqrtf(Float(g.width))
            for lane in 0..<batch {
                for i in 0..<tokens {
                    for h in 0..<g.heads {
                        let j = ((lane * tokens + i) * g.heads + h) * g.width
                        let channel = (h / (g.heads / g.kvHeads)) * g.width
                        func part(_ keys: [Float], _ values: [Float], first: Int, count: Int) -> SoftmaxPartial
                        {
                            var partial = SoftmaxPartial(width: g.width)
                            for position in first..<(first + count) {
                                let kv = position * g.kvWidth + channel
                                var dot: Float = 0
                                for d in 0..<g.width { dot += q.elements[j + d] * keys[kv + d] }
                                partial.add(dot * factor, value: values, at: kv)
                            }
                            return partial
                        }
                        var all = SoftmaxPartial(width: g.width)
                        // Pages contain only the old prefix. A partial last page
                        // must not expose zero padding or the pending write slot.
                        if start > 0 {
                            for index in live.pages.indices {
                                let base = kernel?.spans[index].lowerBound ?? index * pageSize
                                let count = min(pageSize, start - base)
                                let page = live.pages[index]
                                all.merge(part(page.keys, page.values, first: lane * pageSize, count: count))
                            }
                        }
                        all.merge(part(k.elements, v.elements, first: lane * tokens, count: i + 1))
                        for d in 0..<g.width { output[j + d] = all.weighted[d] / all.sum }
                    }
                }
            }
            let result = try Matrix(rows: q.rows, columns: g.queryWidth, output)
            if replace { live.pages.removeAll() }
            while live.pages.count < needed { live.pages.append(Page(elements: pageElements)) }
            for b in 0..<batch {
                for i in 0..<tokens {
                    let p = (start + i) / pageSize
                    let dest = (b * pageSize + (start + i) % pageSize) * g.kvWidth
                    let src = (b * tokens + i) * g.kvWidth
                    for j in 0..<g.kvWidth {
                        live.pages[p].keys[dest + j] = k.elements[src + j]
                        live.pages[p].values[dest + j] = v.elements[src + j]
                    }
                }
            }
            if bytes < live.bytes { budget.release(live.bytes - bytes) }
            live.bytes = bytes
            live.length = end
            live.batch = batch
            live.valid = true
            committed = true
            return result
        }
    }
}

/// Routes each append at a token boundary. If the expected next graph is late,
/// a generic traversal uses the same pages and the same absolute positions.
public actor PageScheduler {
    public struct Step: Sendable {
        public let output: Matrix
        public let specialization: Int?
        public let length: Int
        public let elapsedMS: Double
    }

    private let cache: PreparationPool<Int, PageKernel>
    private let session: PagedKV
    private let build: @Sendable (Int) async throws -> PageKernel
    public private(set) var lead: Lookahead
    private var running = false
    public private(set) var lastPreparationError: String?

    public init(
        session: PagedKV, slots: Int = 3, lead: Lookahead,
        build: (@Sendable (Int) async throws -> PageKernel)? = nil
    ) throws {
        self.session = session
        self.lead = lead
        cache = try PreparationPool(capacity: slots)
        self.build =
            build ?? { try PageKernel(pageCount: $0, pageSize: session.pageSize, attention: session.attention) }
    }

    @discardableResult
    public func prepare(_ count: Int) async throws -> Task<PageKernel, Error> {
        let builder = build
        return try await cache.prewarm(count) { try await builder(count) }
    }

    public func step(query: Matrix, key: Matrix, value: Matrix, batch: Int = 1) async throws -> Step {
        guard !running else { throw AdmissionFailure.busy }
        running = true
        defer { running = false }
        let start = ContinuousClock.now
        let state = session
        try require(
            batch > 0 && query.rows.isMultiple(of: batch) && query.rows / batch <= state.limit - state.length,
            "invalid step extent")
        let extent = state.length + query.rows / batch
        let count = (extent - 1) / state.pageSize + 1
        let result = try await cache.withReady(count) { kernel in
            try state.decode(query: query, key: key, value: value, batch: batch, kernel: kernel)
        }
        let output = try result ?? state.decode(query: query, key: key, value: value, batch: batch)
        let ms = milliseconds(.now - start)
        try lead.record(build: await cache.preparationMS[count], step: max(ms, 1e-6))
        if result == nil { await schedule(count) }
        if (state.pageSize - extent % state.pageSize) % state.pageSize <= lead.tokens
            && count < (state.limit - 1) / state.pageSize + 1
        {
            await schedule(count + 1)
        }
        return Step(
            output: output, specialization: result == nil ? nil : count, length: state.length,
            elapsedMS: milliseconds(.now - start))
    }

    private func schedule(_ count: Int) async {
        do {
            let job = try await prepare(count)
            Task {
                do { _ = try await job.value } catch { lastPreparationError = String(describing: error) }
            }
        } catch { lastPreparationError = String(describing: error) }
    }
}
