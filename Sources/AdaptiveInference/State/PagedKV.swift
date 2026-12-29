import Accelerate
import Foundation
import Metal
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

/// Storage precision for paged KV caches. FP16 halves memory and bandwidth;
/// symmetric per-token-per-head INT8 cuts KV footprint by ~73% while keeping
/// online softmax accumulation in FP32.
public enum KVStoragePrecision: String, Codable, Hashable, CaseIterable, Sendable {
    case float32
    case float16
    case int8

    func bytesPerPlane(rows: Int, kvWidth: Int, kvHeads: Int) throws -> Int {
        switch self {
        case .float32: return try product([rows, kvWidth, 4])
        case .float16: return try product([rows, kvWidth, 2])
        case .int8:
            let data = try product([rows, kvWidth])
            let scales = try product([rows, kvHeads, 4])
            return data + scales
        }
    }
}

/// Each lane is token-major within a page. An append reserves its entire growth
/// before computing, then publishes the new length only after all copies finish.
public final class PagedKV: Sendable {
    private struct Page: Sendable {
        let id = UUID()
        var keysF32, valuesF32: [Float]
        var keysF16, valuesF16: [Float16]
        var keysI8, valuesI8: [Int8]
        var keyScales, valueScales: [Float]

        init(elements: Int, scaleCount: Int, precision: KVStoragePrecision) {
            switch precision {
            case .float32:
                keysF32 = [Float](repeating: 0, count: elements)
                valuesF32 = [Float](repeating: 0, count: elements)
                keysF16 = []; valuesF16 = []; keysI8 = []; valuesI8 = []
                keyScales = []; valueScales = []
            case .float16:
                keysF32 = []; valuesF32 = []
                keysF16 = [Float16](repeating: 0, count: elements)
                valuesF16 = [Float16](repeating: 0, count: elements)
                keysI8 = []; valuesI8 = []; keyScales = []; valueScales = []
            case .int8:
                keysF32 = []; valuesF32 = []; keysF16 = []; valuesF16 = []
                keysI8 = [Int8](repeating: 0, count: elements)
                valuesI8 = [Int8](repeating: 0, count: elements)
                keyScales = [Float](repeating: 0, count: scaleCount)
                valueScales = [Float](repeating: 0, count: scaleCount)
            }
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
    public let precision: KVStoragePrecision
    /// Absolute positions are never rebased. A local layer only retains the
    /// most recent window. Full-attention layers keep the entire prefix.
    public let window: Int?
    private var retained: Int { min(limit, window ?? limit) }
    public var length: Int { state.withLock { $0.length } }
    public var reservedBytes: Int { state.withLock { $0.bytes } }
    public var pageIDs: [UUID] { state.withLock { $0.pages.map(\.id) } }
    public var valid: Bool { state.withLock { $0.valid } }

    public init(
        attention: Attention, pageSize: Int, limit: Int, budget: MemoryBudget, window: Int? = nil,
        precision: KVStoragePrecision = .float32
    ) throws {
        _ = try product([pageSize, attention.kvWidth, 8])
        try require(limit > 0 && (window ?? 1) > 0, "invalid sequence limit or attention window")
        self.window = window
        self.attention = attention
        self.pageSize = pageSize
        self.limit = limit
        self.budget = budget
        self.precision = precision
    }
    deinit { budget.release(state.withLock { $0.bytes }) }

    public func reset() {
        state.withLock { live in
            let bytes = live.bytes
            live = State()
            budget.release(bytes)
        }
    }

    /// Exports retained single-lane KV rows (`[retainedRows * kvWidth]` FP32 each)
    /// for cross-device KV handoff (e.g., ANE prefill -> GPU decode).
    public func exportKV() throws -> (keys: [Float], values: [Float], rows: Int) {
        let g = attention
        let span = retained
        return try state.withLock { live in
            try require(live.valid && (live.batch <= 1 || live.length == 0), "KV export requires single-lane session")
            let retainedRows = min(live.length, span)
            guard retainedRows > 0 else { return ([], [], 0) }
            let count = try product([retainedRows, g.kvWidth])
            var outK = [Float](repeating: 0, count: count)
            var outV = [Float](repeating: 0, count: count)
            let first = live.length - retainedRows
            for i in 0..<retainedRows {
                let slot = (first + i) % span
                let p = slot / pageSize
                let rowIndex = slot % pageSize
                let src = rowIndex * g.kvWidth
                let dst = i * g.kvWidth
                switch precision {
                case .float32:
                    for j in 0..<g.kvWidth {
                        outK[dst + j] = live.pages[p].keysF32[src + j]
                        outV[dst + j] = live.pages[p].valuesF32[src + j]
                    }
                case .float16:
                    for j in 0..<g.kvWidth {
                        outK[dst + j] = Float(live.pages[p].keysF16[src + j])
                        outV[dst + j] = Float(live.pages[p].valuesF16[src + j])
                    }
                case .int8:
                    for h in 0..<g.kvHeads {
                        let scaleIdx = rowIndex * g.kvHeads + h
                        let ks = live.pages[p].keyScales[scaleIdx]
                        let vs = live.pages[p].valueScales[scaleIdx]
                        let hOff = h * g.width
                        for d in 0..<g.width {
                            outK[dst + hOff + d] = Float(live.pages[p].keysI8[src + hOff + d]) * ks
                            outV[dst + hOff + d] = Float(live.pages[p].valuesI8[src + hOff + d]) * vs
                        }
                    }
                }
            }
            return (outK, outV, retainedRows)
        }
    }

    /// A single stream stores physical slots in exactly the Metal ring's
    /// order. Copy the occupied part of each plane, skipping CPU page tails.
    func pack(into staging: any MTLBuffer, offset: Int, position: Int) throws {
        try require(precision == .float32, "float32 staging pack requires float32 PagedKV")
        let rowBytes = attention.kvWidth * 4
        let rows = min(position, retained)
        try state.withLock { live in
            guard live.valid, live.batch == 1, position > 0, live.length == position,
                offset >= 0, staging.length >= offset, rows <= (staging.length - offset) / 2 / rowBytes
            else { throw AdmissionFailure.unavailable }
            let target = staging.contents().advanced(by: offset)
            for start in stride(from: 0, to: rows, by: pageSize) {
                try Task.checkCancellation()
                let page = live.pages[start / pageSize]
                let n = min(pageSize, rows - start) * rowBytes
                _ = page.keysF32.withUnsafeBytes { memcpy(target.advanced(by: start * rowBytes), $0.baseAddress!, n) }
                _ = page.valuesF32.withUnsafeBytes {
                    memcpy(target.advanced(by: (rows + start) * rowBytes), $0.baseAddress!, n)
                }
            }
        }
    }

    /// Restore only into an unpublished, empty cache. The absolute cursor
    /// is retained even when the visible window has already wrapped.
    func unpack(from staging: any MTLBuffer, offset: Int, position: Int) throws {
        try require(precision == .float32, "float32 staging unpack requires float32 PagedKV")
        let rowBytes = attention.kvWidth * 4
        let rows = min(position, retained)
        guard position > 0, position <= limit, offset >= 0, staging.length >= offset,
            rows <= (staging.length - offset) / 2 / rowBytes else { throw AdmissionFailure.unavailable }
        let count = (rows - 1) / pageSize + 1
        let bytes = try product([count, pageSize, rowBytes, 2])
        try state.withLock { live in
            guard live.length == 0, live.valid else { throw AdmissionFailure.unavailable }
            try budget.acquire(bytes)
            var committed = false
            defer { if !committed { budget.release(bytes) } }
            var restored = [Page]()
            let source = staging.contents().advanced(by: offset)
            for start in stride(from: 0, to: rows, by: pageSize) {
                try Task.checkCancellation()
                var page = Page(elements: pageSize * attention.kvWidth, scaleCount: 0, precision: .float32)
                let n = min(pageSize, rows - start) * rowBytes
                _ = page.keysF32.withUnsafeMutableBytes { memcpy($0.baseAddress!, source.advanced(by: start * rowBytes), n) }
                _ = page.valuesF32.withUnsafeMutableBytes {
                    memcpy($0.baseAddress!, source.advanced(by: (rows + start) * rowBytes), n)
                }
                restored.append(page)
            }
            live = State(pages: restored, length: position, batch: 1, bytes: bytes, valid: true)
            committed = true
        }
    }

    /// The caller can invalidate an entire multi-layer session after any partial write.
    public func invalidate() { state.withLock { $0.valid = false } }

    /// Returns true if the cache can roll back to `newLength` in `O(1)` without
    /// losing tokens overwritten by a wrapped sliding-window ring buffer.
    public func canRollback(to newLength: Int) -> Bool {
        state.withLock { live in
            guard live.valid, newLength >= 0, newLength <= live.length else { return false }
            if newLength == live.length || newLength == 0 { return true }
            return live.length <= retained
        }
    }

    /// Rewinds the committed KV length to `newLength` in `O(1)` time for
    /// speculative decoding verification rollbacks, releasing any excess trailing
    /// pages back to the shared `MemoryBudget`.
    public func rollback(to newLength: Int) throws {
        try state.withLock { live in
            try require(live.valid && newLength >= 0 && newLength <= live.length, "invalid KV rollback target")
            if newLength == live.length { return }
            if newLength == 0 {
                let released = live.bytes
                live = State()
                budget.release(released)
                return
            }
            try require(
                live.length <= retained,
                "cannot roll back sliding-window KV cache after ring buffer wrap")
            let needed = (newLength - 1) / pageSize + 1
            if needed < live.pages.count {
                live.pages.removeSubrange(needed..<live.pages.count)
                let planeBytes = try precision.bytesPerPlane(
                    rows: try product([live.batch, pageSize]),
                    kvWidth: attention.kvWidth,
                    kvHeads: attention.kvHeads)
                let newBytes = try product([needed, planeBytes, 2])
                let released = max(0, live.bytes - newBytes)
                live.bytes = newBytes
                if released > 0 { budget.release(released) }
            }
            live.length = newLength
        }
    }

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
            let end = start + tokens, span = retained
            let needed = (min(end, span) - 1) / pageSize + 1
            if let kernel {
                try require(
                    kernel.pageSize == pageSize && kernel.attention == g && kernel.pageCount >= needed,
                    "page kernel does not cover the request")
            }
            let planeBytes = try precision.bytesPerPlane(
                rows: try product([batch, pageSize]), kvWidth: g.kvWidth, kvHeads: g.kvHeads)
            let bytes = try product([needed, planeBytes, 2])
            let extra = max(0, bytes - live.bytes)
            try budget.acquire(extra)
            var committed = false
            defer { if !committed { budget.release(extra) } }

            var output = [Float](repeating: 0, count: q.elements.count)
            let factor = 1 / sqrtf(Float(g.width))
            let headLen = vDSP_Length(g.width)
            var tmpKey = [Float](repeating: 0, count: g.width)
            var tmpValue = [Float](repeating: 0, count: g.width)
            for lane in 0..<batch {
                for i in 0..<tokens {
                    try Task.checkCancellation()
                    for h in 0..<g.heads {
                        let j = ((lane * tokens + i) * g.heads + h) * g.width
                        let kvHead = h / (g.heads / g.kvHeads)
                        let channel = kvHead * g.width
                        func accumulateFloat(
                            _ keys: [Float], _ values: [Float], first: Int, count: Int,
                            into partial: inout SoftmaxPartial
                        ) throws {
                            for position in first..<(first + count) {
                                let kv = position * g.kvWidth + channel
                                let score = try g.scaledScore(q.elements, at: j, keys, at: kv, factor: factor)
                                partial.add(score, value: values, at: kv)
                            }
                        }
                        func accumulatePage(
                            _ page: Page, first: Int, count: Int, into partial: inout SoftmaxPartial
                        ) throws {
                            switch precision {
                            case .float32:
                                try accumulateFloat(page.keysF32, page.valuesF32, first: first, count: count, into: &partial)
                            case .float16:
                                for position in first..<(first + count) {
                                    let kv = position * g.kvWidth + channel
                                    for d in 0..<g.width {
                                        tmpKey[d] = Float(page.keysF16[kv + d])
                                        tmpValue[d] = Float(page.valuesF16[kv + d])
                                    }
                                    var dot: Float = 0
                                    q.elements.withUnsafeBufferPointer { qp in
                                        tmpKey.withUnsafeBufferPointer { kp in
                                            vDSP_dotpr(qp.baseAddress! + j, 1, kp.baseAddress!, 1, &dot, headLen)
                                        }
                                    }
                                    let score = dot * factor
                                    try require(score.isFinite, "non-finite attention score")
                                    partial.add(score, value: tmpValue, at: 0)
                                }
                            case .int8:
                                for position in first..<(first + count) {
                                    let kv = position * g.kvWidth + channel
                                    let scaleIdx = position * g.kvHeads + kvHead
                                    let kScale = page.keyScales[scaleIdx]
                                    var vScale = page.valueScales[scaleIdx]
                                    page.keysI8.withUnsafeBufferPointer { kp in
                                        vDSP_vflt8(kp.baseAddress! + kv, 1, &tmpKey, 1, headLen)
                                    }
                                    page.valuesI8.withUnsafeBufferPointer { vp in
                                        vDSP_vflt8(vp.baseAddress! + kv, 1, &tmpValue, 1, headLen)
                                    }
                                    var dot: Float = 0
                                    q.elements.withUnsafeBufferPointer { qp in
                                        tmpKey.withUnsafeBufferPointer { kp in
                                            vDSP_dotpr(qp.baseAddress! + j, 1, kp.baseAddress!, 1, &dot, headLen)
                                        }
                                    }
                                    vDSP_vsmul(tmpValue, 1, &vScale, &tmpValue, 1, headLen)
                                    let score = dot * kScale * factor
                                    try require(score.isFinite, "non-finite attention score")
                                    partial.add(score, value: tmpValue, at: 0)
                                }
                            }
                        }
                        var all = SoftmaxPartial(width: g.width)
                        // Read the visible old prefix in chronological order.
                        // A wrap may split a page, even within a single query.
                        let first = max(0, start + i + 1 - span)
                        var cursor = first
                        while cursor < start {
                            let slot = cursor % span
                            let index = slot / pageSize
                            let base = kernel?.spans[index].lowerBound ?? index * pageSize
                            let offset = slot - base
                            let count = min(start - cursor, span - slot, pageSize - offset)
                            let page = live.pages[index]
                            // Carry one online reduction across old pages instead
                            // of allocating a new width-sized vector per page.
                            try accumulatePage(page, first: lane * pageSize + offset, count: count, into: &all)
                            cursor += count
                        }
                        let skip = max(0, first - start)
                        if all.sum == 0 {
                            try accumulateFloat(k.elements, v.elements, first: lane * tokens + skip, count: i + 1 - skip, into: &all)
                        } else {
                            var current = SoftmaxPartial(width: g.width)
                            try accumulateFloat(k.elements, v.elements, first: lane * tokens + skip, count: i + 1 - skip, into: &current)
                            all.merge(current)
                        }
                        var invSum = 1.0 / all.sum
                        output.withUnsafeMutableBufferPointer { op in
                            all.weighted.withUnsafeBufferPointer { wp in
                                vDSP_vsmul(wp.baseAddress!, 1, &invSum, op.baseAddress! + j, 1, headLen)
                            }
                        }
                    }
                }
            }
            let result = try Matrix(rows: q.rows, columns: g.queryWidth, output)
            try Task.checkCancellation()
            let scaleCount = try product([batch, pageSize, g.kvHeads])
            if replace { live.pages.removeAll() }
            while live.pages.count < needed {
                live.pages.append(Page(elements: pageElements, scaleCount: scaleCount, precision: precision))
            }
            for b in 0..<batch {
                for i in max(0, tokens - span)..<tokens {
                    let slot = (start + i) % span
                    let p = slot / pageSize
                    let rowIndex = b * pageSize + slot % pageSize
                    let dest = rowIndex * g.kvWidth
                    let src = (b * tokens + i) * g.kvWidth
                    switch precision {
                    case .float32:
                        for j in 0..<g.kvWidth {
                            live.pages[p].keysF32[dest + j] = k.elements[src + j]
                            live.pages[p].valuesF32[dest + j] = v.elements[src + j]
                        }
                    case .float16:
                        for j in 0..<g.kvWidth {
                            live.pages[p].keysF16[dest + j] = Float16(k.elements[src + j])
                            live.pages[p].valuesF16[dest + j] = Float16(v.elements[src + j])
                        }
                    case .int8:
                        for h in 0..<g.kvHeads {
                            let hOff = h * g.width
                            var maxK: Float = 0, maxV: Float = 0
                            k.elements.withUnsafeBufferPointer { kp in
                                vDSP_maxmgv(kp.baseAddress! + src + hOff, 1, &maxK, headLen)
                            }
                            v.elements.withUnsafeBufferPointer { vp in
                                vDSP_maxmgv(vp.baseAddress! + src + hOff, 1, &maxV, headLen)
                            }
                            let kScale = maxK > 0 ? maxK / 127.0 : 0
                            let vScale = maxV > 0 ? maxV / 127.0 : 0
                            let scaleIdx = rowIndex * g.kvHeads + h
                            live.pages[p].keyScales[scaleIdx] = kScale
                            live.pages[p].valueScales[scaleIdx] = vScale
                            let invK = kScale > 0 ? 1.0 / kScale : 0
                            let invV = vScale > 0 ? 1.0 / vScale : 0
                            for d in 0..<g.width {
                                live.pages[p].keysI8[dest + hOff + d] = Int8(
                                    max(-127, min(127, Int((k.elements[src + hOff + d] * invK).rounded()))))
                                live.pages[p].valuesI8[dest + hOff + d] = Int8(
                                    max(-127, min(127, Int((v.elements[src + hOff + d] * invV).rounded()))))
                            }
                        }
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
        let retained = min(extent, state.window ?? state.limit)
        let count = (retained - 1) / state.pageSize + 1
        let result = try await cache.withReady(count) { kernel in
            try state.decode(query: query, key: key, value: value, batch: batch, kernel: kernel)
        }
        let output = try result ?? state.decode(query: query, key: key, value: value, batch: batch)
        let ms = milliseconds(.now - start)
        try lead.record(build: await cache.preparationMS[count], step: max(ms, 1e-6))
        if result == nil { await schedule(count) }
        if (state.pageSize - extent % state.pageSize) % state.pageSize <= lead.tokens
            && count < (min(state.window ?? state.limit, state.limit) - 1) / state.pageSize + 1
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
