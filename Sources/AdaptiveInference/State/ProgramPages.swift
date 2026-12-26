import Foundation
import CoreAI

/// Single-stream attention using a family of previously qualified, read-only
/// Core AI functions. Only the session owns its explicit pages. Changing the
/// function at a token boundary never implies transferring native model state.
///
/// ABI: main(q, mask, p0, ..., pN) -> context. Float32 q and context have
/// [kvHeads, groups, width], mask has [1, 1, N * pageSize], and every page
/// has [pageSize, 2, kvWidth] in absolute sequence order.
public actor ProgramPages {
    public struct Step: Sendable {
        public let output: Matrix
        public let length: Int
        public let specialization: Int?
        public let elapsedMS: Double
        public let loadMS: Double?
    }

    private let g: Attention
    private let width, limit, pageBytes: Int
    private let budget: MemoryBudget
    private let store: ProgramStore
    private let family: [Int: Artifact]
    private let preference: Preference
    private var pages = [NDArray]()
    private var pending = Set<Int>()
    private var busy = false
    public private(set) var valid = false
    public private(set) var length = 0
    public private(set) var lead: Lookahead
    public private(set) var preparationErrors = [Int: String]()

    public init(
        attention: Attention, pageSize: Int, limit: Int, budget: MemoryBudget,
        family: [Int: Artifact], preference: Preference, store: ProgramStore, lead: Lookahead
    ) throws {
        pageBytes = try product([pageSize, 2, attention.kvWidth, 4])
        try require(
            limit > 0 && !family.isEmpty
                && family.allSatisfy {
                    $0.key > 0 && $0.key <= (limit - 1) / pageSize + 1 && $0.value.entries.contains("main")
                }, "invalid page family")
        self.g = attention
        self.width = pageSize
        self.limit = limit
        self.budget = budget
        self.family = family
        self.preference = preference
        self.store = store
        self.lead = lead
    }

    deinit { budget.release(pages.count * pageBytes) }

    public func reset() throws {
        guard !busy else { throw AdmissionFailure.busy }
        budget.release(pages.count * pageBytes)
        pages = []
        length = 0
        valid = false
    }

    @discardableResult
    public func prepare(_ count: Int) async throws -> Task<LoadedProgram, Error> {
        guard let asset = family[count] else { throw AdaptiveError("unknown page capacity") }
        return try await store.prewarm(asset, preference: preference, required: ["main"])
    }

    private func request(_ count: Int) {
        guard family[count] != nil, preparationErrors[count] == nil, pending.insert(count).inserted else {
            return
        }
        Task {
            defer { pending.remove(count) }
            do { _ = try await prepare(count).value } catch AdmissionFailure.busy { return } catch {
                preparationErrors[count] = String(describing: error)
            }
        }
    }

    private func ensureCapacity(_ n: Int) throws {
        let count = (n - 1) / width + 1
        if count <= pages.count { return }
        let bytes = try product([count - pages.count, pageBytes])
        try budget.acquire(bytes)
        let old = pages.count
        do {
            for _ in old..<count {
                let tensor = try NDArray([Float](repeating: 0, count: pageBytes / 4), [width, 2, g.kvWidth])
                try require(tensor.strides == [2 * g.kvWidth, g.kvWidth, 1], "expected dense page storage")
                pages.append(tensor)
            }
        } catch {
            pages.removeLast(pages.count - old)
            budget.release(bytes)
            throw error
        }
    }

    private func write(_ k: Matrix, _ v: Matrix, at position: Int) {
        let d = g.kvWidth
        for row in 0..<k.rows {
            let at = position + row
            let offset = at % width * 2 * d
            pages[at / width].mutableRawView().withUnsafeMutableBytes { base, _, _ in
                let p = base.assumingMemoryBound(to: Float.self)
                for j in 0..<d {
                    p[offset + j] = k.elements[row * d + j]
                    p[offset + d + j] = v.elements[row * d + j]
                }
            }
        }
    }

    public func prefill(query: Matrix, key: Matrix, value: Matrix) throws -> Matrix {
        guard !busy else { throw AdmissionFailure.busy }
        try require(key.rows == query.rows && query.rows <= limit, "invalid prefill extent")
        let out = try g.evaluate(
            query: query, key: key, value: value, causalOffset: 0, strategy: .init(tile: 128))
        try ensureCapacity(query.rows)
        let needed = (query.rows - 1) / width + 1
        if pages.count > needed {
            let delta = pages.count - needed
            pages.removeLast(delta)
            budget.release(delta * pageBytes)
        }
        // Clear any retained tail before publishing a replacement prompt.
        if query.rows % width != 0 {
            let offset = query.rows % width * 2 * g.kvWidth * 4
            _ = pages[needed - 1].mutableRawView().withUnsafeMutableBytes { base, _, _ in
                memset(base + offset, 0, pageBytes - offset)
            }
        }
        write(key, value, at: 0)
        length = query.rows
        valid = true
        request(needed)
        return out
    }

    /// The portable implementation reads the same pages when no matching
    /// specialization is ready. This path deliberately includes packing cost.
    private func portable(_ query: Matrix, length: Int) throws -> Matrix {
        var k = [Float](), v = [Float]()
        k.reserveCapacity(length * g.kvWidth)
        v.reserveCapacity(length * g.kvWidth)
        for (pageIndex, page) in pages.enumerated() {
            let values = try page.values(Float.self)
            for i in 0..<min(width, length - pageIndex * width) {
                let off = i * 2 * g.kvWidth
                k += values[off..<(off + g.kvWidth)]
                v += values[(off + g.kvWidth)..<(off + 2 * g.kvWidth)]
            }
        }
        return try g.evaluate(
            query: query, key: Matrix(rows: length, columns: g.kvWidth, k),
            value: Matrix(rows: length, columns: g.kvWidth, v))
    }

    public func decode(query: Matrix, key: Matrix, value: Matrix) async throws -> Step {
        guard !busy else { throw AdmissionFailure.busy }
        try require(
            valid && length < limit && query.rows == 1 && key.rows == 1 && value.rows == 1
                && query.columns == g.queryWidth && key.columns == g.kvWidth && value.columns == g.kvWidth,
            "invalid decode or missing prompt")
        busy = true
        defer { busy = false }
        let start = ContinuousClock.now
        let n = length + 1
        try Task.checkCancellation()
        try ensureCapacity(n)
        // This is a host write to an unpublished slot. The graph sees no
        // mutation and consumes the current K/V exactly once.
        valid = false
        write(key, value, at: length)
        let count = pages.count
        var hit: (Matrix, Double)?
        if let asset = family[count] {
            let view = pages
            let shape = [g.kvHeads, g.heads / g.kvHeads, g.width]
            let capacity = count * width
            hit = try await store.withReady(asset, preference: preference, required: ["main"]) { loaded in
                var args = Dictionary(
                    uniqueKeysWithValues: view.enumerated().map { ("p\($0.offset)", $0.element) })
                args["q"] = try NDArray(query.elements, shape)
                let mask = (0..<capacity).map { $0 < n ? Float(0) : -Float.infinity }
                args["mask"] = try NDArray(mask, [1, 1, capacity])
                let output = try await loaded.program.run("main", inputs: args)
                let values = try output.tensor("context").values(Float.self, shape: shape)
                return try (Matrix(rows: 1, columns: query.columns, values), loaded.loadMS)
            }
        }
        let output = try hit?.0 ?? portable(query, length: n)
        length = n
        valid = true
        try lead.record(build: hit?.1, step: max(milliseconds(.now - start), 1e-6))
        if hit == nil { request(count) }
        if (width - n % width) % width <= lead.tokens { request(count + 1) }
        return Step(
            output: output, length: n, specialization: hit == nil ? nil : count,
            elapsedMS: milliseconds(.now - start), loadMS: hit?.1)
    }

    /// Used only by tests to check that old page backing addresses did not change.
    func pageStorage() -> [UInt] {
        pages.map { page in page.rawView().withUnsafeBytes { base, _, _ in UInt(bitPattern: base) } }
    }
}
