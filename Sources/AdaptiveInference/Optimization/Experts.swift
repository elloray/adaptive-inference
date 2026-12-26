import Foundation

/// A sparse, routed linear layer with application-supplied immutable experts.
/// Request contents never enter the heat map. Placement is an explicit part of
/// a candidate, and this layer does not assume parallel execution is cheaper.
public actor ExpertLayer {
    public struct Output: Sendable {
        public let result: Matrix
        public let selected: [[Int]]
        public let used: [Int: Reuse]
        public let wallMS: Double
        public let mergeMS: Double
    }

    private struct Assignment: Sendable {
        let row: Int
        let weight: Float
    }
    private struct Slice: Sendable {
        let expert: Int
        let assignments: [Assignment]
        let value: Matrix
        let source: Reuse
    }

    private let gate: Matrix
    private let topK: Int
    private let outputWidth: Int
    private let pool: PreparationPool<Int, Matrix>
    private let placement: [ProjectionDevice]
    private let loader: @Sendable (Int) async throws -> Matrix
    private var heat: [Double]
    private let slots: Int
    private var running = false

    public init(
        gate: Matrix, k: Int, outputWidth: Int, slots: Int,
        placement: [ProjectionDevice], load: @escaping @Sendable (Int) async throws -> Matrix
    ) throws {
        try require(
            k > 0 && k <= gate.rows && slots >= k && outputWidth > 0 && placement.count == gate.rows,
            "invalid expert layer")
        self.gate = gate
        self.topK = k
        self.outputWidth = outputWidth
        self.placement = placement
        self.loader = load
        self.slots = slots
        self.pool = try PreparationPool(capacity: slots, parallelism: min(slots, 4))
        heat = [Double](repeating: 0, count: gate.rows)
    }

    public func warmHottest(limit: Int) async throws -> [Int] {
        try require((0...slots).contains(limit), "prefetch limit exceeds budget")
        let order = heat.indices.filter { heat[$0] > 0 }.sorted {
            heat[$0] == heat[$1] ? $0 < $1 : heat[$0] > heat[$1]
        }
        let loader = self.loader
        var tasks = [Task<Matrix, Error>]()
        for index in order.prefix(limit) {
            let item = try await pool.prewarm(index) { try await loader(index) }
            tasks.append(item)
        }
        for item in tasks { _ = try await item.value }
        return Array(order.prefix(limit))
    }

    public func run(_ input: Matrix) async throws -> Output {
        guard !running else { throw AdmissionFailure.busy }
        running = true
        defer { running = false }
        let start = ContinuousClock.now
        let scores = try ProjectionDevice.cpu.project(input, weights: gate)
        var groups = [Int: [Assignment]](), selected = [[Int]]()
        for row in 0..<scores.rows {
            let offset = row * scores.columns
            let ids = (0..<gate.rows).sorted { a, b in
                let l = scores.elements[offset + a], r = scores.elements[offset + b]
                return l == r ? a < b : l > r
            }.prefix(topK)
            let maximum = scores.elements[offset + ids.first!]
            let raw = ids.map { expf(scores.elements[offset + $0] - maximum) }
            let total = raw.reduce(0, +)
            for (id, mass) in zip(ids, raw) {
                groups[id, default: []].append(Assignment(row: row, weight: mass / total))
            }
            selected.append(Array(ids))
        }
        let keys = groups.keys.sorted()
        var completed = [Slice]()
        let pool = self.pool, loader = self.loader, width = outputWidth
        for offset in stride(from: 0, to: keys.count, by: slots) {
            let batch = keys[offset..<min(offset + slots, keys.count)]
            let parts = try await withThrowingTaskGroup(of: Slice.self) { tasks in
                for index in batch {
                    let jobs = groups[index]!, backend = placement[index]
                    tasks.addTask {
                        var values = [Float]()
                        for job in jobs {
                            let lower = job.row * input.columns
                            values.append(contentsOf: input.elements[lower..<(lower + input.columns)])
                        }
                        let x = try Matrix(rows: jobs.count, columns: input.columns, values)
                        return try await pool.withValue(index, build: { try await loader(index) }) {
                            weight, source in
                            try require(
                                weight.rows == width && weight.columns == x.columns, "incorrect expert weights")
                            let y = try backend.project(x, weights: weight)
                            return Slice(expert: index, assignments: jobs, value: y, source: source)
                        }
                    }
                }
                var results = [Slice]()
                for try await part in tasks { results.append(part) }
                return results
            }
            completed.append(contentsOf: parts)
        }
        let merge = ContinuousClock.now
        var output = [Float](repeating: 0, count: try product([input.rows, width]))
        for part in completed.sorted(by: { $0.expert < $1.expert }) {
            for (i, job) in part.assignments.enumerated() {
                for j in 0..<width {
                    output[job.row * width + j] += part.value.elements[i * width + j] * job.weight
                }
            }
        }
        let result = try Matrix(rows: input.rows, columns: width, output)
        for id in heat.indices { heat[id] = 0.875 * heat[id] + Double(groups[id]?.count ?? 0) }
        let end = ContinuousClock.now
        return Output(
            result: result, selected: selected,
            used: Dictionary(uniqueKeysWithValues: completed.map { ($0.expert, $0.source) }),
            wallMS: milliseconds(end - start), mergeMS: milliseconds(end - merge))
    }
}
