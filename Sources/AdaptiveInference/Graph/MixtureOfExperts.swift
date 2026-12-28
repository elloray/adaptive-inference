import Foundation

/// A sparse, row-local operator. All names refer to immutable [out, in]
/// matrices in the enclosing TensorProgram. Only the routed bank is sparse.
public struct MixtureOfExperts: Hashable, Codable, Sendable {
    public struct Expert: Hashable, Codable, Sendable {
        public enum Activation: String, Codable, Sendable { case silu, relu, geluTanh }
        public let up: String
        public let gate, down: String?
        public let activation: Activation?

        /// A single linear projection.
        public init(linear: String) {
            up = linear
            gate = nil
            down = nil
            activation = nil
        }

        /// down(activation(up(x))) or down(activation(gate(x)) * up(x)).
        public init(up: String, gate: String? = nil, down: String, activation: Activation = .silu) {
            self.up = up
            self.gate = gate
            self.down = down
            self.activation = activation
        }

        var parameters: [String] { [up] + [gate, down].compactMap { $0 } }

        func evaluate(_ x: Matrix, _ weights: [String: Matrix]) throws -> Matrix {
            func project(_ x: Matrix, _ id: String) throws -> Matrix {
                guard let matrix = weights[id] else { throw AdaptiveError("missing expert parameter") }
                return try ProjectionDevice.cpu.project(x, weights: matrix)
            }
            let value = try project(x, up)
            guard let down else { return value }
            let pre = try gate.map { try project(x, $0) } ?? value
            let activated: Matrix
            switch activation ?? .silu {
            case .relu: activated = try pre.map { max(0, $0) }
            case .geluTanh: activated = try pre.unary(.geluTanh)
            case .silu: activated = try pre.silu()
            }
            return try project(gate == nil ? activated : activated.combine(value, *), down)
        }
    }

    /// The router has one row per routed expert. Each token uses the softmax
    /// of its k largest logits. Equal logits prefer the lower expert index.
    public let router: String
    public let topK: Int
    public let routed, shared: [Expert]
    /// Optional [1, input] projection. Its sigmoid scales the shared sum.
    public let sharedGate: String?

    public init(
        router: String, topK: Int, routed: [Expert], shared: [Expert] = [], sharedGate: String? = nil
    ) {
        self.router = router
        self.topK = topK
        self.routed = routed
        self.shared = shared
        self.sharedGate = sharedGate
    }

    var parameters: [String] {
        [router] + routed.flatMap(\.parameters) + shared.flatMap(\.parameters) + [sharedGate].compactMap { $0 }
    }

    /// Weight references may be tied. MACs count uses, storage counts packed
    /// elements. Variable expert widths use a per-token upper bound.
    struct Geometry: Sendable {
        let input, output, maxHidden: Int
        let routingMACs, sparseMACs, sharedMACs: Int
        let packedElements, sharedWorkingWidth, fusedWidth, macs: Int
    }

    func geometry(_ weights: [String: Matrix]) throws -> Geometry {
        guard let gate = weights[router], gate.rows == routed.count,
            topK > 0, topK <= routed.count, !routed.isEmpty
        else { throw AdaptiveError("invalid MoE router or top-k") }
        let input = gate.columns
        var output = 0, maxHidden = 0, sharedWidth = 0, fusedWidth = 0
        func add(_ a: Int, _ b: Int) throws -> Int {
            let (n, overflow) = a.addingReportingOverflow(b)
            guard !overflow else { throw AdaptiveError("expert dimensions overflow") }
            return n
        }
        func cost(_ expert: Expert, dense: Bool) throws -> Int {
            guard let up = weights[expert.up], up.columns == input else {
                throw AdaptiveError("invalid expert input projection")
            }
            var width = up.rows, count = up.elements.count
            if let down = expert.down {
                guard let w = weights[down], w.columns == up.rows else {
                    throw AdaptiveError("invalid expert output projection")
                }
                width = w.rows
                count = try add(count, w.elements.count)
                if let id = expert.gate {
                    guard let g = weights[id], g.rows == up.rows, g.columns == input else {
                        throw AdaptiveError("invalid expert activation gate")
                    }
                    count = try add(count, g.elements.count)
                }
                if !dense { maxHidden = max(maxHidden, up.rows) }
            } else {
                try require(expert.gate == nil && expert.activation == nil, "linear expert has MLP attributes")
            }
            if dense {
                sharedWidth = max(sharedWidth, up.rows, width)
                fusedWidth = try add(fusedWidth, up.rows)
                if expert.gate != nil { fusedWidth = try add(fusedWidth, up.rows) }
            }
            if output == 0 { output = width }
            try require(output == width, "expert outputs must have equal width")
            return count
        }
        let costs = try routed.map { try cost($0, dense: false) }
        let sparse = try costs.sorted(by: >).prefix(topK).reduce(0, add)
        var dense = try shared.map { try cost($0, dense: true) }.reduce(0, add)
        if let sharedGate {
            guard !shared.isEmpty, let w = weights[sharedGate], w.rows == 1, w.columns == input else {
                throw AdaptiveError("invalid shared expert gate")
            }
            dense = try add(dense, w.elements.count)
            fusedWidth = try add(fusedWidth, 1)
        }
        let packed = try Set([router] + routed.flatMap(\.parameters)).reduce(0) { total, key in
            guard let w = weights[key] else { throw AdaptiveError("missing expert parameter") }
            return try add(total, w.elements.count)
        }
        let macs = try add(gate.elements.count, add(sparse, dense))
        return Geometry(
            input: input, output: output, maxHidden: maxHidden, routingMACs: gate.elements.count,
            sparseMACs: sparse, sharedMACs: dense, packedElements: packed,
            sharedWorkingWidth: sharedWidth, fusedWidth: fusedWidth, macs: macs)
    }

    /// Use a fixed FMA order in both routers. A small reduction difference
    /// near the k-th logit can otherwise select a completely different MLP.
    func selections(_ x: Matrix, router w: Matrix) throws -> [[ExpertRouting.Choice]] {
        try require(w.columns == x.columns && w.rows == routed.count, "invalid routing matrix")
        var logits = [Float](repeating: 0, count: w.rows)
        return try (0..<x.rows).map { row in
            if row.isMultiple(of: 32) { try Task.checkCancellation() }
            for i in 0..<w.rows {
                var value: Float = 0
                for c in 0..<x.columns {
                    value = value.addingProduct(x.elements[row * x.columns + c], w.elements[i * x.columns + c])
                }
                try require(value.isFinite, "non-finite expert routing logit")
                logits[i] = value
            }
            return ExpertRouting.top(logits[...], k: topK)
        }
    }

    func evaluate(_ x: Matrix, weights: [String: Matrix]) throws -> Matrix {
        guard let router = weights[self.router] else { throw AdaptiveError("missing router") }
        let geometry = try geometry(weights)
        let choices = try selections(x, router: router)
        var assignments = [[(Int, Float)]](repeating: [], count: routed.count)
        for (row, selected) in choices.enumerated() {
            for item in selected { assignments[item.id].append((row, item.mass)) }
        }
        let width = geometry.output
        var result = [Float](repeating: 0, count: try product([x.rows, width]))
        for (id, jobs) in assignments.enumerated() where !jobs.isEmpty {
            try Task.checkCancellation()
            var packed = [Float]()
            packed.reserveCapacity(try product([jobs.count, x.columns]))
            for (row, _) in jobs {
                let start = row * x.columns
                packed.append(contentsOf: x.elements[start..<(start + x.columns)])
            }
            let input = try Matrix(rows: jobs.count, columns: x.columns, packed)
            let values = try routed[id].evaluate(input, weights)
            for (i, job) in jobs.enumerated() {
                for j in 0..<width {
                    result[job.0 * width + j] += job.1 * values.elements[i * width + j]
                }
            }
        }
        let sparse = try Matrix(rows: x.rows, columns: width, result)
        guard let first = shared.first else { return sparse }
        var dense = try first.evaluate(x, weights)
        for expert in shared.dropFirst() {
            dense = try dense.combine(expert.evaluate(x, weights), +)
        }
        if let sharedGate, let w = weights[sharedGate] {
            let logits = try ProjectionDevice.cpu.project(x, weights: w)
            let scales = try TensorProgram.Step.Kernel.sigmoid.evaluate([logits], weights: [:])
            dense = try dense.broadcast(scales, operation: .multiply)
        }
        return try sparse.combine(dense, +)
    }
}

/// Shared stable tie and normalization rules for the graph and lazy CPU APIs.
enum ExpertRouting {
    struct Choice: Sendable {
        let id: Int
        let mass: Float
    }

    static func top(_ logits: ArraySlice<Float>, k: Int) -> [Choice] {
        let indices = logits.indices.sorted { a, b in
            logits[a] == logits[b] ? a < b : logits[a] > logits[b]
        }.prefix(k)
        let high = logits[indices.first!]
        let raw = indices.map { expf(logits[$0] - high) }
        let total = raw.reduce(0, +)
        return zip(indices, raw).map { Choice(id: $0.0 - logits.startIndex, mass: $0.1 / total) }
    }
}

/// CPU workspace is separate from IR liveness. A narrow, single-row
/// boundary can still expand to a very large hidden dimension or fan-out.
struct ExpertWorkspace: Sendable {
    let fixed, perRow: Int

    init?(_ steps: [TensorProgram.Step], weights: [String: Matrix]) throws {
        var fixed = 0, perRow = 0
        for step in steps {
            guard case .mixture(let layer) = step.kernel else { continue }
            let g = try layer.geometry(weights)
            // Scores, sorted indices and one assignment bucket per expert.
            fixed = max(fixed, try product([layer.routed.count, 48]))
            // Choice and assignment lists, a gathered row, the gated hidden
            // temporaries, sparse sum, shared sum and the current output.
            let parts = try [
                product([layer.topK, 48]), product([g.input, 4]),
                product([max(1, g.maxHidden, g.sharedWorkingWidth), 16]), product([g.output, 12]),
            ]
            var size = 0
            for part in parts {
                guard part <= Int.max - size else { throw AdaptiveError("expert workspace overflow") }
                size += part
            }
            perRow = max(perRow, size)
        }
        guard perRow > 0 else { return nil }
        self.fixed = fixed
        self.perRow = perRow
    }

    func bytes(_ rows: Int) throws -> Int {
        guard rows > 0, rows <= (Int.max - fixed) / perRow else { throw AdmissionFailure.insufficientMemory }
        return fixed + rows * perRow
    }
}
