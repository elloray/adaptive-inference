import Foundation

extension TensorGraph {
    /// All native operators in a TensorGraph preserve the row count. The
    /// working set below counts scores, never the size of the KV history.
    enum AttentionLayout: String, Sendable {
        case streamed, batched, pairs, heads, tile256, tile512

        func strategy(rows: Int, heads: Int, limit: Int) -> Attention.Strategy {
            switch self {
            case .streamed:
                return .init(
                    heads: .individual, tile: min(128, limit / rows),
                    fourDimensional: true, maxScoreElements: limit)
            case .batched:
                return .init(maxScoreElements: limit)
            case .pairs:
                return .init(heads: .groups(min(2, heads)), fourDimensional: true, maxScoreElements: limit)
            case .heads, .tile256, .tile512:
                let block: Int? = self == .heads ? nil : (self == .tile256 ? 256 : 512)
                return .init(heads: .individual, tile: block, fourDimensional: true, maxScoreElements: limit)
            }
        }

        func scores(rows: Int, heads: Int, limit: Int) -> Int? {
            guard heads > 0 else { return 0 }
            guard rows > 0 && rows <= limit else { return nil }
            let value = strategy(rows: rows, heads: heads, limit: limit)
            let group: Int
            switch value.heads {
            case .batched: group = heads
            case .groups(let size): group = size
            case .individual: group = 1
            }
            // Avoid measuring an identical last tile twice at a short length.
            switch self {
            case .heads where rows <= 128, .tile256 where rows <= 256, .tile512 where rows <= 512: return nil
            default: break
            }
            let block = min(value.tile ?? rows, rows)
            guard block <= limit / rows / group else { return nil }
            return group * block * rows
        }
    }

    /// Adjacent projections that share an input can use one wider product.
    /// Leave repeated expressions to request-local common subexpression reuse.
    struct ProjectionGroup: Sendable {
        let input: String
        let outputs: [String]
        let matrices: [Matrix]

        /// Count the extra stacked parameters and one temporary wide output.
        /// Device-internal storage is not visible to the host.
        func checkTemporaryBytes(rows: Int, available: Int) throws {
            var remaining = available
            for matrix in matrices {
                for count in [matrix.elements.count, try product([rows, matrix.rows])] {
                    guard count <= remaining / 4 else { throw AdmissionFailure.insufficientMemory }
                    remaining -= count * 4
                }
            }
        }

        static func discover(_ steps: [Step], weights: [String: Matrix]) -> [String: Self] {
            var uses = [String: [String: Int]]()
            for step in steps {
                if case .projection(let id) = step.kernel, let input = step.inputs.first {
                    uses[input, default: [:]][id, default: 0] += 1
                }
            }
            var groups = [String: Self]()
            var names = [String]()
            var matrices = [Matrix]()
            var current: String?
            func flush() {
                if let current, names.count > 1 {
                    let group = Self(input: current, outputs: names, matrices: matrices)
                    for name in names { groups[name] = group }
                }
                names = []
                matrices = []
                current = nil
            }
            for step in steps {
                guard case .projection(let id) = step.kernel, let input = step.inputs.first,
                    uses[input]?[id] == 1, let matrix = weights[id]
                else { flush(); continue }
                if input != current { flush(); current = input }
                names.append(step.name)
                matrices.append(matrix)
            }
            flush()
            return groups
        }
    }
}
