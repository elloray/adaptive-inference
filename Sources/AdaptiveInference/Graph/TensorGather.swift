import CoreAI
import Foundation

extension TensorProgram {
    /// Prove the integer domain before input packing introduces channel
    /// slices. A shared ID must be valid in every table that consumes it.
    static func gatherBounds(
        _ ports: [Input], steps: [Step], weights: [String: Matrix]
    ) throws -> [String: Int] {
        let typed = ports.filter { $0.indexType != nil }
        let ids = Set(typed.map(\.name))
        try require(typed.allSatisfy { $0.width == 1 }, "expected one integer index per row")
        var limits = [String: Int]()
        for step in steps {
            if case .gather(let key) = step.kernel {
                guard step.inputs.count == 1, let id = step.inputs.first, ids.contains(id),
                    let table = weights[key], table.rows <= 1 << 24
                else { throw AdaptiveError("gather needs an integer input and a bounded lookup table") }
                limits[id] = min(limits[id] ?? table.rows, table.rows)
            } else {
                try require(ids.isDisjoint(with: step.inputs), "integer input may only feed a gather")
            }
        }
        try require(limits.count == ids.count, "unused integer input")
        return limits
    }
}

extension Matrix {
    /// Validate in the source integer domain, including negative indexing.
    /// Only then pack into the row IR. Every integer between -2^24 and
    /// 2^24 is exactly representable. Neither clipping nor rounding is used.
    static func indices(_ x: NDArray, type: TensorProgram.Input.IndexType, bound: Int) throws -> Matrix {
        func checked<T: FixedWidthInteger>(_ values: [T]) throws -> Matrix {
            let ids = try values.map { v -> Float in
                guard let i = Int(exactly: v), i >= -bound, i < bound, let exact = Float(exactly: i)
                else { throw AdaptiveError("gather index outside the lookup table") }
                return exact
            }
            return try Matrix(rows: ids.count, columns: 1, ids)
        }
        switch type {
        case .int32: return try checked(x.values(Int32.self))
        case .int64: return try checked(x.values(Int64.self))
        }
    }

    /// The lower-level Matrix entry can also be used from Swift. Defend
    /// that boundary independently of the typed NDArray adapter.
    func gatherRows(from table: Matrix) throws -> Matrix {
        try require(columns == 1, "expected one gather index per row")
        var y = [Float]()
        y.reserveCapacity(try product([rows, table.columns]))
        for (row, value) in elements.enumerated() {
            if row.isMultiple(of: 1024) { try Task.checkCancellation() }
            guard let index = Int(exactly: value), index >= -table.rows, index < table.rows
            else { throw AdaptiveError("invalid gather index") }
            let offset = (index < 0 ? table.rows + index : index) * table.columns
            y.append(contentsOf: table.elements[offset..<(offset + table.columns)])
        }
        return try Matrix(rows: rows, columns: table.columns, y)
    }
}
