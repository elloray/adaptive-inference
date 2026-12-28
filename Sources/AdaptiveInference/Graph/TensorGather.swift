import CoreAI
import Foundation

extension TensorProgram {
    /// Prove the integer domain before input packing introduces channel
    /// slices. A shared ID must be valid in every table that consumes it.
    static func gatherInputs(
        _ ports: [Input], steps: [Step], weights: [String: Matrix], output: String,
        translations: [String: IndexTranslation]
    ) throws -> (steps: [Step], bounds: [String: Int], mappings: [String: IndexTranslation]) {
        let typed = ports.filter { $0.indexType != nil }
        let ids = Set(typed.map(\.name))
        try require(typed.allSatisfy { $0.width == 1 }, "expected one integer index per row")
        guard !ids.isEmpty else {
            guard translations.isEmpty, !steps.contains(where: {
                if case .gather = $0.kernel { return true }
                return false
            }) else { throw AdaptiveError("expected a typed gather input") }
            return (steps, [:], [:])
        }
        try require(
            Set(translations.keys).isSubset(of: ids) && Set(steps.map(\.name)).count == steps.count,
            "ambiguous integer input graph")
        // Erase only value-preserving integer aliases. Leaving them in a
        // float region could round a valid large ID before its lookup.
        var roots = Dictionary(uniqueKeysWithValues: ids.map { ($0, $0) })
        var aliases = Set<String>()
        let consumers = Set(steps.flatMap(\.inputs))
        var changed = true
        while changed {
            changed = false
            for step in steps where step.kernel == .identity && step.inputs.count == 1 && roots[step.name] == nil {
                if let source = roots[step.inputs[0]] {
                    try require(
                        step.name != output && step.name != "input" && !step.name.isEmpty && consumers.contains(step.name),
                        "integer aliases must reach a lookup")
                    aliases.insert(step.name)
                    roots[step.name] = source
                    changed = true
                }
            }
        }
        var result = [Step](), limits = [String: Int]()
        for step in steps where !aliases.contains(step.name) {
            if case .gather(let key) = step.kernel {
                guard step.inputs.count == 1, let name = step.inputs.first, let id = roots[name],
                    let table = weights[key], table.rows <= 1 << 24
                else { throw AdaptiveError("gather needs an integer input and a bounded lookup table") }
                limits[id] = min(limits[id] ?? table.rows, table.rows)
                result.append(Step(step.name, step.kernel, inputs: [id]))
            } else {
                try require(step.inputs.allSatisfy { roots[$0] == nil }, "integer input may only feed a gather")
                result.append(step)
            }
        }
        var mappings = [String: IndexTranslation]()
        for port in typed {
            guard let bound = limits[port.name], let type = port.indexType else {
                throw AdaptiveError("unused integer input")
            }
            let source = try translations[port.name] ?? IndexTranslation(type: type)
            mappings[port.name] = try source.lookingUp(rows: bound)
        }
        return (result, limits, mappings)
    }
}

extension Matrix {
    /// Validate in the source integer domain, including negative indexing.
    /// Only then pack into the row IR. Every integer between -2^24 and
    /// 2^24 is exactly representable. Neither clipping nor rounding is used.
    static func indices(_ x: NDArray, type: TensorProgram.Input.IndexType, mapping: IndexTranslation) throws -> Matrix {
        func checked<T: FixedWidthInteger>(_ values: [T]) throws -> Matrix {
            let ids = try values.map { v -> Float in
                guard let input = Int64(exactly: v), let exact = try Float(exactly: mapping.packed(input)) else {
                    throw AdaptiveError("unrepresentable gather index")
                }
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
