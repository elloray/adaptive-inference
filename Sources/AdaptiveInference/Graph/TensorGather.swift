import CoreAI
import Foundation

extension TensorProgram {
    /// Prove the integer domain before input packing introduces channel
    /// slices. A shared ID must be valid in every table that consumes it.
    static func gatherInputs(
        _ ports: [Input], steps: [Step], weights: [String: Matrix], output: String,
        translations: [String: IndexTranslation]
    ) throws -> (steps: [Step], bounds: [String: Int], mappings: [String: IndexPacking], columns: [String: Int]) {
        let typed = ports.filter { $0.indexType != nil }
        let ids = Set(typed.map(\.name))
        try require(typed.allSatisfy { $0.width == 1 }, "expected one integer index per row")
        guard !ids.isEmpty else {
            guard translations.isEmpty, !steps.contains(where: {
                if case .gather = $0.kernel { return true }
                return false
            }) else { throw AdaptiveError("expected a typed gather input") }
            return (steps, [:], [:], [:])
        }
        try require(
            Set(steps.map(\.name)).count == steps.count,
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
        let declarations = Dictionary(uniqueKeysWithValues: typed.map { ($0.name, $0) })
        var paths = [String: [String: IndexTranslation]]()
        var result = [Step](), limits = [String: Int]()
        for step in steps where !aliases.contains(step.name) {
            if case .gather(let key) = step.kernel {
                guard step.inputs.count == 1, let name = step.inputs.first, let id = roots[name],
                    let table = weights[key], let type = declarations[id]?.indexType
                else { throw AdaptiveError("gather needs an integer input and a bounded lookup table") }
                let path = try translations[step.name] ?? IndexTranslation(type: type)
                paths[id, default: [:]][step.name] = try path.lookingUp(rows: table.rows)
                limits[id] = min(limits[id] ?? table.rows, table.rows)
                result.append(Step(step.name, step.kernel, inputs: [id]))
            } else {
                try require(step.inputs.allSatisfy { roots[$0] == nil }, "integer input may only feed a gather")
                result.append(step)
            }
        }
        var mappings = [String: IndexPacking](), columns = [String: Int]()
        for port in typed {
            guard let readers = paths[port.name] else { throw AdaptiveError("unused integer input") }
            let packing = try IndexPacking(readers: Array(readers.values))
            mappings[port.name] = packing
            for (name, reader) in readers {
                columns[name] = packing.transforms.firstIndex(of: reader.transform)
            }
        }
        try require(Set(translations.keys).isSubset(of: columns.keys), "unbound index translation")
        return (result, limits, mappings, columns)
    }
}

extension Matrix {
    /// Validate in the source integer domain, including negative indexing.
    /// Only then pack into the row IR. Every integer between -2^24 and
    /// 2^24 is exactly representable. Neither clipping nor rounding is used.
    static func indices(_ x: NDArray, type: TensorProgram.Input.IndexType, mapping: IndexPacking) throws -> Matrix {
        func checked<T: FixedWidthInteger>(_ values: [T]) throws -> Matrix {
            let width = mapping.transforms.count
            var ids = [Float](repeating: 0, count: try product([values.count, width]))
            for (row, value) in values.enumerated() {
                if row.isMultiple(of: 4096) { try Task.checkCancellation() }
                guard let raw = Int64(exactly: value) else { throw AdaptiveError("unrepresentable gather index") }
                try mapping.write(raw, into: &ids, at: row * width)
            }
            return try Matrix(rows: values.count, columns: width, ids)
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
