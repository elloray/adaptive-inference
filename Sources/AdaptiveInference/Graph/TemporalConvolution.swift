import Foundation

/// Unit-stride 1-D cross-correlation with explicit zero padding. Rows are
/// time steps. The filter is [out, in / groups, taps], with the last two
/// dimensions flattened in row-major order. Padding preserves row count.
public struct TemporalConvolution: Sendable, Hashable {
    public let taps, dilation, groups, left, right: Int

    public init(taps: Int, dilation: Int = 1, groups: Int = 1, paddingLeft: Int? = nil) throws {
        try require(
            (1...65536).contains(taps) && (1...65536).contains(dilation) && groups > 0,
            "invalid temporal convolution")
        let extent = (taps - 1) * dilation
        let left = paddingLeft ?? extent
        try require(extent <= 65536 && (0...extent).contains(left), "invalid temporal padding")
        self.taps = taps
        self.dilation = dilation
        self.groups = groups
        self.left = left
        self.right = extent - left
    }

    func validate(filter: Matrix, width: Int) throws {
        try require(
            width.isMultiple(of: groups) && filter.rows.isMultiple(of: groups)
                && filter.columns.isMultiple(of: taps) && filter.columns / taps == width / groups,
            "invalid grouped temporal filter")
    }

    func evaluate(_ x: Matrix, filter: Matrix, history: Matrix? = nil) throws -> Matrix {
        try validate(filter: filter, width: x.columns)
        if let history {
            try require(
                right == 0 && history.rows <= left && history.columns == x.columns,
                "invalid temporal history")
        }
        let inputGroup = x.columns / groups, outputGroup = filter.rows / groups
        var output = [Float](repeating: 0, count: try product([x.rows, filter.rows]))
        let prior = history?.rows ?? 0
        for row in 0..<x.rows {
            try Task.checkCancellation()
            for channel in 0..<filter.rows {
                let first = channel / outputGroup * inputGroup
                var sum: Float = 0
                for c in 0..<inputGroup {
                    let weight = channel * filter.columns + c * taps
                    for t in 0..<taps {
                        let time = row + t * dilation - left
                        if time >= x.rows || time < -prior { continue }
                        let v: Float
                        if time < 0 {
                            guard let history else { throw AdaptiveError("missing temporal history") }
                            v = history.elements[(time + prior) * x.columns + first + c]
                        } else { v = x.elements[time * x.columns + first + c] }
                        sum += filter.elements[weight + t] * v
                    }
                }
                output[row * filter.rows + channel] = sum
            }
        }
        return try Matrix(rows: x.rows, columns: filter.rows, output)
    }

    /// Keep a suffix of the input, never a copy of every preceding activation.
    func suffix(_ x: Matrix, after history: Matrix?) throws -> Matrix? {
        guard right == 0 && left > 0 else { return nil }
        if x.rows >= left { return try x.taking((x.rows - left)..<x.rows) }
        guard let history else { return x }
        let keep = min(history.rows, left - x.rows)
        let retained = history.elements.suffix(keep * x.columns)
        return try Matrix(rows: keep + x.rows, columns: x.columns, Array(retained) + x.elements)
    }
}
