import Foundation

/// A contiguous, zero-based position schedule. The tables are immutable
/// parameters, so different heads and layers can refer to the same storage.
/// A partial rotation leaves the remaining channels of each head unchanged.
public struct RotaryTable: Hashable, Sendable {
    public let headWidth, rotatedWidth: Int
    public let cosine, sine: String
    public let interleaved: Bool
    /// Optional source port owned by the session's absolute token cursor.
    public let positionInput: String?

    public init(
        headWidth: Int, rotatedWidth: Int? = nil, cosine: String, sine: String,
        interleaved: Bool = false, positionInput: String? = nil
    ) throws {
        let n = rotatedWidth ?? headWidth
        try require(
            headWidth > 0 && headWidth.isMultiple(of: 2) && n > 0 && n <= headWidth && n.isMultiple(of: 2)
                && !cosine.isEmpty && !sine.isEmpty && positionInput?.isEmpty != true,
            "invalid rotary table contract")
        self.headWidth = headWidth
        self.rotatedWidth = n
        self.cosine = cosine
        self.sine = sine
        self.interleaved = interleaved
        self.positionInput = positionInput
    }

    func validate(_ weights: [String: Matrix], width: Int) throws {
        guard width.isMultiple(of: headWidth), let c = weights[cosine], let s = weights[sine],
            c.columns == rotatedWidth / 2, c.columns == s.columns, c.rows == s.rows
        else { throw AdaptiveError("rotary cache dimensions disagree with the input") }
    }

    func evaluate(_ x: Matrix, weights: [String: Matrix], position: Int) throws -> Matrix {
        try validate(weights, width: x.columns)
        guard let c = weights[cosine], let s = weights[sine], position >= 0, position <= c.rows - x.rows
        else { throw AdaptiveError("rotary table exhausted") }
        var result = x.elements
        let pairs = rotatedWidth / 2
        for row in 0..<x.rows {
            let time = (position + row) * pairs
            for base in stride(from: row * x.columns, to: (row + 1) * x.columns, by: headWidth) {
                for j in 0..<pairs {
                    let i = base + (interleaved ? 2 * j : j)
                    let k = i + (interleaved ? 1 : pairs)
                    let a = x.elements[i], b = x.elements[k]
                    let cos = c.elements[time + j], sin = s.elements[time + j]
                    result[i] = a * cos - b * sin
                    result[k] = b * cos + a * sin
                }
            }
        }
        return try Matrix(rows: x.rows, columns: x.columns, result)
    }
}
