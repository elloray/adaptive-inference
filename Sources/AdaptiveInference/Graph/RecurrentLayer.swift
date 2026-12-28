import Accelerate
import Foundation

/// Forward, zero-initialized recurrence. The gate order is ONNX z/r/h for
/// GRU and i/o/f/c for LSTM. Bias has separate input and recurrent halves.
public struct RecurrentLayer: Hashable, Sendable {
    public enum Kind: String, Sendable { case rnn, gru, lstm }

    public let kind: Kind
    public let hiddenSize: Int
    public let inputWeight, recurrentWeight: String
    public let bias: String?
    public let linearBeforeReset: Bool
    public var gates: Int {
        switch kind {
        case .rnn: 1
        case .gru: 3
        case .lstm: 4
        }
    }
    public var stateWidth: Int { hiddenSize * (kind == .lstm ? 2 : 1) }
    var parameters: [String] { [inputWeight, recurrentWeight] + (bias.map { [$0] } ?? []) }

    public init(
        _ kind: Kind, hiddenSize: Int, inputWeight: String, recurrentWeight: String,
        bias: String? = nil, linearBeforeReset: Bool = false
    ) throws {
        try require(
            (1...65536).contains(hiddenSize) && (!linearBeforeReset || kind == .gru)
                && !inputWeight.isEmpty && !recurrentWeight.isEmpty && bias?.isEmpty != true,
            "invalid recurrent operator")
        self.kind = kind
        self.hiddenSize = hiddenSize
        self.inputWeight = inputWeight
        self.recurrentWeight = recurrentWeight
        self.bias = bias
        self.linearBeforeReset = linearBeforeReset
    }

    func validate(_ weights: [String: Matrix], width: Int) throws {
        let n = hiddenSize * gates
        guard let w = weights[inputWeight], let r = weights[recurrentWeight],
            w.rows == n, w.columns == width, r.rows == n, r.columns == hiddenSize
        else { throw AdaptiveError("recurrent projection shape mismatch") }
        if let bias {
            try require(
                weights[bias]?.rows == 1 && weights[bias]?.columns == n * 2,
                "recurrent bias shape mismatch")
        }
    }

    func evaluate(_ x: Matrix, weights: [String: Matrix], state: inout [Float]) throws -> Matrix {
        guard let w = weights[inputWeight], let r = weights[recurrentWeight], state.count == stateWidth else {
            throw AdaptiveError("missing recurrent parameters or state")
        }
        let h = hiddenSize, n = h * gates
        let b = bias.flatMap { weights[$0]?.elements }
        var previous = Array(state.prefix(h))
        var cell = Array(state.dropFirst(h))
        var output = [Float]()
        output.reserveCapacity(try product([x.rows, h]))
        func sigmoid(_ value: Float) -> Float {
            let e = expf(-abs(value))
            return (value >= 0 ? 1 : e) / (1 + e)
        }
        for row in 0..<x.rows {
            try Task.checkCancellation()
            let start = row * x.columns
            let sample = Array(x.elements[start..<(start + x.columns)])
            let input = multiply(sample, w.elements, rows: 1, inner: x.columns, columns: n, transposeB: true)
            // The default GRU applies reset before the candidate projection.
            // Only project z/r here so the candidate is never multiplied twice.
            let rows = kind == .gru && !linearBeforeReset ? 2 * h : n
            var recurrent = [Float](repeating: 0, count: rows)
            vDSP_mmul(
                r.elements, 1, previous, 1, &recurrent, 1, vDSP_Length(rows), 1, vDSP_Length(h))
            func value(_ i: Int) -> Float {
                input[i] + (b?[i] ?? 0) + recurrent[i] + (b?[i + n] ?? 0)
            }
            switch kind {
            case .rnn:
                for i in 0..<h { previous[i] = tanhf(value(i)) }
            case .gru:
                var reset = (0..<h).map { sigmoid(value(h + $0)) }
                if !linearBeforeReset {
                    for i in 0..<h { reset[i] *= previous[i] }
                }
                for i in 0..<h {
                    let z = sigmoid(value(i)), j = 2 * h + i
                    let hidden: Float
                    if linearBeforeReset {
                        hidden = reset[i] * (recurrent[j] + (b?[j + n] ?? 0))
                    } else {
                        var mixed = b?[j + n] ?? 0
                        for c in 0..<h { mixed += reset[c] * r.elements[j * h + c] }
                        hidden = mixed
                    }
                    previous[i] = (1 - z) * tanhf(input[j] + (b?[j] ?? 0) + hidden) + z * previous[i]
                }
            case .lstm:
                for i in 0..<h {
                    cell[i] = sigmoid(value(2 * h + i)) * cell[i] + sigmoid(value(i)) * tanhf(value(3 * h + i))
                    previous[i] = sigmoid(value(h + i)) * tanhf(cell[i])
                }
            }
            try require(cell.allSatisfy(\.isFinite) && previous.allSatisfy(\.isFinite), "non-finite recurrent state")
            output.append(contentsOf: previous)
        }
        let result = try Matrix(rows: x.rows, columns: h, output)
        state = previous + cell
        return result
    }
}
