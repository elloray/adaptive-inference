import Foundation

public extension TensorProgram {
    enum Reduction: String, Sendable {
        case reduceSum, reduceMin, reduceMax, reduceProd, reduceSumSquare, reduceL1, reduceL2, reduceLogSumExp
    }

    /// Keep these distinct from the primitives supported by every lowerer.
    enum Function: String, Sendable {
        case softplus, softsign, mish, sin, cos, floor, ceil, round, sign
    }
}

extension Matrix {
    func reducingChannels(_ op: TensorProgram.Reduction) throws -> Matrix {
        var result = [Float]()
        result.reserveCapacity(rows)
        for row in 0..<rows {
            let slice = elements[(row * columns)..<((row + 1) * columns)]
            let value: Double
            switch op {
            case .reduceMin: value = Double(slice.min()!)
            case .reduceMax: value = Double(slice.max()!)
            case .reduceSum: value = slice.reduce(0.0) { $0 + Double($1) }
            case .reduceProd: value = slice.reduce(1.0) { $0 * Double($1) }
            case .reduceL1: value = slice.reduce(0.0) { $0 + abs(Double($1)) }
            case .reduceL2, .reduceSumSquare:
                let total = slice.reduce(0.0) { $0 + Double($1) * Double($1) }
                value = op == .reduceL2 ? sqrt(total) : total
            case .reduceLogSumExp:
                let peak = Double(slice.max()!)
                value = peak + log(slice.reduce(0.0) { $0 + exp(Double($1) - peak) })
            }
            result.append(Float(value))
        }
        return try Matrix(rows: rows, columns: 1, result)
    }

    func transformed(_ op: TensorProgram.Function) throws -> Matrix {
        try map { x in
            switch op {
            case .softplus: return max(x, 0) + log1pf(expf(-abs(x)))
            case .softsign: return x / (1 + abs(x))
            case .mish: return x * tanhf(max(x, 0) + log1pf(expf(-abs(x))))
            case .sin: return sinf(x)
            case .cos: return cosf(x)
            case .floor: return x.rounded(.down)
            case .ceil: return x.rounded(.up)
            case .round: return x.rounded(.toNearestOrEven)
            case .sign: return x == 0 ? 0 : (x < 0 ? -1 : 1)
            }
        }
    }
}
