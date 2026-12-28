import Foundation

extension TensorProgram.Step.Kernel {
    /// Build the shape rule and fingerprint together. The same rule is used
    /// for declarations that will be pruned and for executable values.
    func descriptor(_ weights: [String: Matrix], signature: inout [String]) throws -> Dataflow.Operation {
        switch self {
        case .mixture(let layer):
            let geometry = try layer.geometry(weights)
            signature.append(try Evidence.digest(Evidence.data(layer)))
            return .mixture(channels: geometry.output, macsPerRow: geometry.macs)
        case .gather(let id):
            guard let table = weights[id] else { throw AdaptiveError("missing gather table") }
            return .gather(channels: table.columns)
        case .projection(let id):
            guard let weight = weights[id] else { throw AdaptiveError("missing projection") }
            return .linear(channels: weight.rows)
        case .recurrent(let layer):
            signature += [String(layer.hiddenSize), String(layer.linearBeforeReset)]
            return .recurrent(layer)
        case .convolution(let conv, let key):
            guard let filter = weights[key] else { throw AdaptiveError("missing temporal filter") }
            signature += [String(conv.taps), String(conv.groups), String(conv.dilation), String(conv.left)]
            return .convolution(conv, channels: filter.rows)
        case .attention(let heads, let causal, let window):
            if let window {
                try require(causal && window > 0, "attention window requires a causal graph and a positive size")
                signature.append(String(window))
            }
            signature += [String(heads.heads), String(heads.kvHeads), String(heads.width), String(causal)]
            return .attention(heads)
        case .add: return .residual
        case .multiply: return .multiply
        case .binary:
            signature.append("broadcast")
            return .broadcast
        case .concatenate: return .concatenate
        case .mean, .reduce: return .reduceChannels
        case .function: return .activation
        case .spatial(let window):
            signature += window.signature
            return .spatial(window)
        case .slice(let start, let count):
            signature += [String(start), String(count)]
            return .slice(start: start, count: count)
        case .channel(_, _, let left):
            signature.append(String(left))
        case .leakyRelu(let alpha):
            try require(alpha.isFinite, "invalid negative slope")
            signature.append(String(alpha.bitPattern))
        case .normalize(let kind, _, let bias, let epsilon):
            try require(
                epsilon.isFinite && epsilon > 0 && (bias == nil || kind == .layerNorm),
                "invalid normalization")
            signature.append(String(epsilon.bitPattern))
        case .rotaryTable(let t):
            signature += [String(t.headWidth), String(t.rotatedWidth), String(t.interleaved), t.positionInput ?? ""]
        case .rotary(let width, let theta):
            try require(
                width > 0 && width.isMultiple(of: 2) && theta.isFinite && theta > 0,
                "invalid rotary embedding")
            signature += [String(width), String(theta.bitPattern)]
        case .cumulativeSum(let exclusive): signature.append(String(exclusive))
        case .bias, .silu, .relu, .sigmoid, .softmax, .identity, .unary: break
        }
        return .activation
    }

    func validate(width: Int, weights: [String: Matrix]) throws {
        if case .mixture(let layer) = self {
            try require(weights[layer.router]?.columns == width, "MoE input width mismatch")
            return
        }
        if case .spatial(let window) = self {
            try window.validate(weights, input: width)
            return
        }
        if case .rotaryTable(let table) = self {
            try table.validate(weights, width: width)
            return
        }
        if case .recurrent(let layer) = self {
            try layer.validate(weights, width: width)
            return
        }
        for id in parameters {
            guard let m = weights[id] else { throw AdaptiveError("missing tensor parameter") }
            let valid: Bool
            switch self {
            case .gather: valid = width == 1 && m.rows <= 1 << 24
            case .projection: valid = m.columns == width
            case .convolution(let conv, _):
                try conv.validate(filter: m, width: width)
                valid = true
            case .channel: valid = m.rows == 1 && (m.columns == width || m.columns == 1)
            case .normalize(.headRMSNorm, _, _, _):
                valid = m.rows == 1 && width.isMultiple(of: m.columns)
            default: valid = m.rows == 1 && m.columns == width
            }
            try require(valid, "weight shape mismatch")
        }
        if case .rotary(let head, _) = self {
            try require(width.isMultiple(of: head), "rotary embedding width mismatch")
        }
    }

    /// The common host implementation. Callers handle stateful attention and
    /// running sums separately when an earlier chunk exists.
    func evaluate(
        _ arguments: [Matrix], weights: [String: Matrix], position: Int = 0,
        device: ProjectionDevice = .cpu, pointwise: Bool = false,
        strategy: Attention.Strategy = .init(heads: .individual, tile: 128)
    ) throws -> Matrix {
        guard let x = arguments.first else { throw AdaptiveError("missing tensor argument") }
        func parameter(_ key: String) throws -> Matrix {
            guard let value = weights[key] else { throw AdaptiveError("missing tensor parameter") }
            return value
        }
        switch self {
        case .mixture(let layer): return try layer.evaluate(x, weights: weights)
        case .gather(let name):
            return try x.gatherRows(from: parameter(name))
        case .projection(let name):
            let w = try parameter(name)
            if pointwise { return try device.pointwise(x.transpose(), weights: w).transpose() }
            return try device.project(x, weights: w)
        case .recurrent(let layer):
            var state = [Float](repeating: 0, count: layer.stateWidth)
            return try layer.evaluate(x, weights: weights, state: &state)
        case .convolution(let conv, let name):
            return try conv.evaluate(x, filter: parameter(name))
        case .bias(let name): return try x.adding(parameter(name).elements)
        case .identity: return x
        case .relu: return try x.map { max(0, $0) }
        case .leakyRelu(let slope): return try x.map { $0 >= 0 ? $0 : slope * $0 }
        case .sigmoid:
            return try x.map { value in
                let e = expf(-abs(value))
                return value >= 0 ? 1 / (1 + e) : e / (1 + e)
            }
        case .softmax: return try x.rowSoftmax()
        case .silu: return try x.silu()
        case .unary(let op): return try x.unary(op)
        case .add: return try x.combine(arguments[1], +)
        case .multiply: return try x.combine(arguments[1], *)
        case .binary(let op): return try x.broadcast(arguments[1], operation: op)
        case .channel(let op, let weight, let left):
            let vector = try parameter(weight)
            return try x.broadcast(vector, operation: op, channel: true, reversed: left)
        case .concatenate: return try Matrix.concatenateChannels(arguments)
        case .mean: return try x.channelMean()
        case .reduce(let op): return try x.reducingChannels(op)
        case .function(let op): return try x.transformed(op)
        case .spatial(let window): return try window.evaluate(x, weights: weights)
        case .slice(let start, let count):
            try require(start >= 0 && start < x.columns && count > 0 && count <= x.columns - start, "invalid slice")
            var result = [Float]()
            result.reserveCapacity(try product([x.rows, count]))
            for i in 0..<x.rows {
                let base = i * x.columns + start
                result.append(contentsOf: x.elements[base..<(base + count)])
            }
            return try Matrix(rows: x.rows, columns: count, result)
        case .normalize(let kind, let gain, let bias, let epsilon):
            let scale = try parameter(gain)
            let offset = try bias.map { try parameter($0).elements }
            return try x.normalize(kind, scale: scale.elements, offset: offset, epsilon: epsilon)
        case .rotaryTable(let table):
            return try table.evaluate(x, weights: weights, position: position)
        case .rotary(let width, let theta):
            return try x.rotated(start: position, width: width, theta: theta)
        case .cumulativeSum(let exclusive):
            var sum = [Float](repeating: 0, count: x.columns)
            return try x.cumulativeSum(exclusive: exclusive, state: &sum)
        case .attention(let geometry, let causal, let window):
            return try geometry.evaluate(
                query: x, key: arguments[1], value: arguments[2], causalOffset: causal ? 0 : nil, window: window,
                strategy: strategy)
        }
    }
}

extension Matrix {
    func unary(_ op: TensorProgram.Unary) throws -> Matrix {
        switch op {
        case .tanh: return try map(tanhf)
        case .gelu: return try map { 0.5 * $0 * (1 + erff($0 / sqrtf(2))) }
        case .geluTanh:
            return try map { x in
                let inner = x + 0.044715 * x * x * x
                return 0.5 * x * (1 + tanhf(sqrtf(2 / Float.pi) * inner))
            }
        case .erf: return try map(erff)
        case .negate: return try map { -$0 }
        case .absolute: return try map(abs)
        case .exp: return try map(expf)
        case .log: return try map(logf)
        case .sqrt: return try map(sqrtf)
        case .reciprocal: return try map { 1 / $0 }
        case .logSoftmax:
            var y = elements
            for row in 0..<rows {
                let range = (row * columns)..<((row + 1) * columns)
                let high = elements[range].max()!
                let normalizer = logf(elements[range].reduce(Float(0)) { $0 + expf($1 - high) })
                for i in range { y[i] = (elements[i] - high) - normalizer }
            }
            return try Matrix(rows: rows, columns: columns, y)
        }
    }

    func broadcast(
        _ other: Matrix, operation: TensorProgram.Binary, channel: Bool = false, reversed: Bool = false
    ) throws -> Matrix {
        try require(
            (channel ? other.rows == 1 : rows == other.rows)
                && (columns == other.columns || columns == 1 || other.columns == 1),
            "unsupported binary broadcast")
        let width = max(columns, other.columns)
        var values = [Float](repeating: 0, count: try product([rows, width]))
        for row in 0..<rows {
            let a = row * columns, b = channel ? 0 : row * other.columns
            for i in 0..<width {
                let x = elements[a + (columns == 1 ? 0 : i)]
                let y = other.elements[b + (other.columns == 1 ? 0 : i)]
                let lhs = reversed ? y : x, rhs = reversed ? x : y
                let v: Float
                switch operation {
                case .add: v = lhs + rhs
                case .subtract: v = lhs - rhs
                case .multiply: v = lhs * rhs
                case .divide: v = lhs / rhs
                case .power: v = powf(lhs, rhs)
                case .minimum: v = min(lhs, rhs)
                case .maximum: v = max(lhs, rhs)
                }
                values[row * width + i] = v
            }
        }
        return try Matrix(rows: rows, columns: width, values)
    }

    static func concatenateChannels(_ values: [Matrix]) throws -> Matrix {
        guard let first = values.first else { throw AdaptiveError("empty concatenation") }
        var width = 0
        for value in values {
            try require(value.rows == first.rows && value.columns <= Int.max - width, "invalid concatenation")
            width += value.columns
        }
        var result = [Float]()
        result.reserveCapacity(try product([first.rows, width]))
        for row in 0..<first.rows {
            for value in values {
                let start = row * value.columns
                result.append(contentsOf: value.elements[start..<(start + value.columns)])
            }
        }
        return try Matrix(rows: first.rows, columns: width, result)
    }

    func channelMean() throws -> Matrix {
        var result = [Float]()
        result.reserveCapacity(rows)
        for row in 0..<rows {
            let range = (row * columns)..<((row + 1) * columns)
            result.append(Float(elements[range].reduce(0.0) { $0 + Double($1) } / Double(columns)))
        }
        return try Matrix(rows: rows, columns: 1, result)
    }

    func normalize(
        _ kind: TensorProgram.Normalization, scale: [Float], offset: [Float]?, epsilon: Float
    ) throws -> Matrix {
        guard !scale.isEmpty, columns.isMultiple(of: scale.count),
            kind == .headRMSNorm || scale.count == columns, offset == nil || offset?.count == columns
        else { throw AdaptiveError("invalid normalization parameters") }
        if kind != .layerNorm {
            let grouped = try Matrix(rows: elements.count / scale.count, columns: scale.count, elements)
            return try Matrix(rows: rows, columns: columns, grouped.rmsNorm(gain: scale, epsilon: epsilon).elements)
        }
        var result = elements
        for row in 0..<rows {
            let start = row * columns
            let values = elements[start..<(start + columns)]
            let mean = values.reduce(0.0) { $0 + Double($1) } / Double(columns)
            let variance = values.reduce(0.0) { total, x in
                let d = Double(x) - mean
                return total + d * d
            } / Double(columns)
            let factor = 1 / sqrt(variance + Double(epsilon))
            for i in 0..<columns {
                let normalized = Float((Double(elements[start + i]) - mean) * factor)
                result[start + i] = normalized * scale[i] + (offset?[i] ?? 0)
            }
        }
        return try Matrix(rows: rows, columns: columns, result)
    }

    /// Half-split RoPE. The position is absolute, including on incremental calls.
    func rotated(start: Int, width: Int, theta: Float) throws -> Matrix {
        try require(
            start >= 0 && rows <= Int.max - start && width > 0 && width.isMultiple(of: 2)
                && columns.isMultiple(of: width) && theta > 0 && theta.isFinite, "invalid rotary extent")
        var result = elements
        let half = width / 2
        let divisors = (0..<half).map { powf(theta, Float($0) / Float(half)) }
        for row in 0..<rows {
            for i in 0..<half {
                let angle = Float(start + row) / divisors[i]
                let c = cosf(angle), s = sinf(angle)
                for head in 0..<(columns / width) {
                    let j = row * columns + head * width + i
                    let a = elements[j], b = elements[j + half]
                    result[j] = a * c - b * s
                    result[j + half] = b * c + a * s
                }
            }
        }
        return try Matrix(rows: rows, columns: columns, result)
    }

    func cumulativeSum(exclusive: Bool, state: inout [Float]) throws -> Matrix {
        try require(state.count == columns, "incorrect accumulation width")
        var values = elements
        var next = state
        for i in values.indices {
            let c = i % columns
            let before = next[c]
            next[c] += elements[i]
            values[i] = exclusive ? before : next[c]
        }
        try require(next.allSatisfy(\.isFinite), "non-finite cumulative state")
        let result = try Matrix(rows: rows, columns: columns, values)
        state = next
        return result
    }
}
