import Foundation

/// A static Core ML NeuralNetwork region. Placement is a load-time preference.
/// The wire numbers below follow apple/coremltools at a207b1a, mlmodel/format/
/// {Model,FeatureTypes,NeuralNetwork}.proto. No runtime protobuf dependency.
enum ANEGraph {
    static let queryTile = 256

    /// Two pure 1×1 projections of the same value can share a convolution.
    /// Their output widths may differ, and they need not be adjacent.
    static func canFuse(_ region: TensorRegion) -> Bool {
        fusionCount(region) > 0
    }

    static func fusionCount(_ region: TensorRegion) -> Int {
        var counts = [String: Int]()
        for step in region.steps {
            if case .projection = step.kernel, step.inputs.count == 1 {
                counts[step.inputs[0], default: 0] += 1
            }
        }
        return counts.values.filter { $0 > 1 }.count
    }

    static func supports(_ step: TensorProgram.Step) -> Bool {
        switch step.kernel {
        case .projection, .convolution, .bias, .silu, .relu, .sigmoid, .softmax, .identity, .unary,
            .leakyRelu, .mean, .channel, .slice, .normalize:
            return step.inputs.count == 1
        case .add, .multiply, .binary:
            return step.inputs.count == 2
        case .concatenate: return step.inputs.count >= 2
        case .mixture, .spatial, .reduce, .function, .gather, .rotary, .rotaryTable, .cumulativeSum, .recurrent: return false
        case .attention(_, let causal, _):
            return !causal && step.inputs.count == 3
        }
    }

    static func encode(_ region: TensorRegion, rows: Int, fused: Bool, tiled: Bool = false) throws -> Data {
        // Check the graph in its original order before moving independent projections.
        var widths = [region.input: region.inputWidth]
        var names = [region.input: "x"]
        var projections = [String: [(String, Matrix)]]()
        var parameterBytes = 0
        // The score budget alone cannot bound graph expansion. Each unrolled
        // head/tile pair adds five layers, even for single-element queries.
        var remainingHeadTiles = 4096
        try checkTensor(rows, region.inputWidth)
        let queryWidth = tiled ? min(rows, queryTile) : rows
        let tiles = 1 + (rows - 1) / queryWidth
        for (index, step) in region.steps.enumerated() {
            try Task.checkCancellation()
            try require(supports(step), "unsupported Core ML operator or arity at \(step.name)")
            try require(names[step.name] == nil, "duplicate Core ML value \(step.name)")
            let inputs = try step.inputs.map { id in
                guard let width = widths[id] else { throw AdaptiveError("unknown Core ML input \(id)") }
                return width
            }
            // Never use external names for internal blobs or layer identifiers.
            let name = step.name == region.output ? "y" : "v\(index)"
            var width = inputs[0]
            try step.kernel.validate(width: width, weights: region.weights)
            for key in step.kernel.parameters {
                guard let m = region.weights[key] else { throw AdaptiveError("missing Core ML parameter") }
                let bytes = try product([m.elements.count, 4])
                try require(bytes <= Int(Int32.max) - parameterBytes, "Core ML weights exceed protobuf limit")
                parameterBytes += bytes
            }
            switch step.kernel {
            case .projection(let id), .bias(let id):
                guard let matrix = region.weights[id], matrix.columns == width else {
                    throw AdaptiveError("invalid Core ML parameter \(id)")
                }
                if case .projection = step.kernel {
                    width = matrix.rows
                    if fused { projections[step.inputs[0], default: []].append((name, matrix)) }
                } else {
                    try require(matrix.rows == 1, "expected one bias per channel")
                }
            case .convolution(_, let id):
                guard let filter = region.weights[id] else { throw AdaptiveError("missing temporal filter") }
                width = filter.rows
            case .add, .multiply:
                try require(inputs[0] == inputs[1], "Core ML elementwise shape mismatch")
            case .attention(let heads, _, _):
                try require(
                    inputs == [heads.queryWidth, heads.kvWidth, heads.kvWidth],
                    "Core ML attention shape mismatch")
                guard heads.heads <= remainingHeadTiles / tiles else { throw AdmissionFailure.insufficientMemory }
                remainingHeadTiles -= heads.heads * tiles
                try checkTensor(rows, queryWidth)
            case .silu, .relu, .sigmoid, .softmax, .identity, .normalize, .unary, .leakyRelu, .channel:
                break
            case .slice(let start, let count):
                try require(
                    start >= 0 && start < width && count > 0 && count <= width - start,
                    "invalid Core ML channel slice")
                width = count
            case .mean: width = 1
            case .concatenate:
                width = 0
                for input in inputs {
                    try require(input <= Int(Int32.max) - width, "oversized Core ML concatenation")
                    width += input
                }
            case .binary:
                width = max(inputs[0], inputs[1])
                try require(inputs.allSatisfy { $0 == 1 || $0 == width }, "invalid Core ML channel broadcast")
            case .mixture, .spatial, .reduce, .function, .gather, .rotary, .rotaryTable, .cumulativeSum, .recurrent: throw AdmissionFailure.unavailable
            }
            try checkTensor(rows, width)
            try require(region.widths[step.name] == width, "unexpected Core ML width at \(step.name)")
            widths[step.name] = width
            names[step.name] = name
        }
        try require(
            names[region.output] == "y" && widths[region.output] == region.outputWidth,
            "missing or invalid Core ML output")

        var net = Network()
        for step in region.steps {
            try Task.checkCancellation()
            let inputs = step.inputs.compactMap { names[$0] }
            guard inputs.count == step.inputs.count, let output = names[step.name] else {
                throw AdaptiveError("incomplete Core ML graph")
            }
            switch step.kernel {
            case .projection(let id):
                if fused {
                    // Emit each group on first use, even for nonadjacent siblings.
                    if let group = projections.removeValue(forKey: step.inputs[0]) {
                        try net.project(inputs[0], group, rows: rows)
                    }
                } else if let weight = region.weights[id] {
                    try net.project(inputs[0], [(output, weight)], rows: rows)
                } else {
                    throw AdaptiveError("missing projection \(id)")
                }
            case .convolution(let conv, let id):
                guard let filter = region.weights[id] else { throw AdaptiveError("missing temporal filter") }
                net.layer(.convolution, inputs, [output]) { layer in
                    layer.integer(1, filter.rows)
                    layer.integer(2, filter.columns / conv.taps)
                    layer.integer(10, conv.groups)
                    layer.packed(20, [1, conv.taps])
                    layer.packed(40, [1, conv.dilation])
                    layer.message(50) { valid in
                        valid.message(1) { border in
                            border.message(10) // No padding on the height axis.
                            border.message(10) { edge in
                                edge.integer(1, conv.left)
                                edge.integer(2, conv.right)
                            }
                        }
                    }
                    layer.weights(90, [filter])
                }
            case .bias(let id):
                guard let bias = region.weights[id] else { throw AdaptiveError("missing bias \(id)") }
                net.layer(.bias, inputs, [output]) {
                    $0.packed(1, [bias.columns])
                    $0.weights(2, [bias])
                }
            case .add: net.layer(.add, inputs, [output])
            case .multiply: net.layer(.multiply, inputs, [output])
            case .relu: net.layer(.activation, inputs, [output]) { $0.message(10) }
            case .sigmoid: net.layer(.activation, inputs, [output]) { $0.message(40) }
            case .silu:
                let gate = "\(output)_gate"
                net.layer(.activation, inputs, [gate]) { $0.message(40) }
                net.layer(.multiply, [inputs[0], gate], [output])
            case .softmax: net.layer(.softmaxND, inputs, [output]) { $0.integer(1, 1) }
            case .identity: net.layer(.copy, inputs, [output])
            case .unary(let op): net.unary(op, inputs[0], output)
            case .leakyRelu(let alpha):
                net.layer(.activation, inputs, [output]) { $0.message(15) { $0.float(1, alpha) } }
            case .binary(let op): net.binary(op, inputs, output)
            case .channel(let op, let id, let left):
                guard let m = region.weights[id] else { throw AdaptiveError("missing channel parameter") }
                let name = output + "_operand"
                net.constant(m, name, grouped: false)
                net.binary(op, left ? [name, inputs[0]] : [inputs[0], name], output)
            case .slice(let start, let count):
                net.layer(.sliceStatic, inputs, [output]) {
                    $0.packed(1, [0, start, 0, 0])
                    $0.packed(2, [0, 0, 0, 0])
                    $0.packed(3, [1, start + count, 1, rows])
                    $0.packed(4, [0, 0, 0, 0])
                    $0.packed(5, [1, 1, 1, 1])
                }
            case .mean: net.mean(inputs[0], output, axis: 1)
            case .concatenate: net.layer(.concatND, inputs, [output]) { $0.integer(1, 1) }
            case .normalize(let kind, let id, let bias, let epsilon):
                guard let gain = region.weights[id], let width = widths[step.name] else {
                    throw AdaptiveError("missing normalization parameter")
                }
                net.normalize(
                    inputs[0], output, kind: kind, gain: gain, bias: bias.flatMap { region.weights[$0] },
                    epsilon: epsilon, rows: rows, width: width)
            case .mixture, .spatial, .reduce, .function, .gather, .rotary, .rotaryTable, .cumulativeSum, .recurrent: throw AdmissionFailure.unavailable
            case .attention(let heads, _, _):
                try net.attention(inputs, output, heads, rows: rows, queryWidth: queryWidth)
            }
        }
        var model = Wire()
        model.integer(1, 4)  // First specification with exact-rank arrays.
        model.message(2) {
            $0.feature(1, "x", channels: region.inputWidth, rows: rows)
            $0.feature(10, "y", channels: region.outputWidth, rows: rows)
        }
        model.bytes(500, net.wire.data)
        try require(model.data.count <= Int(Int32.max), "Core ML model exceeds protobuf limit")
        return model.data
    }

    fileprivate static func checkTensor(_ rows: Int, _ channels: Int) throws {
        let count = try product([rows, channels])
        try require(count <= Int(Int32.max), "oversized Core ML tensor")
    }
}

private struct Network {
    enum Layer: Int {
        case convolution = 100, activation = 130, add = 230, multiply = 231, bias = 250, copy = 600
        case unary = 220, erf = 790, gelu = 795, minimum = 870, maximum = 875
        case addBroadcast = 880, power = 885, divide = 890
        case multiplyBroadcast = 900, subtract = 905, constant = 1070, reduceMean = 1280, logSumExp = 1295
        case sliceStatic = 995, softmaxND = 950, splitND = 975, concatND = 980, batchedMatmul = 1045, reshapeStatic = 1140
    }

    var wire = Wire()
    private var count = 0

    init() {
        wire.integer(5, 1)  // EXACT_ARRAY_MAPPING, preserve [1,C,1,S].
    }

    mutating func layer(
        _ kind: Layer, _ inputs: [String], _ outputs: [String], _ parameters: (inout Wire) -> Void = { _ in }
    ) {
        let name = "layer\(count)"
        count += 1
        wire.message(1) { layer in
            layer.bytes(1, Data(name.utf8))
            for input in inputs { layer.bytes(2, Data(input.utf8)) }
            for output in outputs { layer.bytes(3, Data(output.utf8)) }
            layer.message(kind.rawValue, parameters)
        }
    }

    mutating func constant(_ matrix: Matrix, _ output: String, grouped: Bool) {
        layer(.constant, [], [output]) {
            $0.packed(1, grouped ? [1, 1, matrix.columns, 1] : [1, matrix.columns, 1, 1])
            $0.weights(2, [matrix])
        }
    }

    mutating func binary(_ op: TensorProgram.Binary, _ inputs: [String], _ output: String) {
        let kind: Layer
        switch op {
        case .add: kind = .addBroadcast
        case .subtract: kind = .subtract
        case .multiply: kind = .multiplyBroadcast
        case .divide: kind = .divide
        case .power: kind = .power
        case .minimum: kind = .minimum
        case .maximum: kind = .maximum
        }
        layer(kind, inputs, [output])
    }

    mutating func unary(_ op: TensorProgram.Unary, _ input: String, _ output: String) {
        switch op {
        case .gelu, .geluTanh: layer(.gelu, [input], [output]) { $0.integer(1, op == .gelu ? 0 : 1) }
        case .erf: layer(.erf, [input], [output])
        case .tanh: layer(.activation, [input], [output]) { $0.message(30) }
        case .negate: layer(.multiply, [input], [output]) { $0.float(1, -1) }
        case .absolute: layer(.unary, [input], [output]) { $0.integer(1, 6) }
        case .exp: layer(.unary, [input], [output]) { $0.integer(1, 4) }
        case .log: layer(.unary, [input], [output]) { $0.integer(1, 5) }
        case .sqrt: layer(.unary, [input], [output]) { $0.integer(1, 0) }
        case .reciprocal:
            // INVERSE adds an implicit epsilon. POWER(-1) preserves the IR.
            layer(.unary, [input], [output]) {
                $0.integer(1, 3)
                $0.float(2, -1)
            }
        case .logSoftmax:
            let z = output + "_logZ"
            layer(.logSumExp, [input], [z]) {
                $0.packed(1, [1])
                $0.integer(2, 1)
            }
            layer(.subtract, [input, z], [output])
        }
    }

    mutating func mean(_ input: String, _ output: String, axis: Int) {
        layer(.reduceMean, [input], [output]) {
            $0.packed(1, [axis])
            $0.integer(2, 1)
        }
    }

    /// Keep S on the last axis. Per-head RMS operates on [1, heads, D, S]
    /// and never mixes either different heads or different sequence positions.
    mutating func normalize(
        _ input: String, _ output: String, kind: TensorProgram.Normalization, gain: Matrix, bias: Matrix?,
        epsilon: Float, rows: Int, width: Int
    ) {
        let grouped = kind == .headRMSNorm
        var x = input
        if grouped {
            x = output + "_groups"
            layer(.reshapeStatic, [input], [x]) { $0.packed(1, [1, width / gain.columns, gain.columns, rows]) }
        } else if kind == .layerNorm {
            let average = output + "_mean"
            x = output + "_centered"
            mean(input, average, axis: 1)
            layer(.subtract, [input, average], [x])
        }
        let square = output + "_sq", variance = output + "_var", scale = output + "_inv"
        let normalized = output + "_normalized", factor = output + "_gain"
        layer(.multiply, [x, x], [square])
        mean(square, variance, axis: grouped ? 2 : 1)
        layer(.unary, [variance], [scale]) {
            $0.integer(1, 1)  // RSQRT(x + epsilon)
            $0.float(3, epsilon)
        }
        layer(.multiplyBroadcast, [x, scale], [normalized])
        constant(gain, factor, grouped: grouped)
        let scaled = grouped || bias != nil ? output + "_scaled" : output
        layer(.multiplyBroadcast, [normalized, factor], [scaled])
        if grouped {
            layer(.reshapeStatic, [scaled], [output]) { $0.packed(1, [1, width, 1, rows]) }
        } else if let bias {
            layer(.bias, [scaled], [output]) {
                $0.packed(1, [width])
                $0.weights(2, [bias])
            }
        }
    }

    mutating func project(_ input: String, _ group: [(String, Matrix)], rows: Int) throws {
        guard let (first, weight) = group.first else { throw AdaptiveError("empty projection group") }
        let result = group.count == 1 ? first : "\(first)_fused"
        let sizes = group.map { $0.1.rows }
        let channels = sizes.reduce(0, +)
        try ANEGraph.checkTensor(rows, channels)
        layer(.convolution, [input], [result]) {
            $0.integer(1, channels)
            $0.integer(2, weight.columns)
            $0.packed(20, [1, 1])
            $0.message(50)  // Valid padding. Default stride, dilation and groups are one.
            $0.weights(90, group.map { $0.1 })  // [out, in, 1, 1] in row-major order.
        }
        if group.count > 1 {
            layer(.splitND, [result], group.map { $0.0 }) {
                $0.integer(1, 1)
                $0.packed(3, sizes)
            }
        }
    }

    mutating func heads(_ input: String, _ name: String, count: Int, width: Int, rows: Int) -> [String] {
        // Drop the singleton spatial dimension before the two batched products.
        layer(.reshapeStatic, [input], [name]) { $0.packed(1, [1, count * width, rows]) }
        if count == 1 { return [name] }
        let names = (0..<count).map { "\(name)_\($0)" }
        layer(.splitND, [name], names) {
            $0.integer(1, 1)
            $0.integer(2, count)
        }
        return names
    }

    mutating func attention(
        _ inputs: [String], _ output: String, _ geometry: Attention, rows: Int, queryWidth: Int
    ) throws {
        let d = geometry.width, n = geometry.heads, kv = geometry.kvHeads
        let scaled = "\(output)_scaled"
        layer(.multiply, [inputs[0]], [scaled]) { $0.float(1, 1 / sqrtf(Float(d))) }
        let q = heads(scaled, "\(output)_q", count: n, width: d, rows: rows)
        let k = heads(inputs[1], "\(output)_k", count: kv, width: d, rows: rows)
        let v = heads(inputs[2], "\(output)_v", count: kv, width: d, rows: rows)
        let lengths = stride(from: 0, to: rows, by: queryWidth).map { min(queryWidth, rows - $0) }
        var contexts = [String]()
        for h in 0..<n {
            let group = h / (n / kv)
            let prefix = "\(output)_h\(h)"
            // Split [1,width,query] along the last axis. All tiles share the
            // original K and V, including when GQA shares them across heads.
            let queries = lengths.count == 1 ? [q[h]] : lengths.indices.map { "\(prefix)_q\($0)" }
            if lengths.count > 1 {
                layer(.splitND, [q[h]], queries) {
                    $0.integer(1, 2)
                    $0.packed(3, lengths)
                }
            }
            var pieces = [String]()
            for (index, length) in lengths.enumerated() {
                try Task.checkCancellation()
                let part = lengths.count == 1 ? prefix : "\(prefix)_tile\(index)"
                let scores = part + "_scores", expanded = part + "_4d"
                let softmax = part + "_softmax", probabilities = part + "_p"
                // Kᵀ Q → [1,key,query]. Normalize over all keys, independent
                // of the current tile's query count, then V P → [1,width,query].
                layer(.batchedMatmul, [k[group], queries[index]], [scores]) { $0.integer(1, 1) }
                layer(.reshapeStatic, [scores], [expanded]) { $0.packed(1, [1, rows, 1, length]) }
                layer(.softmaxND, [expanded], [softmax]) { $0.integer(1, 1) }
                layer(.reshapeStatic, [softmax], [probabilities]) { $0.packed(1, [1, rows, length]) }
                layer(.batchedMatmul, [v[group], probabilities], [part])
                pieces.append(part)
            }
            if pieces.count > 1 {
                layer(.concatND, pieces, [prefix]) { $0.integer(1, 2) }
            }
            contexts.append(prefix)
        }
        var joined = contexts[0]
        if n > 1 {
            joined = "\(output)_joined"
            layer(.concatND, contexts, [joined]) { $0.integer(1, 1) }
        }
        layer(.reshapeStatic, [joined], [output]) { $0.packed(1, [1, geometry.queryWidth, 1, rows]) }
    }
}

/// Only nonnegative varints, fixed32 and length-delimited fields are needed.
private struct Wire {
    var data = Data()

    private mutating func varint(_ value: Int) {
        var n = value
        while n >= 128 {
            data.append(UInt8(n & 127) | 128)
            n >>= 7
        }
        data.append(UInt8(n))
    }

    mutating func integer(_ tag: Int, _ value: Int) {
        varint(tag << 3)
        varint(value)
    }

    mutating func float(_ tag: Int, _ value: Float) {
        varint((tag << 3) | 5)
        withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) }
    }

    mutating func bytes(_ tag: Int, _ value: Data) {
        varint((tag << 3) | 2)
        varint(value.count)
        data.append(value)
    }

    mutating func message(_ tag: Int, _ body: (inout Wire) -> Void = { _ in }) {
        var child = Wire()
        body(&child)
        bytes(tag, child.data)
    }

    mutating func packed(_ tag: Int, _ values: [Int]) {
        message(tag) { child in
            for value in values { child.varint(value) }
        }
    }

    mutating func feature(_ tag: Int, _ name: String, channels: Int, rows: Int) {
        message(tag) {
            $0.bytes(1, Data(name.utf8))
            $0.message(3) { feature in
                feature.message(5) { array in
                    array.packed(1, [1, channels, 1, rows])
                    array.integer(2, 65568)  // ArrayFeatureType.FLOAT32
                }
            }
        }
    }

    mutating func weights(_ tag: Int, _ matrices: [Matrix]) {
        // Apple silicon stores Float as little-endian IEEE 754. Pack the
        // entire output-channel stack into one WeightParams.floatValue.
        message(tag) { weights in
            weights.varint((1 << 3) | 2)
            weights.varint(matrices.reduce(0) { $0 + $1.elements.count * 4 })
            for matrix in matrices {
                matrix.elements.withUnsafeBytes { weights.data.append(contentsOf: $0) }
            }
        }
    }
}
