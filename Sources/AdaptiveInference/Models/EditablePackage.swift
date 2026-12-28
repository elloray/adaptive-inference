import Foundation

extension EditableModel {
    private struct Manifest: Decodable {
        struct Weight: Decodable {
            let rows, columns: Int
            let values: [Float]
        }

        struct Step: Decodable {
            enum Kind: String, Decodable {
                case projection, gather, bias, silu, relu, sigmoid, softmax, identity, add, multiply, attention
                case subtract, divide, power, minimum, maximum, concatenate, mean, layerNorm, rmsNorm, headRMSNorm
                case tanh, gelu, geluTanh, erf, negate, absolute, exp, log, sqrt, reciprocal, logSoftmax
                case reduceSum, reduceMin, reduceMax, reduceProd, reduceSumSquare, reduceL1, reduceL2, reduceLogSumExp
                case softplus, softsign, mish, sin, cos, floor, ceil, round, sign
                case moe, leakyRelu, rotary, rotaryTable, cumulativeSum, slice, conv1d, rnn, gru, lstm
            }
            let name: String
            let op: Kind
            let inputs: [String]
            let weight, offset: String?
            let attention: Attention?
            let mixture: MixtureOfExperts?
            let window: Int?
            let causal, exclusive, left: Bool?
            let epsilon, slope, theta: Float?
            let width, start, count: Int?
            let cosine, sine: String?
            let rotatedWidth: Int?
            let interleaved: Bool?
            let taps, dilation, groups, paddingLeft: Int?
            let hiddenSize: Int?
            let recurrentWeight, bias: String?
            let linearBeforeReset: Bool?

            func decode() throws -> TensorGraph.Step {
                let norm = TensorProgram.Normalization(rawValue: op.rawValue)
                let binary = TensorProgram.Binary(rawValue: op.rawValue)
                let recurrence = RecurrentLayer.Kind(rawValue: op.rawValue)
                try require(
                    (1...128).contains(name.utf8.count) && name != "input" && (1...32).contains(inputs.count)
                        && inputs.allSatisfy { (1...128).contains($0.utf8.count) }
                        && (op == .attention || (attention == nil && causal == nil && window == nil)),
                    "invalid editable step name, inputs or attention attributes")
                try require(
                    (op == .moe || mixture == nil)
                        && (op == .cumulativeSum || exclusive == nil)
                        && (op == .rotary || theta == nil)
                        && (op == .rotary || op == .rotaryTable || width == nil)
                        && (op == .rotaryTable || (cosine == nil && sine == nil && rotatedWidth == nil && interleaved == nil))
                        && (op == .leakyRelu || slope == nil)
                        && (op == .conv1d || (taps == nil && dilation == nil && groups == nil && paddingLeft == nil))
                        && (recurrence != nil || (hiddenSize == nil && recurrentWeight == nil && bias == nil))
                        && (op == .gru || linearBeforeReset == nil)
                        && (op == .slice || (start == nil && count == nil))
                        && (op == .layerNorm || offset == nil)
                        && (norm != nil || epsilon == nil)
                        && (left == nil || (binary != nil && weight != nil)),
                    "invalid editable step or misplaced attribute")
                let kernel: TensorGraph.Step.Kernel
                switch op {
                case .moe:
                    guard let mixture, weight == nil, inputs.count == 1 else {
                        throw AdaptiveError("expected a mixture declaration and one input")
                    }
                    kernel = .mixture(mixture)
                case .gather:
                    guard let weight, inputs.count == 1 else { throw AdaptiveError("expected an index and table") }
                    kernel = .gather(weight)
                case .projection, .bias:
                    guard let weight, inputs.count == 1 else {
                        throw AdaptiveError("expected a unary operation and a weight")
                    }
                    kernel = op == .projection ? .projection(weight) : .bias(weight)
                case .rnn, .gru, .lstm:
                    guard let recurrence, let weight, let recurrentWeight, let hiddenSize, inputs.count == 1 else {
                        throw AdaptiveError("missing recurrent dimensions or weights")
                    }
                    kernel = .recurrent(try RecurrentLayer(
                        recurrence, hiddenSize: hiddenSize, inputWeight: weight, recurrentWeight: recurrentWeight,
                        bias: bias, linearBeforeReset: linearBeforeReset ?? false))
                case .conv1d:
                    guard let taps, let weight, inputs.count == 1 else {
                        throw AdaptiveError("missing temporal filter")
                    }
                    let op = try TemporalConvolution(
                        taps: taps, dilation: dilation ?? 1, groups: groups ?? 1, paddingLeft: paddingLeft)
                    kernel = .convolution(op, weight: weight)
                case .layerNorm, .rmsNorm, .headRMSNorm:
                    guard let norm, let weight, inputs.count == 1 else {
                        throw AdaptiveError("expected normalization with a gain vector")
                    }
                    kernel = .normalize(norm, gain: weight, bias: offset, epsilon: epsilon ?? 1e-5)
                case .attention:
                    guard let attention, let causal, weight == nil, inputs.count == 3 else {
                        throw AdaptiveError("expected Q, K, V, head dimensions and a causal flag")
                    }
                    kernel = .attention(attention, causal: causal, window: window)
                case .concatenate:
                    try require(weight == nil && inputs.count > 1, "expected channels to concatenate")
                    kernel = .concatenate
                case .add, .subtract, .multiply, .divide, .power, .minimum, .maximum:
                    guard let binary else { throw AdaptiveError("unknown binary operator") }
                    if let weight {
                        try require(inputs.count == 1, "expected a single input for channel broadcasting")
                        kernel = .channel(binary, weight: weight, left: left ?? false)
                    } else {
                        try require(inputs.count == 2, "expected two tensor operands")
                        if op == .add { kernel = .add }
                        else if op == .multiply { kernel = .multiply }
                        else { kernel = .binary(binary) }
                    }
                default:
                    try require(weight == nil && inputs.count == 1, "invalid unary operation")
                    switch op {
                    case .silu: kernel = .silu
                    case .relu: kernel = .relu
                    case .sigmoid: kernel = .sigmoid
                    case .softmax: kernel = .softmax
                    case .identity: kernel = .identity
                    case .mean: kernel = .mean
                    case .slice:
                        guard let start, let count else { throw AdaptiveError("missing channel slice bounds") }
                        kernel = .slice(start: start, count: count)
                    case .leakyRelu: kernel = .leakyRelu(alpha: slope ?? 0.01)
                    case .cumulativeSum: kernel = .cumulativeSum(exclusive: exclusive ?? false)
                    case .rotaryTable:
                        guard let width, let cosine, let sine else { throw AdaptiveError("missing rotary tables") }
                        kernel = .rotaryTable(try RotaryTable(
                            headWidth: width, rotatedWidth: rotatedWidth, cosine: cosine, sine: sine,
                            interleaved: interleaved ?? false))
                    case .rotary:
                        guard let width, let theta else { throw AdaptiveError("missing rotary dimensions") }
                        kernel = .rotary(width: width, theta: theta)
                    default:
                        if let op = TensorProgram.Unary(rawValue: op.rawValue) { kernel = .unary(op) }
                        else if let op = TensorProgram.Reduction(rawValue: op.rawValue) { kernel = .reduce(op) }
                        else if let op = TensorProgram.Function(rawValue: op.rawValue) { kernel = .function(op) }
                        else { throw AdaptiveError("unknown unary operation") }
                    }
                }
                return .init(name, kernel, inputs: inputs)
            }
        }

        let version, inputWidth: Int
        let inputs: [TensorProgram.Input]?
        let steps: [Step]
        let weights: [String: Weight]?
        let output: String
    }

    struct LoadedProgram {
        let program: TensorProgram
        let digest, revision: String
    }

    /// The standalone form embeds the same data-only declaration as a string
    /// in Safetensors metadata. Raw weights never imply an execution order.
    static func readProgram(at root: URL, trustedDigest: String?, budget: Int?) throws -> LoadedProgram {
        func checked(_ digest: String) throws {
            try require(trustedDigest == nil || trustedDigest == digest, "untrusted editable model")
        }
        let format = Self.format(at: root)
        if format == .safetensors {
            let url = try AssetInventory.checkedURL(root.deletingLastPathComponent(), root.lastPathComponent)
            let file = try TensorFile(url)
            guard let description = file.embeddedGraph, (1...(8 << 20)).contains(description.utf8.count) else {
                throw AdaptiveError("standalone Safetensors requires adaptive.graph metadata")
            }
            let digest = Evidence.digest(file.bytes)
            try checked(digest)
            let spec = try JSONDecoder().decode(Manifest.self, from: Data(description.utf8))
            let program = try decode(spec, file: file, budget: budget)
            return LoadedProgram(program: program, digest: digest, revision: "safetensors-1")
        }

        let onnx = format == .onnx
        let url = try onnx
            ? AssetInventory.checkedURL(root.deletingLastPathComponent(), root.lastPathComponent)
            : AssetInventory.checkedURL(root, Self.filename)
        let length = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
        let limit = (onnx ? 128 : 8) << 20
        try require((1...limit).contains(length), "invalid editable model size")
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let data = try handle.read(upToCount: length + 1), data.count == length else {
            throw AdaptiveError("editable model changed while reading")
        }
        var digest = Evidence.digest(data)
        if onnx {
            let files = ONNX.ExternalData(beside: url)
            let program = try ONNX.decode(data, budget: min(budget ?? Int.max, 64 << 20), files: files)
            digest = try files.identity(graph: digest)
            try checked(digest)
            return LoadedProgram(program: program, digest: digest, revision: "onnx-2")
        }
        let spec = try JSONDecoder().decode(Manifest.self, from: data)
        var file: TensorFile?
        if spec.version == 2 {
            let weights = try TensorFile(AssetInventory.checkedURL(root, "weights.safetensors"))
            try require(weights.embeddedGraph == nil, "multiple graph declarations")
            digest = try Evidence.digest(Evidence.data([digest, Evidence.digest(weights.bytes)]))
            file = weights
        }
        try checked(digest)
        let program = try decode(spec, file: file, budget: budget)
        return LoadedProgram(program: program, digest: digest, revision: "editable-3")
    }

    private static func decode(_ spec: Manifest, file: TensorFile?, budget: Int?) throws -> TensorProgram {
        try require(
            (1...65536).contains(spec.inputWidth) && (1...128).contains(spec.steps.count)
                && spec.steps.contains { $0.name == spec.output }, "invalid editable manifest")
        let steps = try spec.steps.map { try $0.decode() }
        let names = Set(steps.flatMap { $0.kernel.parameters })
        try require(names.allSatisfy { (1...128).contains($0.utf8.count) }, "invalid parameter name")
        var matrices = [String: Matrix]()
        if let file {
            try require(
                spec.version == 2 && spec.weights == nil && names == Set(file.fields.keys),
                "expected version 2 with exactly the declared Safetensors weights")
            // Account for expanded FP32 storage before materializing any field.
            var remaining = budget ?? min(256 << 20, Resources.current().available / 2)
            for field in file.fields.values {
                try require(
                    field.shape.count <= 3 && field.shape.allSatisfy { (1...65536).contains($0) },
                    "unsupported graph weight shape")
                let bytes = try product(field.shape + [MemoryLayout<Float>.stride])
                guard bytes <= remaining else { throw AdmissionFailure.insufficientMemory }
                remaining -= bytes
            }
            for (name, field) in file.fields {
                let shape = field.shape
                let rows = shape.count < 2 ? 1 : shape[0]
                let columns = try product(Array(shape.dropFirst(shape.count < 2 ? 0 : 1)))
                if shape.count == 3 {
                    for step in steps where step.kernel.parameters.contains(name) {
                        guard case .convolution(let conv, _) = step.kernel, conv.taps == shape[2] else {
                            throw AdaptiveError("expected [out, in/groups, taps] filter")
                        }
                    }
                }
                matrices[name] = try Matrix(rows: rows, columns: columns, file.floats(name, shape: shape))
            }
        } else {
            guard spec.version == 1, let weights = spec.weights, names == Set(weights.keys) else {
                throw AdaptiveError("missing or unused inline weight")
            }
            var remaining = min(budget ?? Int.max, 4 << 20)
            try require(remaining >= 0, "negative weight budget")
            for (name, weight) in weights {
                try require(
                    (1...65536).contains(weight.rows) && (1...65536).contains(weight.columns)
                        && weight.values.count <= remaining / 4, "invalid weight shape or exceeded weight budget")
                matrices[name] = try Matrix(rows: weight.rows, columns: weight.columns, weight.values)
                remaining -= weight.values.count * 4
            }
        }
        let inputs = spec.inputs ?? [.init("input", width: spec.inputWidth)]
        let result = try TensorProgram(inputs: inputs, steps: steps, weights: matrices, output: spec.output)
        try require(result.inputWidth == spec.inputWidth, "input widths disagree with declared total")
        return result
    }
}
