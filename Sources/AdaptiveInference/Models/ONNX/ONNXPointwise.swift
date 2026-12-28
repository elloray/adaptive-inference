import Foundation

extension ONNX.Lowering {
    /// Constants synthesized at import are subject to the same expanded
    /// parameter budget as file-backed values. Reuse shared literals.
    private mutating func derived(_ id: String, _ values: [Float]) throws -> String {
        if matrices[id] == nil {
            try require(values.count <= remaining, "ONNX parameter budget exceeded")
            matrices[id] = try Matrix(rows: 1, columns: values.count, values)
            remaining -= values.count
        }
        return id
    }

    private mutating func literal(_ x: Float) throws -> String {
        try derived("L/\(x.bitPattern)", [x])
    }

    /// Keep the centering operation ahead of scaling. Collapsing everything
    /// to x * a + b loses accuracy on inputs very close to a large mean.
    mutating func batchNorm(_ node: ONNX.Node, source: String, width: Int) throws -> [Step] {
        let args = node.inputs, attrs = node.attributes
        guard args.count == 5, args[0] == source,
            args.dropFirst().allSatisfy({ weights[$0]?.dimensions == [width] && weights[$0]?.dtype == 1 }),
            let variance = weights[args[4]]?.matrix,
            attrs.keys.allSatisfy({ ["epsilon", "momentum", "training_mode"].contains($0) }),
            case .scalar(let epsilon) = attrs["epsilon"] ?? .scalar(1e-5), epsilon >= 0,
            case .scalar = attrs["momentum"] ?? .scalar(0.9),
            (opset >= 14 || attrs["training_mode"] == nil),
            (attrs["training_mode"] ?? .integer(0)) == .integer(0),
            variance.elements.allSatisfy({ $0 >= 0 && $0 + epsilon > 0 })
        else { throw AdaptiveError("expected inference BatchNormalization with constant channel statistics") }
        let denominator = try derived("N/\(epsilon.bitPattern)/" + args[4], variance.elements.map { sqrtf($0 + epsilon) })
        let gain = try parameter(args[1]), bias = try parameter(args[2]), mean = try parameter(args[3])
        let centered = temporary(), normalized = temporary(), scaled = temporary()
        return [
            Step(centered, .channel(.subtract, weight: mean, left: false), inputs: [source]),
            Step(normalized, .channel(.divide, weight: denominator, left: false), inputs: [centered]),
            Step(scaled, .channel(.multiply, weight: gain, left: false), inputs: [normalized]),
            Step(node.output, .bias(bias), inputs: [scaled]),
        ]
    }

    mutating func boundedActivation(_ node: ONNX.Node, source: String) throws -> [Step] {
        let args = node.inputs, attrs = node.attributes
        var stages = [(TensorProgram.Binary, String)]()
        let swish = node.op == "HardSwish"
        if node.op == "Clip" {
            try require((1...3).contains(args.count) && args[0] == source && attrs.isEmpty, "invalid ONNX Clip")
            // Apply the lower bound first. This also covers min > max.
            for i in 1..<args.count where !args[i].isEmpty {
                try require(weights[args[i]]?.rank == 0, "expected scalar Clip threshold")
                stages.append((i == 1 ? .maximum : .minimum, try parameter(args[i])))
            }
        } else {
            guard args == [source], !swish || (opset >= 14 && attrs.isEmpty),
                attrs.keys.allSatisfy({ $0 == "alpha" || $0 == "beta" }),
                case .scalar(let alpha) = attrs["alpha"] ?? .scalar(swish ? 1 / 6 : 0.2),
                case .scalar(let beta) = attrs["beta"] ?? .scalar(0.5)
            else { throw AdaptiveError("unsupported bounded ONNX activation") }
            stages.append((.multiply, try literal(alpha)))
            stages.append((.add, try literal(beta)))
            stages.append((.maximum, try literal(0)))
            stages.append((.minimum, try literal(1)))
        }
        if stages.isEmpty { return [Step(node.output, .identity, inputs: [source])] }
        var result = [Step](), last = source
        for (i, stage) in stages.enumerated() {
            let name = !swish && i + 1 == stages.count ? node.output : temporary()
            result.append(Step(name, .channel(stage.0, weight: stage.1, left: false), inputs: [last]))
            last = name
        }
        if swish { result.append(Step(node.output, .multiply, inputs: [source, last])) }
        return result
    }
}
