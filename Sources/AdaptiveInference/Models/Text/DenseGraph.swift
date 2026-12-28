import Foundation

extension DenseDecoder {
    /// Lower once. Matrix values use Swift's copy-on-write storage. The
    /// embedding gather and final one-row vocabulary head stay outside this
    /// graph to avoid a [prompt length, vocabulary size] allocation.
    static func lower(_ blocks: [Block], width: Int, layout: DenseConfiguration.Layout, digest: String) throws
        -> TensorProgram
    {
        typealias Step = TensorProgram.Step
        var weights = [String: Matrix]()
        var steps = [Step]()
        var residual = "input"
        let rotary = Step.Kernel.rotary(width: layout.attention.width, theta: layout.theta)

        for (index, block) in blocks.enumerated() {
            let prefix = "layer.\(index)."
            func add(_ name: String, _ op: Step.Kernel, _ inputs: String...) -> String {
                let id = prefix + name
                steps.append(Step(id, op, inputs: inputs))
                return id
            }
            func gain(_ name: String, _ x: String, _ values: [Float], head: Bool = false) throws -> String {
                let id = prefix + name + ".weight"
                weights[id] = try Matrix(rows: 1, columns: values.count, values)
                let op = Step.Kernel.normalize(
                    head ? .headRMSNorm : .rmsNorm, gain: id, bias: nil, epsilon: layout.epsilon)
                return add(name, op, x)
            }
            func project(_ name: String, _ x: String, _ w: Matrix, _ bias: [Float]?) throws -> String {
                let id = prefix + name
                weights[id + ".weight"] = w
                let y = add(name, .projection(id + ".weight"), x)
                guard let bias else { return y }
                weights[id + ".bias"] = try Matrix(rows: 1, columns: bias.count, bias)
                return add(name + "_biased", .bias(id + ".bias"), y)
            }

            let norm = try gain("input_norm", residual, block.inputScale)
            var q = try project("q", norm, block.qkv[0], block.biases?[0])
            if let scale = block.qNorm { q = try gain("q_norm", q, scale, head: true) }
            q = add("rotate_query", rotary, q)
            var k = try project("k", norm, block.qkv[1], block.biases?[1])
            if let scale = block.kNorm { k = try gain("k_norm", k, scale, head: true) }
            k = add("rotate_key", rotary, k)
            let v = try project("v", norm, block.qkv[2], block.biases?[2])
            let mix = add(
                "context", .attention(layout.attention, causal: true, window: layout.windows[index]), q, k, v)
            let output = try project("o", mix, block.output, block.outputBias)
            let x = add("attention_residual", .add, residual, output)
            let post = try gain("post_norm", x, block.postScale)
            let gate = try project("gate", post, block.gate, block.gateBias)
            let activation = add("silu", .silu, gate)
            let up = try project("up", post, block.up, block.upBias)
            let hidden = add("hidden", .multiply, activation, up)
            let delta = try project("down", hidden, block.down, block.downBias)
            residual = add("ffn_residual", .add, x, delta)
        }
        return try TensorProgram(
            input: "input", inputWidth: width, rows: nil, steps: steps, weights: weights, output: residual,
            preserveOrder: true, inventoryDigest: digest)
    }
}
