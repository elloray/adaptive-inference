import Foundation

extension QwenASR {
    /// Public boundaries of the two supplied programs. Shapes describe the
    /// logical values crossing the boundary. Device-private KV is not an edge.
    public func dataflow() throws -> Dataflow {
        let waveform = try TensorShape([-1])
        let chunks = try TensorShape([-1, 8, 1, 128, 100], .f16, layout: "blocks")
        let audio = try TensorShape([-1, 104, 1, width], .f16, layout: "blocks")
        let coordinates = try TensorShape([1, 2], .f16)
        let tokens = try TensorShape([-1], .i32)
        return try Dataflow(
            [
                .init("waveform", .input(waveform)),
                .init("features", .region(chunks), inputs: ["waveform"]),
                .init("encode", .region(audio), inputs: ["features"]),
                .init(
                    "prefill", .region(coordinates), inputs: ["encode"], state: "decoder", mayTransfer: false),
                .init("decode", .region(tokens), inputs: ["prefill"], state: "decoder"),
            ], outputs: ["decode"])
    }
}

extension SpeechRoute {
    public func cuts(in graph: Dataflow) throws -> [Dataflow.Cut] {
        var placement = Dictionary(uniqueKeysWithValues: route.stages.map { ($0.name, $0.backend) })
        placement["waveform"] = .accelerate
        return try graph.cuts(for: placement)
    }
}

extension Qwen2 {
    /// Typed dependency graph for one invocation. KV positions are owned by
    /// the layer's attention block. A projection backend does not own KV.
    public func dataflow() throws -> Dataflow {
        let input = try TensorShape([-1], .i32)
        var nodes: [Dataflow.Node] = [
            .init("ids", .input(input)),
            .init("embedding", .region(try TensorShape([-1, width])), inputs: ["ids"]),
        ]
        var residual = "embedding"
        for index in 0..<layers {
            let prefix = "layer.\(index)."
            func add(_ name: String, _ op: Dataflow.Operation, _ inputs: [String], state: String? = nil)
                -> String
            {
                nodes.append(.init(prefix + name, op, inputs: inputs, state: state))
                return prefix + name
            }
            let norm = add("input_norm", .activation, [residual])
            let query = add("q", .linear(channels: attention.queryWidth), [norm])
            let key = add("k", .linear(channels: attention.kvWidth), [norm])
            let value = add("v", .linear(channels: attention.kvWidth), [norm])
            let q = add("rotate_query", .activation, [query])
            let k = add("rotate_key", .activation, [key])
            let mix = add("context", .attention(attention), [q, k, value], state: prefix + "kv")
            let output = add("o", .linear(channels: width), [mix])
            let x = add("attention_residual", .residual, [residual, output])
            let post = add("post_norm", .activation, [x])
            let gate = add("gate", .linear(channels: intermediateWidth), [post])
            let activation = add("silu", .activation, [gate])
            let up = add("up", .linear(channels: intermediateWidth), [post])
            let hidden = add("hidden", .multiply, [activation, up])
            let delta = add("down", .linear(channels: width), [hidden])
            residual = add("ffn_residual", .residual, [x, delta])
        }
        nodes.append(.init("last_norm", .region(try TensorShape([1, width])), inputs: [residual]))
        nodes.append(.init("logits", .linear(channels: vocabSize), inputs: ["last_norm"]))
        return try Dataflow(nodes, outputs: ["logits"])
    }
}

extension Dataflow {
    /// Model the actual host/accelerator boundary when projections are
    /// dispatched to MPS and attention, normalization and sampling stay local.
    public func projectionCuts(using device: Backend) throws -> [Cut] {
        let assignments = nodes.map { node -> (String, Backend) in
            if case .linear = node.operation { return (node.name, device) }
            return (node.name, .accelerate)
        }
        return try cuts(for: Dictionary(uniqueKeysWithValues: assignments))
    }
}
