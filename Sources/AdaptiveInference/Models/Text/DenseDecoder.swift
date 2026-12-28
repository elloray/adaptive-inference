import Foundation

/// A full or sliding-window causal decoder. File conventions live in the importer.
/// Embeddings and last-token sampling surround a general row-wise IR.
public struct DenseDecoder: Sendable {
    public enum Family: String, Sendable, Codable { case qwen2, qwen3, llama, mistral }

    struct Block: Sendable {
        let inputScale, postScale: [Float]
        let qkv: [Matrix]
        let biases: [[Float]]?
        let qNorm, kNorm: [Float]?
        let output, gate, up, down: Matrix
        let outputBias, gateBias, upBias, downBias: [Float]?
    }

    public let identity: String
    public let family: Family
    public let attention: Attention
    public let windows: [Int?]
    public let context, width, vocabSize, parameterBytes: Int
    public var layers: Int { blocks.count }
    public var intermediateWidth: Int { blocks[0].up.rows }
    public let eos: Int?
    public let stopTokens: Set<Int>
    public let body: TensorProgram
    let theta, epsilon: Float
    private let vocabulary: Vocabulary
    private let embedding, head: Matrix
    private let finalScale: [Float]
    private let blocks: [Block]

    public init(at directory: URL, trustedDigest: String? = nil, budget: Int? = nil) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let (config, layout) = try DenseConfiguration.read(AssetInventory.checkedURL(root, "config.json"))
        let parameters = try Parameters(at: root, budget: budget ?? Resources.current().available / 2)
        identity = parameters.identity
        parameterBytes = parameters.size
        try require(trustedDigest == nil || trustedDigest == parameters.identity, "unexpected text model digest")
        vocabulary = try Vocabulary(AssetInventory.checkedURL(root, "tokenizer.json"), prepareEncoding: true)
        let g = layout.attention
        family = layout.family
        attention = g
        windows = layout.windows
        theta = layout.theta
        epsilon = layout.epsilon
        eos = config.eos_token_id?.ids.first
        stopTokens = Set(config.eos_token_id?.ids ?? [])
        let w = config.hidden_size, f = config.intermediate_size
        width = w
        context = config.max_position_embeddings
        vocabSize = config.vocab_size

        var consumed = Set<String>()
        func read(_ name: String, _ rows: Int, _ columns: Int) throws -> Matrix {
            consumed.insert(name)
            return try parameters.matrix(name, rows, columns)
        }
        func vector(_ name: String, _ width: Int) throws -> [Float] {
            consumed.insert(name)
            return try parameters.read(name, [width])
        }
        embedding = try read("model.embed_tokens.weight", config.vocab_size, w)
        if config.tie_word_embeddings == true {
            if parameters.names.contains("lm_head.weight") {
                let tied = try read("lm_head.weight", config.vocab_size, w)
                let matches = tied == embedding
                try require(matches, "tied token head differs from embeddings")
            }
            head = embedding
        } else {
            head = try read("lm_head.weight", config.vocab_size, w)
        }
        finalScale = try vector("model.norm.weight", w)
        var blocks = [Block]()
        for i in 0..<config.num_hidden_layers {
            let prefix = "model.layers.\(i)."
            func matrix(_ id: String, _ rows: Int, _ columns: Int) throws -> Matrix {
                try read(prefix + id + ".weight", rows, columns)
            }
            func bias(_ id: String, _ width: Int, _ enabled: Bool) throws -> [Float]? {
                try enabled ? vector(prefix + id + ".bias", width) : nil
            }
            var weights = [Matrix](), biases = [[Float]]()
            for letter in ["q", "k", "v"] {
                let n = letter == "q" ? g.queryWidth : g.kvWidth
                let stem = "self_attn." + letter + "_proj"
                weights.append(try matrix(stem, n, w))
                if let b = try bias(stem, n, layout.qkvBias) { biases.append(b) }
            }
            blocks.append(try Block(
                inputScale: vector(prefix + "input_layernorm.weight", w),
                postScale: vector(prefix + "post_attention_layernorm.weight", w),
                qkv: weights, biases: layout.qkvBias ? biases : nil,
                qNorm: layout.headNorm ? vector(prefix + "self_attn.q_norm.weight", g.width) : nil,
                kNorm: layout.headNorm ? vector(prefix + "self_attn.k_norm.weight", g.width) : nil,
                output: matrix("self_attn.o_proj", w, g.queryWidth),
                gate: matrix("mlp.gate_proj", f, w), up: matrix("mlp.up_proj", f, w),
                down: matrix("mlp.down_proj", w, f),
                outputBias: bias("self_attn.o_proj", w, layout.outputBias),
                gateBias: bias("mlp.gate_proj", f, layout.mlpBias),
                upBias: bias("mlp.up_proj", f, layout.mlpBias),
                downBias: bias("mlp.down_proj", w, layout.mlpBias)))
        }
        try require(consumed == parameters.names, "unexpected dense decoder parameters")
        self.blocks = blocks
        body = try Self.lower(blocks, width: w, layout: layout, digest: parameters.identity)
    }

    func embed(_ ids: [Int]) throws -> Matrix {
        try require(
            !ids.isEmpty && ids.count <= context && ids.allSatisfy { (0..<vocabSize).contains($0) },
            "invalid embedding indices")
        var input = [Float]()
        input.reserveCapacity(try product([ids.count, width]))
        for token in ids {
            input.append(contentsOf: embedding.elements[(token * width)..<((token + 1) * width)])
        }
        return try Matrix(rows: ids.count, columns: width, input)
    }

    func logits(_ x: Matrix, device: ProjectionDevice = .cpu) throws -> Matrix {
        let last = try x.taking(x.rows - 1..<x.rows).rmsNorm(gain: finalScale, epsilon: epsilon)
        return try device.project(last, weights: head)
    }

    private func positioned(_ x: Matrix, bias: [Float]?, gain: [Float]?, start: Int) throws -> Matrix {
        var y = try x.offset(bias)
        if let gain { y = try y.normalize(.headRMSNorm, scale: gain, offset: nil, epsilon: epsilon) }
        return try y.rotated(start: start, width: attention.width, theta: theta)
    }

    public func tokenize(_ text: String) throws -> [Int] { try vocabulary.encodeWords(text) }
    public func text(_ ids: [Int]) throws -> String { try vocabulary.decode(ids, skipSpecial: true) }

    func angles(_ position: Int) -> ([Float], [Float]) {
        let half = attention.width / 2
        let freqs = (0..<half).map { Float(position) / powf(theta, Float($0) / Float(half)) }
        let cos = freqs.map(cosf), sin = freqs.map(sinf)
        return (cos + cos, sin + sin)
    }

    func step(
        _ ids: [Int], at start: Int, pages: [PagedKV]?, on device: ProjectionDevice,
        fused: Bool
    ) throws -> Matrix {
        try require(
            !ids.isEmpty && start >= 0 && ids.count <= context - start
                && ids.allSatisfy { (0..<vocabSize).contains($0) }, "invalid text request")
        var x = try embed(ids)
        for (index, layer) in blocks.enumerated() {
            try Task.checkCancellation()
            let norm = try x.rmsNorm(gain: layer.inputScale, epsilon: epsilon)
            let packed =
                try fused
                ? device.fused(norm, weights: layer.qkv)
                : layer.qkv.map { try device.project(norm, weights: $0) }
            let q = try positioned(packed[0], bias: layer.biases?[0], gain: layer.qNorm, start: start)
            let k = try positioned(packed[1], bias: layer.biases?[1], gain: layer.kNorm, start: start)
            let v = try packed[2].offset(layer.biases?[2])
            let attended: Matrix
            if let pages {
                let layerState = pages[index]
                try require(layerState.length == start, "inconsistent layer position")
                attended =
                    try start == 0
                    ? layerState.prefill(query: q, key: k, value: v)
                    : layerState.decode(query: q, key: k, value: v)
            } else {
                attended = try attention.evaluate(
                    query: q, key: k, value: v, causalOffset: 0, window: windows[index],
                    strategy: .init(heads: .individual, tile: 128))
            }
            x = try x.combine(device.project(attended, weights: layer.output).offset(layer.outputBias), +)
            let post = try x.rmsNorm(gain: layer.postScale, epsilon: epsilon)
            let activation = try device.project(post, weights: layer.gate).offset(layer.gateBias).silu()
            let hidden = try activation.combine(device.project(post, weights: layer.up).offset(layer.upBias), *)
            x = try x.combine(device.project(hidden, weights: layer.down).offset(layer.downBias), +)
        }
        return try logits(x, device: device)
    }

    public func session(
        device: ProjectionDevice = .cpu, pageSize: Int = 16, fused: Bool = false,
        budget: MemoryBudget? = nil
    ) throws -> TextSession {
        try TextSession(
            model: self, device: device, pageSize: pageSize, fused: fused,
            budget: budget ?? MemoryBudget(bytes: Resources.current().available / 2))
    }
}

private extension Matrix {
    func offset(_ bias: [Float]?) throws -> Matrix {
        guard let bias else { return self }
        return try adding(bias)
    }
}
