import Foundation

/// Dense full-attention Qwen2. RoPE, embeddings and tokenization are properties
/// of the adapter and never participate in the scheduler's decision logic.
public struct Qwen2: Sendable {
    private struct Config: Decodable {
        struct Rotary: Decodable {
            let rope_theta: Float?
            let rope_type, type: String?
        }
        let model_type, hidden_act: String
        let architectures: [String]
        let hidden_size, intermediate_size, num_hidden_layers, num_attention_heads: Int
        let vocab_size, num_key_value_heads, max_position_embeddings: Int
        let eos_token_id: Int?
        let tie_word_embeddings, use_sliding_window: Bool?
        let layer_types: [String]?
        let rms_norm_eps, rope_theta: Float?
        let rope_parameters, rope_scaling: Rotary?
    }
    private struct Block: Sendable {
        let inputScale, postScale: [Float]
        let qkv: [Matrix]
        let biases: [[Float]]
        let output, gate, up, down: Matrix
    }

    public let identity: String
    public let attention: Attention
    public let context, width, vocabSize, parameterBytes: Int
    public var layers: Int { blocks.count }
    public var intermediateWidth: Int { blocks[0].up.rows }
    public let eos: Int?
    let theta, epsilon: Float
    private let vocabulary: Vocabulary
    private let embedding, head: Matrix
    private let finalScale: [Float]
    private let blocks: [Block]

    public init(at directory: URL, trustedDigest: String? = nil, budget: Int? = nil) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let url = try AssetInventory.checkedURL(root, "config.json")
        let config = try Evidence.read(Config.self, at: url)
        guard let info = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
            info["quantization_config"] == nil, info["quantization"] == nil,
            config.model_type == "qwen2", config.architectures == ["Qwen2ForCausalLM"],
            config.use_sliding_window != true, config.hidden_act == "silu",
            config.layer_types?.allSatisfy({ $0 == "full_attention" }) != false,
            config.layer_types == nil || config.layer_types?.count == config.num_hidden_layers,
            config.num_attention_heads > 0, config.hidden_size > 0,
            config.hidden_size.isMultiple(of: config.num_attention_heads),
            config.intermediate_size > 0, config.num_hidden_layers > 0, config.vocab_size > 0,
            config.max_position_embeddings > 0
        else { throw AdaptiveError("unsupported dense language model") }
        let rope = config.rope_parameters ?? config.rope_scaling
        theta = rope?.rope_theta ?? config.rope_theta ?? 10000
        epsilon = config.rms_norm_eps ?? 1e-6
        let dim = config.hidden_size / config.num_attention_heads
        try require(
            (rope?.rope_type ?? rope?.type ?? "default") == "default" && dim.isMultiple(of: 2)
                && theta.isFinite && theta > 0 && epsilon.isFinite && epsilon > 0,
            "unsupported rotary configuration")
        let parameters = try Parameters(at: root, budget: budget ?? Resources.current().available / 2)
        identity = parameters.identity
        parameterBytes = parameters.size
        try require(trustedDigest == nil || trustedDigest == identity, "unexpected text model digest")
        vocabulary = try Vocabulary(AssetInventory.checkedURL(root, "tokenizer.json"), prepareEncoding: true)
        let g = try Attention(
            heads: config.num_attention_heads, kvHeads: config.num_key_value_heads, width: dim)
        attention = g
        eos = config.eos_token_id
        let w = config.hidden_size, f = config.intermediate_size
        width = w
        context = config.max_position_embeddings
        vocabSize = config.vocab_size
        embedding = try parameters.matrix("model.embed_tokens.weight", vocabSize, w)
        if config.tie_word_embeddings == true {
            head = embedding
        } else {
            head = try parameters.matrix("lm_head.weight", vocabSize, w)
        }
        finalScale = try parameters.read("model.norm.weight", [w])
        var blocks = [Block]()
        for i in 0..<config.num_hidden_layers {
            let prefix = "model.layers.\(i)."
            func read(_ key: String, _ rows: Int, _ columns: Int) throws -> Matrix {
                try parameters.matrix(prefix + key + ".weight", rows, columns)
            }
            var weights = [Matrix](), biases = [[Float]]()
            for letter in ["q", "k", "v"] {
                let n = letter == "q" ? w : g.kvWidth
                let stem = "self_attn." + letter + "_proj"
                weights.append(try read(stem, n, w))
                biases.append(try parameters.read(prefix + stem + ".bias", [n]))
            }
            blocks.append(
                try Block(
                    inputScale: parameters.read(prefix + "input_layernorm.weight", [w]),
                    postScale: parameters.read(prefix + "post_attention_layernorm.weight", [w]),
                    qkv: weights, biases: biases, output: read("self_attn.o_proj", w, w),
                    gate: read("mlp.gate_proj", f, w), up: read("mlp.up_proj", f, w),
                    down: read("mlp.down_proj", w, f)))
        }
        self.blocks = blocks
    }

    public func tokenize(_ text: String) throws -> [Int] { try vocabulary.encodeWords(text) }
    public func text(_ ids: [Int]) throws -> String { try vocabulary.decode(ids, skipSpecial: true) }

    func angles(_ position: Int) -> ([Float], [Float]) {
        let half = attention.width / 2
        let freqs = (0..<half).map { Float(position) / powf(theta, Float($0) / Float(half)) }
        let cos = freqs.map(cosf), sin = freqs.map(sinf)
        return (cos + cos, sin + sin)
    }

    private func rotate(_ input: Matrix, start: Int) throws -> Matrix {
        var result = input.elements
        let d = attention.width, half = d / 2
        for row in 0..<input.rows {
            let (cos, sin) = angles(start + row)
            for head in 0..<(input.columns / d) {
                let base = row * input.columns + head * d
                for i in 0..<half {
                    let a = input.elements[base + i], b = input.elements[base + half + i]
                    result[base + i] = a * cos[i] - b * sin[i]
                    result[base + half + i] = b * cos[i] + a * sin[i]
                }
            }
        }
        return try Matrix(rows: input.rows, columns: input.columns, result)
    }

    func step(
        _ ids: [Int], at start: Int, pages: [PagedKV]?, on device: ProjectionDevice,
        fused: Bool
    ) throws -> Matrix {
        try require(
            !ids.isEmpty && start >= 0 && ids.count <= context - start
                && ids.allSatisfy { (0..<vocabSize).contains($0) }, "invalid text request")
        var input = [Float]()
        for token in ids {
            input.append(contentsOf: embedding.elements[(token * width)..<((token + 1) * width)])
        }
        var x = try Matrix(rows: ids.count, columns: width, input)
        for (index, layer) in blocks.enumerated() {
            let norm = try x.rmsNorm(gain: layer.inputScale, epsilon: epsilon)
            let packed =
                try fused
                ? device.fused(norm, weights: layer.qkv)
                : layer.qkv.map { try device.project(norm, weights: $0) }
            let q = try rotate(packed[0].adding(layer.biases[0]), start: start)
            let k = try rotate(packed[1].adding(layer.biases[1]), start: start)
            let v = try packed[2].adding(layer.biases[2])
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
                    query: q, key: k, value: v, causalOffset: 0,
                    strategy: .init(heads: .individual, tile: 128))
            }
            x = try x.combine(device.project(attended, weights: layer.output), +)
            let post = try x.rmsNorm(gain: layer.postScale, epsilon: epsilon)
            let activation = try device.project(post, weights: layer.gate).silu()
            let hidden = try activation.combine(device.project(post, weights: layer.up), *)
            x = try x.combine(device.project(hidden, weights: layer.down), +)
        }
        let last = try x.taking(x.rows - 1..<x.rows).rmsNorm(gain: finalScale, epsilon: epsilon)
        return try device.project(last, weights: head)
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

/// One session owns all layers. Failure after any layer write blocks further
/// decoding until reset or a new prefill replaces the sequence.
public actor TextSession {
    private let model: Qwen2
    private let device: ProjectionDevice
    private let fused: Bool
    private let cache: [PagedKV]
    public private(set) var position = 0
    public private(set) var valid = false

    init(model: Qwen2, device: ProjectionDevice, pageSize: Int, fused: Bool, budget: MemoryBudget) throws {
        self.model = model
        self.device = device
        self.fused = fused
        self.cache = try (0..<model.layers).map { _ in
            try PagedKV(attention: model.attention, pageSize: pageSize, limit: model.context, budget: budget)
        }
    }

    public func reset() {
        for page in cache { page.reset() }
        position = 0
        valid = false
    }

    public func prefill(_ ids: [Int]) throws -> Matrix {
        try require(
            !ids.isEmpty && ids.count <= model.context && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt")
        reset()
        return try apply(ids)
    }

    public func decode(_ token: Int) throws -> Matrix {
        try require(
            valid && position < model.context && (0..<model.vocabSize).contains(token), "decode rejected")
        return try apply([token])
    }

    private func apply(_ ids: [Int]) throws -> Matrix {
        do {
            let logits = try model.step(ids, at: position, pages: cache, on: device, fused: fused)
            position += ids.count
            valid = true
            return logits
        } catch {
            if cache.contains(where: { $0.length != position }) {
                valid = false
                for page in cache { page.invalidate() }
                throw AdaptiveError("partial KV write, prefill again. \(error)")
            }
            throw error
        }
    }
}
