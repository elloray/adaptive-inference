import Foundation

/// Convert supported Hugging Face configuration conventions to a single
/// operator contract. Family-specific defaults stop here, before scheduling.
struct DenseConfiguration: Decodable {
    struct Rotary: Decodable {
        let rope_theta: Float?
        let rope_type, type: String?
        let partial_rotary_factor: Float?
    }
    struct EndTokens: Decodable {
        let ids: [Int]
        init(from decoder: Decoder) throws {
            let box = try decoder.singleValueContainer()
            if let value = try? box.decode(Int.self) { ids = [value] }
            else { ids = try box.decode([Int].self) }
        }
    }

    let model_type, hidden_act: String
    let architectures: [String]?
    let hidden_size, intermediate_size, num_hidden_layers, num_attention_heads: Int
    let vocab_size, max_position_embeddings: Int
    let num_key_value_heads, head_dim, sliding_window, max_window_layers: Int?
    let eos_token_id: EndTokens?
    let attention_bias, mlp_bias, tie_word_embeddings, use_sliding_window: Bool?
    let layer_types: [String]?
    let rms_norm_eps, rope_theta, partial_rotary_factor: Float?
    let rope_parameters, rope_scaling: Rotary?

    struct Layout {
        let family: DenseDecoder.Family
        let attention: Attention
        let windows: [Int?]
        let theta, epsilon: Float
        let qkvBias, outputBias, headNorm, mlpBias: Bool
    }

    static func read(_ url: URL) throws -> (DenseConfiguration, Layout) {
        let length = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
        try require((1...(1 << 20)).contains(length), "invalid text configuration length")
        let bytes = try Data(contentsOf: url)
        let config = try JSONDecoder().decode(Self.self, from: bytes)
        guard bytes.count == length, let info = try JSONSerialization.jsonObject(with: bytes) as? [String: Any],
            let family = DenseDecoder.Family(rawValue: config.model_type),
            info["quantization_config"] == nil, info["quantization"] == nil, info["auto_map"] == nil,
            info["num_local_experts"] == nil, info["num_experts"] == nil, info["sliding_window_pattern"] == nil,
            config.hidden_act == "silu",
            config.layer_types?.allSatisfy({ $0 == "full_attention" || $0 == "sliding_attention" }) != false,
            config.layer_types == nil || config.layer_types?.count == config.num_hidden_layers,
            config.num_attention_heads > 0, config.hidden_size > 0,
            config.intermediate_size > 0, (1...1024).contains(config.num_hidden_layers), config.vocab_size > 0,
            (1...Int(Int32.max)).contains(config.max_position_embeddings),
            config.eos_token_id?.ids.allSatisfy({ (0..<config.vocab_size).contains($0) }) != false
        else { throw AdaptiveError("unsupported dense language model") }

        let architecture: String
        let windows: [Int?]
        let n = config.num_hidden_layers
        switch family {
        case .qwen2, .qwen3:
            architecture = family == .qwen2 ? "Qwen2ForCausalLM" : "Qwen3ForCausalLM"
            // Transformers 4.57 uses full attention on the first N layers
            // unless the export gives an explicit per-layer mask type.
            let prefix = config.max_window_layers ?? 28
            let enabled = config.use_sliding_window == true
            let width = config.sliding_window ?? 4096
            try require(
                prefix >= 0 && (!enabled || (width > 0 && !(info["sliding_window"] is NSNull))),
                "invalid sliding attention configuration")
            windows = try (0..<n).map { i in
                let local = config.layer_types.map { $0[i] == "sliding_attention" } ?? (enabled && i >= prefix)
                try require(!local || enabled, "sliding layer without an enabled attention window")
                return local ? width : nil
            }
        case .llama:
            architecture = "LlamaForCausalLM"
            try require(config.sliding_window == nil && config.use_sliding_window != true, "unknown Llama window")
            windows = Array(repeating: nil, count: n)
        case .mistral:
            architecture = "MistralForCausalLM"
            let window = info["sliding_window"] is NSNull ? nil : (config.sliding_window ?? 4096)
            try require(
                (window ?? 1) > 0 && config.attention_bias != true && config.use_sliding_window == nil,
                "invalid Mistral attention configuration")
            windows = Array(repeating: window, count: n)
        }
        try require(
            (config.architectures == nil || config.architectures == [architecture])
                && (family == .llama || config.mlp_bias != true)
                && (config.layer_types == nil ||
                    config.layer_types == windows.map { $0 == nil ? "full_attention" : "sliding_attention" }),
            "unsupported language architecture or bias")

        let divisor = config.num_attention_heads
        let dimension: Int
        if let size = config.head_dim { dimension = size }
        else if family == .qwen3 { dimension = 128 }
        else {
            try require(config.hidden_size.isMultiple(of: divisor), "missing head dimension")
            dimension = config.hidden_size / divisor
        }
        let attention = try Attention(
            heads: divisor, kvHeads: config.num_key_value_heads ?? divisor, width: dimension)
        let rotary = config.rope_parameters ?? config.rope_scaling
        let theta = rotary?.rope_theta ?? config.rope_theta ?? 10000
        let epsilon = config.rms_norm_eps ?? 1e-6
        for case let parameters? in [config.rope_scaling, config.rope_parameters] {
            let standard = (parameters.rope_type ?? "default") == "default" && (parameters.type ?? "default") == "default"
            try require(
                standard && (parameters.partial_rotary_factor ?? 1) == 1 && (parameters.rope_theta ?? theta) == theta,
                "unsupported rotary configuration")
        }
        try require(
            (config.rope_theta ?? theta) == theta && (config.partial_rotary_factor ?? 1) == 1
                && dimension.isMultiple(of: 2) && theta.isFinite && theta > 0
                && epsilon.isFinite && epsilon > 0,
            "unsupported rotary configuration")
        let bias = config.attention_bias ?? false
        return (config, Layout(
            family: family, attention: attention, windows: windows, theta: theta, epsilon: epsilon,
            qkvBias: family == .qwen2 || bias, outputBias: family != .qwen2 && bias,
            headNorm: family == .qwen3, mlpBias: config.mlp_bias ?? false))
    }
}
