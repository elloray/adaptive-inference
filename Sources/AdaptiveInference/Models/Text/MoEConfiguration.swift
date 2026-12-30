import Foundation

/// Supported Hugging Face sparse Mixture-of-Experts Transformer families.
/// Parsed separately from `DenseConfiguration` so dense-only contracts remain intact.
public enum MoEFamily: String, Codable, Hashable, Sendable {
    case qwen2Moe = "qwen2_moe"
    case qwen3Moe = "qwen3_moe"
    case mixtral = "mixtral"
}

/// Validated architecture contract parsed from a Hugging Face MoE `config.json`.
public struct MoEConfiguration: Sendable {
    private struct RawConfig: Decodable {
        struct EndTokens: Decodable {
            let ids: [Int]
            init(from decoder: Decoder) throws {
                let box = try decoder.singleValueContainer()
                if let value = try? box.decode(Int.self) { ids = [value] }
                else { ids = try box.decode([Int].self) }
            }
        }
        let model_type: String
        let hidden_act: String
        let hidden_size: Int
        let num_hidden_layers: Int
        let num_attention_heads: Int
        let num_key_value_heads: Int?
        let head_dim: Int?
        let vocab_size: Int
        let max_position_embeddings: Int
        let num_experts: Int?
        let num_local_experts: Int?
        let num_experts_per_tok: Int
        let moe_intermediate_size: Int?
        let intermediate_size: Int?
        let shared_expert_intermediate_size: Int?
        let norm_topk_prob: Bool?
        let rope_theta: Float?
        let rms_norm_eps: Float?
        let tie_word_embeddings: Bool?
        let attention_bias: Bool?
        let eos_token_id: EndTokens?
    }

    public let family: MoEFamily
    public let hiddenSize: Int
    public let layers: Int
    public let attention: Attention
    public let vocabSize: Int
    public let maxPositionEmbeddings: Int
    public let numExperts: Int
    public let topK: Int
    public let moeIntermediateSize: Int
    public let sharedExpertIntermediateSize: Int?
    public let normTopKProb: Bool
    public let tieWordEmbeddings: Bool
    public let attentionBias: Bool
    public let ropeTheta: Float
    public let rmsNormEps: Float
    public let stopTokens: Set<Int>

    public static func read(_ url: URL) throws -> MoEConfiguration {
        let length = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
        try require((1...(1 << 20)).contains(length), "invalid MoE configuration length")
        let data = try Data(contentsOf: url)
        try require(data.count == length, "MoE configuration size changed during read")
        return try parse(data)
    }

    public static func parse(_ data: Data) throws -> MoEConfiguration {
        let raw = try JSONDecoder().decode(RawConfig.self, from: data)
        guard let family = MoEFamily(rawValue: raw.model_type) else {
            throw AdaptiveError("unsupported MoE model_type: \(raw.model_type)")
        }
        try require(raw.hidden_act == "silu", "unsupported MoE hidden_act: \(raw.hidden_act)")
        try require(
            raw.hidden_size > 0 && (1...1024).contains(raw.num_hidden_layers)
                && raw.num_attention_heads > 0 && raw.vocab_size > 0
                && (1...Int(Int32.max)).contains(raw.max_position_embeddings),
            "invalid MoE dimensions")

        let experts = raw.num_experts ?? raw.num_local_experts ?? 0
        try require(experts >= 2, "MoE requires at least 2 experts")
        try require((1...experts).contains(raw.num_experts_per_tok), "invalid num_experts_per_tok")

        let expertHidden = raw.moe_intermediate_size ?? (family == .mixtral ? (raw.intermediate_size ?? 0) : 0)
        try require(expertHidden > 0, "missing MoE expert intermediate size")
        if let shared = raw.shared_expert_intermediate_size {
            try require(shared > 0, "invalid shared_expert_intermediate_size")
        }

        let heads = raw.num_attention_heads
        let kvHeads = raw.num_key_value_heads ?? heads
        let headDim: Int
        if let explicit = raw.head_dim {
            headDim = explicit
        } else if family == .qwen3Moe {
            headDim = 128
        } else {
            try require(raw.hidden_size.isMultiple(of: heads), "hidden_size not divisible by num_attention_heads")
            headDim = raw.hidden_size / heads
        }
        try require(headDim > 0 && headDim.isMultiple(of: 2), "MoE head_dim must be positive and even")
        let attention = try Attention(heads: heads, kvHeads: kvHeads, width: headDim)

        let theta = raw.rope_theta ?? (family == .mixtral ? 1_000_000 : 10_000)
        let eps = raw.rms_norm_eps ?? 1e-6
        try require(theta.isFinite && theta > 0 && eps.isFinite && eps > 0, "invalid MoE RoPE/RMSNorm parameters")

        var stops = Set<Int>()
        if let ids = raw.eos_token_id?.ids {
            for id in ids {
                try require((0..<raw.vocab_size).contains(id), "invalid MoE eos_token_id")
                stops.insert(id)
            }
        }

        return MoEConfiguration(
            family: family,
            hiddenSize: raw.hidden_size,
            layers: raw.num_hidden_layers,
            attention: attention,
            vocabSize: raw.vocab_size,
            maxPositionEmbeddings: raw.max_position_embeddings,
            numExperts: experts,
            topK: raw.num_experts_per_tok,
            moeIntermediateSize: expertHidden,
            sharedExpertIntermediateSize: raw.shared_expert_intermediate_size,
            normTopKProb: raw.norm_topk_prob ?? (family != .qwen2Moe),
            tieWordEmbeddings: raw.tie_word_embeddings ?? false,
            attentionBias: raw.attention_bias ?? (family == .qwen2Moe),
            ropeTheta: theta,
            rmsNormEps: eps,
            stopTokens: stops)
    }
}
