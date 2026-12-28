import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

/// Deterministic fixtures with an actual little-endian Safetensors header.
/// No saved checkpoints, network, Python or external converter.
private struct TensorFixture {
    var table = [String: Any]()
    var payload = Data()

    mutating func field(_ name: String, _ shape: [Int], _ values: [Float], type: String = "F32") {
        let start = payload.count
        for value in values {
            switch type {
            case "F16":
                withUnsafeBytes(of: Float16(value).bitPattern.littleEndian) { payload.append(contentsOf: $0) }
            case "BF16":
                withUnsafeBytes(of: UInt16(value.bitPattern >> 16).littleEndian) { payload.append(contentsOf: $0) }
            default:
                withUnsafeBytes(of: value.bitPattern.littleEndian) { payload.append(contentsOf: $0) }
            }
        }
        let info: [String: Any] = ["dtype": type, "shape": shape, "data_offsets": [start, payload.count]]
        table[name] = info
    }

    func write(_ url: URL, metadata: String? = nil) throws {
        var entries = table
        if let metadata { entries["__metadata__"] = ["adaptive.graph": metadata] }
        var header = try JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys])
        while !header.count.isMultiple(of: 8) { header.append(32) }
        let prefix = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
        try (prefix + header + payload).write(to: url, options: .atomic)
    }
}

@Test func embeddedAndAdjacentSafetensorsShareAnExplicitContract() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = dir.appending(path: "network.safetensors")
    let declaration = """
        {"version":2,"inputWidth":2,"output":"y","steps":[
          {"op":"projection","name":"p","inputs":["input"],"weight":"w"},
          {"op":"bias","name":"z","inputs":["p"],"weight":"b"},
          {"op":"cumulativeSum","name":"y","inputs":["z"]}]}
        """
    try Data(declaration.utf8).write(to: dir.appending(path: EditableModel.filename))
    var fields = TensorFixture()
    fields.field("w", [2, 2], [1, 0, 0, 2], type: "BF16")
    fields.field("b", [2], [1, -1], type: "F16")
    try fields.write(file, metadata: declaration)
    let side = dir.appending(path: "weights.safetensors")
    try fields.write(side)
    let options = LoadOptions(plans: PlanDirectory(dir.appending(path: "plans")), budget: 24, learning: .disabled)
    let input = try NDArray([Float(1), 2, 3, 4], [2, 2])
    for url in [file, dir] {
        let model = try await Adaptive.load(model: url, options: options)
        let session = try model.session(capacity: 3)
        let y = try await session.prefill(input)
        let z = try await session.decode(NDArray([Float(5), 6], [1, 2]))
        #expect(try y.values(Float.self) == [2, 3, 6, 10])
        #expect(try z.values(Float.self) == [12, 21])
        #expect(throws: AdmissionFailure.self) { try EditableModel(at: url, budget: 23) }
        #expect(throws: AdaptiveError.self) { try EditableModel(at: url, trustedDigest: "unknown") }
    }
    #expect(throws: AdaptiveError.self) { try EditableModel(at: side) }
    let old = try EditableModel(at: dir).identity.model
    fields.field("unused", [1], [1])
    try fields.write(side)
    #expect(throws: AdaptiveError.self) { try EditableModel(at: dir, trustedDigest: old) }
    #expect(throws: AdaptiveError.self) { try EditableModel(at: dir) }
}

private func writeDecoder(_ family: DenseDecoder.Family, to dir: URL) throws {
    var config: [String: Any] = [
        "model_type": family.rawValue, "hidden_size": 4, "intermediate_size": 6,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "vocab_size": 4, "hidden_act": "silu", "tie_word_embeddings": true,
        "max_position_embeddings": 64, "rms_norm_eps": 1e-5, "rope_theta": 10000,
    ]
    let d = family == .qwen3 ? 4 : 2
    config["head_dim"] = d
    if family == .qwen3 || family == .qwen2 {
        config["use_sliding_window"] = true
        config["max_window_layers"] = 1
        config["sliding_window"] = 3
    }
    if family == .mistral { config["sliding_window"] = 3 }
    if family == .llama { config["attention_bias"] = true; config["mlp_bias"] = true }
    let tokenizer = """
        {"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2,"d":3}},
         "pre_tokenizer":{"type":"Whitespace"},"added_tokens":[]}
        """
    try Data(tokenizer.utf8).write(to: dir.appending(path: "tokenizer.json"))
    try JSONSerialization.data(withJSONObject: config).write(to: dir.appending(path: "config.json"))
    var file = TensorFixture()
    var seed = 0
    func add(_ name: String, _ shape: [Int], gain: Bool = false) {
        seed += 1
        let n = shape.reduce(1, *)
        let values = (0..<n).map { i in gain ? 1 : Float((i * 13 + seed * 7) % 17 - 8) / 32 }
        file.field(name, shape, values)
    }
    add("model.embed_tokens.weight", [4, 4])
    add("model.norm.weight", [4], gain: true)
    for layer in 0..<2 {
        let prefix = "model.layers.\(layer)."
        add(prefix + "input_layernorm.weight", [4], gain: true)
        add(prefix + "post_attention_layernorm.weight", [4], gain: true)
        if family == .qwen3 {
            add(prefix + "self_attn.q_norm.weight", [d], gain: true)
            add(prefix + "self_attn.k_norm.weight", [d], gain: true)
        }
        for item in ["q", "k", "v"] {
            let width = item == "q" ? 2 * d : d
            let key = prefix + "self_attn.\(item)_proj."
            add(key + "weight", [width, 4])
            if family == .llama || family == .qwen2 { add(key + "bias", [width]) }
        }
        add(prefix + "self_attn.o_proj.weight", [4, 2 * d])
        if family == .llama { add(prefix + "self_attn.o_proj.bias", [4]) }
        for item in ["gate", "up", "down"] {
            let key = prefix + "mlp.\(item)_proj."
            let shape = item == "down" ? [4, 6] : [6, 4]
            add(key + "weight", shape)
            if family == .llama { add(key + "bias", [shape[0]]) }
        }
    }
    try file.write(dir.appending(path: "model.safetensors"))
}

@Test func importedDecoderFamiliesUseTheSameExecutableStateIR() async throws {
    for family in [DenseDecoder.Family.llama, .qwen2, .qwen3, .mistral] {
        let dir = try folder()
        defer { try? FileManager.default.removeItem(at: dir) }
        try writeDecoder(family, to: dir)
        let options = LoadOptions(
            plans: PlanDirectory(dir.appending(path: "plans")), mode: .fixed("cpu/paged"), learning: .disabled)
        let handle = try await Adaptive.load(model: dir, options: options)
        guard case .text(let engine) = handle else { Issue.record("expected text import"); continue }
        let workload = engine.model, decoder = workload.model
        #expect(decoder.family == family)
        #expect(decoder.body.stateSchema?.cacheCount == 2)
        let slots = decoder.body.stateSchema?.slots.filter { $0.kind == .keyValue }
        #expect(slots?.map(\.window) == decoder.windows)
        let tokens = try decoder.tokenize("a b c d")
        #expect(tokens == [0, 1, 2, 3])
        let prompt = Prompt(tokens, maximum: 17)
        let cached = try await handle.generate(prompt)
        let reference = try await workload.execute(prompt, route: "cpu/full")
        #expect(cached.output.tokens.count == 17)
        #expect(reference.tokens == cached.output.tokens)
        if workload.identity.routes.contains(where: { $0.id == "sequence/resident-metal" }) {
            let y = try await workload.execute(prompt, route: "sequence/resident-metal")
            #expect(y.tokens == reference.tokens)
            let traffic = try #require(y.residency)
            #expect(traffic.uploadedBytes == (4 + 16) * 4 * 4)
            #expect(traffic.sequenceSubmissions > 0)
        }
    }
}

@Test func generationForecastCoversTheFirstLogitsAndOnlyRemainingDecodeRows() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    try writeDecoder(.mistral, to: dir)
    let handle = try await Adaptive.load(model: dir, options: .init(plans: PlanDirectory(dir)))
    guard case .text(let engine) = handle else { Issue.record("expected text"); return }
    let one = try await handle.estimateGenerationPlacement(promptTokens: 4, maximum: 1)
    let five = try await handle.estimateGenerationPlacement(promptTokens: 4, maximum: 5)
    #expect(one.reference.state?.decodeSteps == 0 && five.reference.state?.decodeSteps == 4)
    #expect(one.reference.state?.capacity == 4 && five.reference.state?.capacity == 8)
    #expect(one.reference.state?.kvBytes == 96 && five.reference.state?.kvBytes == 96)
    #expect(five.reference.compute > one.reference.compute)
    let prompt = Prompt([0, 1, 2, 3], maximum: 5)
    let result = try await handle.generate(prompt, goal: .energy)
    #expect(result.receipt.decision.route == engine.model.baseline)
    #expect(result.receipt.decision.coldStart?.reference.state?.decodeSteps == 4)
    #expect(result.receipt.decision.objective == .performance && result.receipt.decision.estimatedMJ == nil)
    try await engine.model.checkColdRoute(engine.model.baseline, for: result.receipt.request, resources: .current())
    await #expect(throws: AdmissionFailure.self) {
        try await handle.estimateGenerationPlacement(promptTokens: 64, maximum: 2)
    }
}

@Test func generatedTextTransitionsCheckBothOwnersAgainstFullPrefixes() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    try writeDecoder(.mistral, to: dir)
    let handle = try await Adaptive.load(model: dir, options: .init(plans: PlanDirectory(dir)))
    guard case .text(let engine) = handle else { Issue.record("expected text"); return }
    let model = engine.model
    guard let compiler = model.transitionCompiler, let target = compiler.continuationTarget else { return }
    let key = RequestClass(StreamCompiler.openPhase, shape: [4, model.model.width])
    let rates = try await model.probeTransition(key, route: target, capacity: 24, resources: .current())
    #expect(rates.uploadBytes == 96 && rates.downloadBytes == 96)
    #expect(rates.hostMS > 0 && rates.deviceMS > 0 && rates.qualificationMS > 0)
    #expect(compiler.budget.reserved == 0)
    let prompt = Prompt([0, 1, 2, 3], maximum: 17)
    let fixed = try await model.execute(prompt, route: model.baseline)
    #expect(fixed.transfers.isEmpty && fixed.continuation == nil && fixed.routingMS == 0)
}
