import Foundation
import Metal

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
    private let weightLocations: [String: Parameters.WeightLocation]
    private let headWeightName: String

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
                headWeightName = "lm_head.weight"
            } else {
                headWeightName = "model.embed_tokens.weight"
            }
            head = embedding
        } else {
            head = try read("lm_head.weight", config.vocab_size, w)
            headWeightName = "lm_head.weight"
        }
        weightLocations = parameters.locations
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

    /// Names of all safetensors parameters available for zero-copy `mmap` mapping.
    public var mappedWeightNames: Set<String> { Set(weightLocations.keys) }

    /// Zero-copy maps a parameter tensor directly from its Safetensors shard on disk
    /// into a page-aligned `MTLBuffer` (when `device != nil`) without inflating to FP32.
    public func mapWeight(named name: String, device: (any MTLDevice)? = nil) throws -> MappedWeightBuffer {
        guard let loc = weightLocations[name] else {
            throw AdaptiveError("unknown or unmappable parameter \(name)")
        }
        return try MappedWeightBuffer(
            file: loc.url, fileOffset: loc.fileOffset, byteCount: loc.byteCount,
            shape: loc.shape, dtype: loc.dtype, device: device)
    }

    func logits(_ x: Matrix, device: ProjectionDevice = .cpu) throws -> Matrix {
        let last = try x.taking(x.rows - 1..<x.rows).rmsNorm(gain: finalScale, epsilon: epsilon)
        return try device.project(last, weights: head)
    }

    /// Projects every row of hidden states `x` (`[rows, width]`) through `finalScale`
    /// and `lm_head` to `[rows, vocabSize]`, used for batched speculative verification.
    func allLogits(_ x: Matrix, device: ProjectionDevice = .cpu) throws -> Matrix {
        let normed = try x.rmsNorm(gain: finalScale, epsilon: epsilon)
        return try device.project(normed, weights: head)
    }

    /// Estimates additional GPU memory (bytes) required to materialize `MetalLanguageHead`.
    /// Returns 0 for FP16 only when the on-disk shard can actually be zero-copy
    /// `mmap`-aliased within `maxBufferLength`.
    func estimatedGPUHeadBytes(
        quantized4Bit: Bool, maxBufferLength: Int? = nil, groupSize: Int = 64
    ) throws -> Int {
        let elements = try product([vocabSize, width])
        if quantized4Bit && width >= 8 {
            let group = min(groupSize, width)
            let groups = (width - 1) / group + 1
            let packedBytes = (elements + 1) / 2
            let scaleBytes = try product([vocabSize, groups, MemoryLayout<Float>.stride])
            return packedBytes + scaleBytes
        }
        if let loc = weightLocations[headWeightName], loc.dtype == .float16,
            loc.fileOffset.isMultiple(of: 4)
        {
            let pageSize = Int(getpagesize())
            let intraPage = loc.fileOffset % pageSize
            let alignedLength = ((intraPage + loc.byteCount + pageSize - 1) / pageSize) * pageSize
            if maxBufferLength == nil || alignedLength <= maxBufferLength! {
                return 0
            }
        }
        return try product([elements, MemoryLayout<Float16>.stride])
    }

    /// Prepares a GPU-resident FP16 or 4-bit quantized vocabulary head so large
    /// vocabularies (e.g., 152K tokens) execute on Metal 4 and return only the
    /// argmax token ID instead of transferring FP32 logits to CPU.
    /// When `quantized4Bit == false` and the on-disk head shard is 4-byte-aligned
    /// FP16, this uses zero-copy `mmap` -> `MTLBuffer` aliasing directly from disk.
    public func makeGPUHead(on metal: MetalExecutor, quantized4Bit: Bool = true, groupSize: Int = 64) throws
        -> MetalLanguageHead
    {
        if !quantized4Bit, let loc = weightLocations[headWeightName], loc.dtype == .float16 {
            if let mapped = try? mapWeight(named: headWeightName, device: metal.device),
                mapped.byteOffset.isMultiple(of: 4),
                let head = try? MetalLanguageHead(
                    mappedHead: mapped, finalScale: finalScale, epsilon: epsilon, metal: metal)
            {
                return head
            }
        }
        return try MetalLanguageHead(
            head: head, finalScale: finalScale, epsilon: epsilon, metal: metal,
            quantized4Bit: quantized4Bit, groupSize: groupSize)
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

    /// Builds one row-independent, ANE-fusible `TensorRegion` per layer covering
    /// the entire FFN/MLP sub-block (`postNorm -> fused(gate_proj, up_proj) ->
    /// SiLU -> multiply -> down_proj -> residual add`).
    func mlpRegions() throws -> [TensorRegion] {
        let f = intermediateWidth
        return try blocks.map { layer in
            var steps = [TensorProgram.Step]()
            var weights = [String: Matrix]()
            var widths = [String: Int]()

            weights["postScale"] = try Matrix(rows: 1, columns: width, layer.postScale)
            steps.append(.init("post", .normalize(.rmsNorm, gain: "postScale", bias: nil, epsilon: epsilon), inputs: ["x"]))
            widths["post"] = width

            weights["gate"] = layer.gate
            steps.append(.init("gate_raw", .projection("gate"), inputs: ["post"]))
            widths["gate_raw"] = f
            var gateNode = "gate_raw"
            if let gb = layer.gateBias {
                weights["gateBias"] = try Matrix(rows: 1, columns: f, gb)
                steps.append(.init("gate_b", .bias("gateBias"), inputs: [gateNode]))
                widths["gate_b"] = f
                gateNode = "gate_b"
            }
            steps.append(.init("gate_act", .silu, inputs: [gateNode]))
            widths["gate_act"] = f

            weights["up"] = layer.up
            steps.append(.init("up_raw", .projection("up"), inputs: ["post"]))
            widths["up_raw"] = f
            var upNode = "up_raw"
            if let ub = layer.upBias {
                weights["upBias"] = try Matrix(rows: 1, columns: f, ub)
                steps.append(.init("up_b", .bias("upBias"), inputs: [upNode]))
                widths["up_b"] = f
                upNode = "up_b"
            }

            steps.append(.init("hidden", .multiply, inputs: ["gate_act", upNode]))
            widths["hidden"] = f

            weights["down"] = layer.down
            steps.append(.init("down_raw", .projection("down"), inputs: ["hidden"]))
            widths["down_raw"] = width
            var downNode = "down_raw"
            if let db = layer.downBias {
                weights["downBias"] = try Matrix(rows: 1, columns: width, db)
                steps.append(.init("down_b", .bias("downBias"), inputs: [downNode]))
                widths["down_b"] = width
                downNode = "down_b"
            }

            steps.append(.init("out", .add, inputs: ["x", downNode]))
            widths["out"] = width

            return TensorRegion(
                input: "x", output: "out", inputWidth: width, outputWidth: width,
                steps: steps, weights: weights, widths: widths)
        }
    }

    /// Runs a full prompt prefill while capturing per-layer K/V tensors for
    /// cross-device GPU decode handoff, optionally executing each layer's MLP
    /// block via a caller-provided asynchronous accelerator (e.g. Core ML ANE).
    func prefillWithAccelerator(
        _ ids: [Int],
        mlpOverride: (@Sendable (Int, Matrix) async throws -> Matrix?)?
    ) async throws -> (keys: [[Float]], values: [[Float]], logits: Matrix, acceleratedLayers: Int) {
        try require(
            !ids.isEmpty && ids.count <= context && ids.allSatisfy { (0..<vocabSize).contains($0) },
            "invalid accelerated prefill prompt")
        var x = try embed(ids)
        var layerKeys = [[Float]]()
        var layerValues = [[Float]]()
        layerKeys.reserveCapacity(blocks.count)
        layerValues.reserveCapacity(blocks.count)
        var accelerated = 0

        for (index, layer) in blocks.enumerated() {
            try Task.checkCancellation()
            let norm = try x.rmsNorm(gain: layer.inputScale, epsilon: epsilon)
            let packed = try ProjectionDevice.cpu.fused(norm, weights: layer.qkv)
            let q = try positioned(packed[0], bias: layer.biases?[0], gain: layer.qNorm, start: 0)
            let k = try positioned(packed[1], bias: layer.biases?[1], gain: layer.kNorm, start: 0)
            let v = try packed[2].offset(layer.biases?[2])
            layerKeys.append(k.elements)
            layerValues.append(v.elements)

            let attended = try attention.evaluate(
                query: q, key: k, value: v, causalOffset: 0, window: windows[index],
                strategy: .init(heads: .individual, tile: 128))
            x = try x.combine(
                ProjectionDevice.cpu.project(attended, weights: layer.output).offset(layer.outputBias), +)

            if let mlpOverride, let nextX = try await mlpOverride(index, x) {
                x = nextX
                accelerated += 1
            } else {
                let post = try x.rmsNorm(gain: layer.postScale, epsilon: epsilon)
                let activation = try ProjectionDevice.cpu.project(post, weights: layer.gate)
                    .offset(layer.gateBias).silu()
                let hidden = try activation.combine(
                    ProjectionDevice.cpu.project(post, weights: layer.up).offset(layer.upBias), *)
                x = try x.combine(
                    ProjectionDevice.cpu.project(hidden, weights: layer.down).offset(layer.downBias), +)
            }
        }
        let finalLogits = try logits(x, device: .cpu)
        return (layerKeys, layerValues, finalLogits, accelerated)
    }

    func stepHidden(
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
        return x
    }

    func step(
        _ ids: [Int], at start: Int, pages: [PagedKV]?, on device: ProjectionDevice,
        fused: Bool
    ) throws -> Matrix {
        let x = try stepHidden(ids, at: start, pages: pages, on: device, fused: fused)
        return try logits(x, device: device)
    }

    public func session(
        device: ProjectionDevice = .cpu, pageSize: Int = 16, fused: Bool = false,
        budget: MemoryBudget? = nil, precision: KVStoragePrecision = .float32
    ) throws -> TextSession {
        try TextSession(
            model: self, device: device, pageSize: pageSize, fused: fused,
            budget: budget ?? MemoryBudget(bytes: Resources.current().available / 2),
            precision: precision)
    }
}

private extension Matrix {
    func offset(_ bias: [Float]?) throws -> Matrix {
        guard let bias else { return self }
        return try adding(bias)
    }
}
