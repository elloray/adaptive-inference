import CoreAI
import Foundation

/// A verified read-only model. Model-specific dimensions are confined to the importer.
public struct QwenASR: Sendable {
    private struct Metadata: Decodable {
        struct Language: Decodable {
            let hidden_size, vocab_size, argmax_block_size, max_context_length: Int
            let eos_token_ids: [Int]
            let fused_decode: Bool
        }
        let kind: String
        let asr: [String: Int]
        let language: Language
    }

    public let identity: String
    public let root: URL
    let vocabulary: Vocabulary
    let prefix, suffix: [Int]
    let end: Set<Int>
    let context, width, vocabSize, stride: Int
    let decoderFileBytes: Int
    private let embedding: TensorFile
    private let scaleOffset, weightOffset: Int

    public init(at directory: URL, trustedDigest: String? = nil) throws {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let inventory = try AssetInventory.verify(
            at: root, manifest: "echo-model.json", trustedDigest: trustedDigest,
            required: ["metadata.json", "embed_tokens.safetensors", "tokenizer/tokenizer.json"],
            programs: ["audio_encoder.aimodel", "decoder.aimodel"])
        let meta = try Evidence.read(Metadata.self, at: root.appending(path: "metadata.json"))
        let language = meta.language
        let required = [
            "sample_rate": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 128,
            "window_frames": 800, "window_tokens": 104,
        ]
        guard inventory.version == 1, meta.kind == "asr", language.fused_decode,
            language.hidden_size == 2048, language.max_context_length == 1024,
            language.vocab_size == 151936, language.argmax_block_size == 128,
            !language.eos_token_ids.isEmpty,
            required.allSatisfy({ meta.asr[$0.key] == $0.value }),
            let start = meta.asr["audio_start_token_id"], let stop = meta.asr["audio_end_token_id"]
        else {
            throw AdaptiveError("unsupported speech model configuration")
        }
        self.root = root
        self.identity = inventory.sha256
        var bytes = 0
        for item in inventory.files where item.path == "decoder.aimodel" || item.path.hasPrefix("decoder.aimodel/") {
            try require(item.bytes >= 0 && item.bytes <= Int.max - bytes, "invalid speech decoder size")
            bytes += item.bytes
        }
        try require(bytes > 0, "empty speech decoder")
        decoderFileBytes = bytes
        let tokenizer = try Vocabulary(root.appending(path: "tokenizer/tokenizer.json"))
        try require(tokenizer.isByteLevel, "expected ByteLevel BPE speech output")
        vocabulary = tokenizer
        let open = try tokenizer.token("<|im_start|>")
        let close = try tokenizer.token("<|im_end|>")
        let newline = try tokenizer.token("Ċ")
        prefix = try [
            open, tokenizer.token("system"), newline, close, newline, open, tokenizer.token("user"), newline,
            start,
        ]
        suffix = try [stop, close, newline, open, tokenizer.token("assistant"), newline]
        end = Set(language.eos_token_ids)
        context = language.max_context_length
        width = language.hidden_size
        vocabSize = language.vocab_size
        stride = language.argmax_block_size
        let file = try TensorFile(root.appending(path: "embed_tokens.safetensors"))
        weightOffset = try file.offset("weight", [vocabSize, width], types: ["I8"])
        scaleOffset = try file.offset("scale", [vocabSize], types: ["F16"])
        embedding = file
    }

    func write(_ token: Int, at index: Int, into storage: inout [Float16]) throws {
        try require(
            (0..<vocabSize).contains(token) && (0..<context).contains(index),
            "invalid embedding position or token")
        try embedding.bytes.withUnsafeBytes { bytes in
            let scale = Float(bytes.loadUnaligned(fromByteOffset: scaleOffset + token * 2, as: Float16.self))
            try require(
                scale.isFinite && abs(scale) <= Float(Float16.greatestFiniteMagnitude) / 128,
                "invalid embedding scale")
            let ptr = (bytes.baseAddress! + weightOffset + token * width).assumingMemoryBound(to: Int8.self)
            for i in 0..<width { storage[index * width + i] = Float16(Float(ptr[i]) * scale) }
        }
    }
}

public struct Transcript: Sendable {
    public let text: String
    public let tokens: [Int]
    /// Terminal choice is separate from emitted text and the decode step count.
    public let stopToken: Int
    public let audioTokens: Int
    public let prefillCalls: Int
    /// Encoder time includes work concurrent with prefill. Prefill time counts
    /// only the remaining wall time, so the four stages can be summed.
    public let featureMS, encoderMS, prefillMS, decodeMS: Double
    /// Intersection of measured host call intervals, not a hardware counter.
    public let overlapMS: Double
}

public func milliseconds(_ time: Duration) -> Double {
    let c = time.components
    return Double(c.seconds) * 1000 + Double(c.attoseconds) * 1e-15
}

/// Direct execution is also the reference path. Routing is a separate layer.
/// No transcription, embedding or mutable decoder state survives an utterance here.
public struct SpeechRunner: Sendable {
    public let package: QwenASR
    public let decoderPreference: Preference
    public let encoderPreferences: Set<Preference>
    public let stateBudget: MemoryBudget?
    public let stateBytes: Int
    public let encoderFailures: [Preference: String]
    public let decoderLoading: ProgramLoading?
    public let encoderLoading: [Preference: ProgramLoading]
    private let encoders: [Preference: Program]
    private let decoder: Program
    private let decoderAsset: Artifact?
    private let widths: [Int]

    public init(
        _ package: QwenASR, encoders preferences: Set<Preference> = [.system],
        decoder preference: Preference = .system, optional: Set<Preference> = [],
        store: ProgramStore? = nil, stateBudget: MemoryBudget? = nil
    ) async throws {
        try require(!preferences.isEmpty, "no encoder")
        self.package = package
        self.stateBudget = stateBudget
        self.decoderPreference = preference
        // Load the largest asset before the smaller encoders to bound peak memory.
        let decoderURL = package.root.appending(path: "decoder.aimodel")
        if let store {
            let asset = try Artifact.open(decoderURL)
            decoderAsset = asset
            let opened = try await store.open(asset, preference: preference, required: ["extend_1024_8"])
            decoder = opened.program
            decoderLoading = opened.loading
        } else {
            decoderAsset = nil
            decoder = try await Program(asset: decoderURL, preference: preference, required: ["extend_1024_8"])
            decoderLoading = nil
        }
        stateBytes = try decoder.stateBytes(for: "extend_1024_8")
        let encoderURL = package.root.appending(path: "audio_encoder.aimodel")
        let artifact = try store == nil ? nil : Artifact.open(encoderURL)
        var details = [Preference: ProgramLoading]()
        var loaded = [Preference: Program]()
        var failures = [Preference: String]()
        for device in preferences.sorted(by: { $0.rawValue < $1.rawValue }) {
            do {
                if let store, let artifact {
                    let opened = try await store.open(artifact, preference: device, required: ["main"])
                    loaded[device] = opened.program
                    details[device] = opened.loading
                } else {
                    loaded[device] = try await Program(
                        asset: encoderURL, preference: device, required: ["main"])
                }
            } catch is CancellationError { throw CancellationError() } catch {
                guard optional.contains(device) else { throw error }
                failures[device] = String(describing: error)
            }
        }
        try require(!loaded.isEmpty, "no usable encoder")
        encoderPreferences = Set(loaded.keys)
        encoderFailures = failures
        encoderLoading = details
        encoders = loaded
        widths = try Self.checkedWidths(decoder)
    }

    /// The new decoder has its own program and creates a fresh mutable
    /// state for each request. The encoder handles and verified weights
    /// are reused without retaining another copy of the primary decoder.
    init(sharing source: SpeechRunner, decoder preference: Preference) async throws {
        guard let asset = source.decoderAsset, preference == .gpu || preference == .cpu else {
            throw AdmissionFailure.unavailable
        }
        let store = try ProgramStore(capacity: 1)
        let opened = try await store.open(asset, preference: preference, required: ["extend_1024_8"])
        package = source.package
        stateBudget = source.stateBudget
        decoderPreference = preference
        decoder = opened.program
        decoderAsset = asset
        decoderLoading = opened.loading
        stateBytes = try opened.program.stateBytes(for: "extend_1024_8")
        widths = try Self.checkedWidths(opened.program)
        encoderPreferences = source.encoderPreferences
        encoderFailures = source.encoderFailures
        encoderLoading = source.encoderLoading
        encoders = source.encoders
        try require(widths == source.widths && stateBytes == source.stateBytes, "incompatible speech decoder variant")
    }

    private static func checkedWidths(_ decoder: Program) throws -> [Int] {
        var valid = [Int]()
        for n in [64, 16, 8] {
            guard let d = decoder.descriptors["extend_1024_\(n)"] else { continue }
            try require(
                Set(d.stateNames) == ["key_cache", "value_cache"]
                    && Set(d.inputNames) == ["position_ids", "in_step", "target_pos_f16", "transformer_input"]
                    && d.outputNames.contains("next_token_pair"), "unsupported decoder ABI")
            valid.append(n)
        }
        try require(valid.contains(8), "missing speech decode entry")
        return valid
    }

    func encode(_ blocks: [MelBank.Block], on device: Preference) async throws -> [Float16] {
        guard let encoder = encoders[device] else {
            throw AdaptiveError("encoder \(device.rawValue) not resident")
        }
        var audio = [Float16]()
        for block in blocks {
            let inputs = try [
                "mel_chunks": NDArray(block.chunks, [8, 1, 128, 100]),
                "attention_mask": NDArray(block.mask, [1, 1, 1, 104]),
            ]
            let result = try await encoder.run("main", inputs: inputs)
            let y = try result.tensor("audio_embeds").values(Float16.self, shape: [1, 104, 1, package.width])
            try require(y.allSatisfy(\.isFinite), "non-finite encoder output")
            audio.append(contentsOf: y.prefix(block.valid * package.width))
        }
        return audio
    }

    public func transcribe(
        _ input: Waveform, encoder device: Preference = .system,
        prefill: Prefill = .greedy, limit: Int = 256
    ) async throws -> Transcript {
        let started = ContinuousClock.now
        // Reserve before encoding when an application shares a state budget.
        // Leave the unbudgeted reference path's allocation timing unchanged.
        let reserved = try stateBudget.map { try decoder.makeState(for: "extend_1024_8", budget: $0) }
        let blocks = try MelBank.shared.blocks(input.samples)
        let features = ContinuousClock.now
        var cursor = package.prefix.count
        var readiness = [cursor]
        for block in blocks {
            cursor += block.valid
            readiness.append(cursor)
        }
        let audioTokens = cursor - package.prefix.count
        let length = cursor + package.suffix.count
        try require(limit > 0 && limit <= package.context - length, "speech request exceeds context")
        readiness[blocks.count] = length
        // This export has causal attention and already rewrites aligned tails
        // during generation. State remains pinned across all calls.
        let calls = try prefill.schedule(
            ready: readiness, widths: widths, capacity: package.context, canRewrite: true)
        var sequence = [Float16](repeating: 0, count: package.context * package.width)
        for (i, t) in package.prefix.enumerated() { try package.write(t, at: i, into: &sequence) }
        for (i, t) in package.suffix.enumerated() {
            try package.write(t, at: length - package.suffix.count + i, into: &sequence)
        }
        var encoderMS = 0.0, overlapMS = 0.0
        var token = -1
        var next = 0
        var destination = package.prefix.count * package.width
        let state: ProgramState
        if let first = calls.first, first.after < blocks.count {
            state = try reserved ?? decoder.makeState(for: "extend_1024_8")
            for (index, block) in blocks.enumerated() {
                try Task.checkCancellation()
                // At most one producer is in flight. Its output is never used
                // until the prior prefix has finished writing this session's KV.
                async let producer = timedEncode(block, on: device)
                let begin = ContinuousClock.now
                let before = next
                while next < calls.count && calls[next].after == index {
                    let step = calls[next]
                    token = try await extend(
                        sequence, state, offset: step.offset, n: step.width, count: step.take)
                    next += 1
                }
                let end = ContinuousClock.now
                let part = try await producer
                encoderMS += milliseconds(part.end - part.begin)
                if next != before {
                    overlapMS += max(0, milliseconds(min(part.end, end) - max(part.begin, begin)))
                }
                sequence.replaceSubrange(destination..<(destination + part.values.count), with: part.values)
                destination += part.values.count
            }
        } else {
            let begin = ContinuousClock.now
            let audio = try await encode(blocks, on: device)
            encoderMS = milliseconds(.now - begin)
            sequence.replaceSubrange(destination..<(destination + audio.count), with: audio)
            state = try reserved ?? decoder.makeState(for: "extend_1024_8")
        }
        for step in calls.dropFirst(next) {
            token = try await extend(sequence, state, offset: step.offset, n: step.width, count: step.take)
        }
        let prefilled = ContinuousClock.now
        var generated = [Int]()
        while !package.end.contains(token) {
            try require(generated.count < limit, "no end of speech within token limit")
            let position = length + generated.count
            generated.append(token)
            try package.write(token, at: position, into: &sequence)
            // Recompute the aligned tail, including retained prompt rows, exactly once.
            token = try await extend(sequence, state, offset: position / 8 * 8, n: 8, count: position % 8 + 1)
        }
        let output = try package.vocabulary.decode(generated)
        guard let marker = output.range(of: "<asr_text>") else { throw AdaptiveError("missing ASR marker") }
        let text = output[marker.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
        try require(!text.isEmpty, "empty speech output")
        return Transcript(
            text: text, tokens: generated, stopToken: token, audioTokens: audioTokens,
            prefillCalls: calls.count,
            featureMS: milliseconds(features - started), encoderMS: encoderMS,
            prefillMS: max(0, milliseconds(prefilled - features) - encoderMS),
            decodeMS: milliseconds(.now - prefilled), overlapMS: overlapMS)
    }

    private func timedEncode(_ block: MelBank.Block, on device: Preference) async throws
        -> (values: [Float16], begin: ContinuousClock.Instant, end: ContinuousClock.Instant)
    {
        let start = ContinuousClock.now
        let values = try await encode([block], on: device)
        return (values, start, .now)
    }

    private func extend(
        _ sequence: [Float16], _ state: ProgramState,
        offset: Int, n: Int, count: Int
    ) async throws -> Int {
        let name = "extend_1024_\(n)"
        try require(offset + n <= package.context, "invalid padded extent")
        let rows = Array(sequence[(offset * package.width)..<((offset + n) * package.width)])
        let inputs = try [
            "transformer_input": NDArray(rows, [1, n, 1, package.width]),
            "position_ids": NDArray((offset..<(offset + n)).map(UInt16.init), [1, n]),
            "in_step": NDArray([Int32(offset)], [1]),
            "target_pos_f16": NDArray([Float16(offset + count - 1)], [1, 1, 1, 1]),
        ]
        let result = try await decoder.run(name, inputs: inputs, state: state)
        // The 64-token entry retains singleton spatial axes on some exports.
        let output = try result.tensor("next_token_pair")
        try require(output.shape == [1, 2] || output.shape == [1, 2, 1, 1], "expected two token coordinates")
        let pair = try output.values(Float16.self)
        try require(
            pair.allSatisfy { $0.isFinite && $0 >= 0 && $0.rounded() == $0 } && Int(pair[1]) < package.stride,
            "invalid token pair")
        let id = Int(pair[0]) * package.stride + Int(pair[1])
        try require(id < package.vocabSize, "token outside vocabulary")
        return id
    }
}
