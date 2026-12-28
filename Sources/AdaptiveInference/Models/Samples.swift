import Foundation

/// Data-only setup samples. Only the explicit CLI/API accepts paths outside
/// the package. A bundled sample can never select a model, route or program.
public extension TuningInputs {
    private struct Batch<T: Codable>: Codable {
        let examples: [T]
        let qualification: [T]
    }

    private struct Bundle<T: Codable>: Decodable {
        let version: Int
        let model: String?
        let batches: [Batch<T>]
    }

    private struct Tokens: Codable {
        let tokens: [Int]
        let maximum: Int
    }

    /// The caller owns this input list, including any external WAV paths.
    static func read(from source: URL, for model: URL) throws -> Self {
        try decode(Data(contentsOf: source), root: source.deletingLastPathComponent(), model: model)
    }

    /// Keep single-file tensor and Core AI assets byte-for-byte unchanged.
    static func sampleURL(for model: URL) -> URL {
        let format = EditableModel.format(at: model)
        if CoreMLWorkload.recognizes(model) || model.pathExtension == "aimodel" || format == .onnx || format == .safetensors {
            return model.deletingLastPathComponent().appending(path: model.lastPathComponent + ".samples.json")
        }
        return model.appending(path: "adaptive-samples.json")
    }

    internal static func bundled(for model: URL, digest: String, embedded: String? = nil) throws -> Self {
        if let embedded {
            // The complete asset fingerprint covers its metadata. An embedded
            // declaration cannot contain the digest of its own enclosing asset.
            try require(
                model.pathExtension == "aimodel" && (1...(8 << 20)).contains(embedded.utf8.count),
                "invalid embedded samples")
            return try decode(Data(embedded.utf8), root: model, model: model, digest: digest, embedded: true)
        }
        let source = sampleURL(for: model)
        let root = source.deletingLastPathComponent()
        let url = try AssetInventory.checkedURL(root, source.lastPathComponent)
        let length = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
        try require((1...(8 << 20)).contains(length), "invalid bundled sample size")
        let bytes = try Data(contentsOf: url)
        try require(bytes.count == length, "changed bundled samples")
        return try decode(bytes, root: root, model: model, digest: digest)
    }

    private static func decode(
        _ data: Data, root: URL, model: URL, digest: String? = nil, embedded: Bool = false
    ) throws -> Self {
        func batches<T: Codable>(_ type: T.Type) throws -> [Batch<T>] {
            let decoder = JSONDecoder()
            guard let digest else { return try decoder.decode([Batch<T>].self, from: data) }
            let package = try decoder.decode(Bundle<T>.self, from: data)
            try require(
                package.version == 1 && (embedded ? package.model == nil : package.model == digest)
                    && (1...4).contains(package.batches.count)
                    && package.batches.allSatisfy {
                        (1...8).contains($0.examples.count) && (1...8).contains($0.qualification.count)
                    }, "incompatible sample bundle")
            return package.batches
        }

        func separate<T: Sendable>(_ examples: [T], _ checks: [T], hashes: [String], sequence: String)
            throws -> CalibrationSet<T>
        {
            try require(
                Set(hashes.prefix(examples.count)).isDisjoint(with: hashes.dropFirst(examples.count)),
                "calibration and qualification inputs overlap")
            return try CalibrationSet(examples: examples, qualification: checks, sequenceDigest: sequence)
        }

        if CoreMLWorkload.recognizes(model) || model.pathExtension == "aimodel" || Artifact.recognizesBundle(model)
            || EncoderDecoder.recognizes(model) || EditableModel.format(at: model) != nil
            || FileManager.default.fileExists(atPath: model.appending(path: GraphFamily.filename).path)
        {
            return try .graph(
                batches(FunctionCall.self).map { batch in
                    let examples = try batch.examples.map { try $0.materialize() }
                    let checks = try batch.qualification.map { try $0.materialize() }
                    // Compare the actual runtime values, including FP16 rounding.
                    let hashes = try (examples + checks).map { try $0.sampleDigest() }
                    return try separate(
                        examples, checks, hashes: hashes, sequence: Evidence.digest(Evidence.data(batch)))
                })
        }
        if FileManager.default.fileExists(atPath: model.appending(path: "echo-model.json").path) {
            var remaining = 16 << 20
            func load(_ file: String) throws -> Waveform {
                if digest != nil {
                    let url = try AssetInventory.checkedURL(root, file)
                    let length = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
                    try require(length > 0 && length <= remaining, "invalid bundled audio size")
                    remaining -= length
                    return try Waveform(url: url)
                }
                return try Waveform(url: URL(fileURLWithPath: file, relativeTo: root))
            }
            return try .speech(
                batches(String.self).map { batch in
                    let examples = try batch.examples.map(load)
                    let checks = try batch.qualification.map(load)
                    let hashes = (examples + checks).map { $0.sampleDigest }
                    return try separate(
                        examples, checks, hashes: hashes, sequence: Evidence.digest(Evidence.data(hashes)))
                })
        }
        return try .text(
            batches(Tokens.self).map { batch in
                func prompt(_ input: Tokens) throws -> Prompt {
                    if digest != nil {
                        try require(
                            (1...8192).contains(input.tokens.count) && (1...256).contains(input.maximum),
                            "invalid bundled prompt size")
                    }
                    return Prompt(input.tokens, maximum: input.maximum)
                }
                let examples = try batch.examples.map(prompt)
                let checks = try batch.qualification.map(prompt)
                return try separate(
                    examples, checks, hashes: (examples + checks).map { $0.sampleDigest },
                    sequence: Evidence.digest(Evidence.data(batch)))
            })
    }
}

extension FunctionInput {
    func sampleDigest() throws -> String {
        let call = try FunctionCall(
            entry: entry, inputs: tensors.mapValues { try TensorValues($0) })
        return try Evidence.digest(Evidence.data(call))
    }
}

extension Prompt {
    var sampleDigest: String { tokens.withUnsafeBytes { Evidence.digest(Data($0)) } }
}

extension Waveform {
    var sampleDigest: String { samples.withUnsafeBytes { Evidence.digest(Data($0)) } }
}
