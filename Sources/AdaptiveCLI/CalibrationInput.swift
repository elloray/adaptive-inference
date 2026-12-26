import AdaptiveInference
import Foundation

/// A trusted, local input list. The runtime persists order digests, not contents.
struct CalibrationInput {
    private struct Batch<T: Codable>: Codable {
        let examples: [T]
        let qualification: [T]
    }
    private struct Tokens: Codable {
        let tokens: [Int]
        let maximum: Int
    }

    private static func check<T: Encodable>(_ train: [T], _ test: [T]) throws {
        let seen = try Set(train.map { try Evidence.digest(Evidence.data($0)) })
        let holdout = try Set(test.map { try Evidence.digest(Evidence.data($0)) })
        guard seen.isDisjoint(with: holdout) else {
            throw AdaptiveError("calibration and qualification inputs overlap")
        }
    }

    static func samples(at source: URL, for model: URL) throws -> TuningInputs {
        if model.pathExtension == "aimodel"
            || FileManager.default.fileExists(atPath: model.appending(path: GraphFamily.filename).path)
        {
            return try .graph(
                Evidence.read([Batch<FunctionCall>].self, at: source).map { batch in
                    try check(batch.examples, batch.qualification)
                    let digest = try Evidence.digest(Evidence.data(batch))
                    return try CalibrationSet(
                        examples: batch.examples.map { try $0.materialize() },
                        qualification: batch.qualification.map { try $0.materialize() }, sequenceDigest: digest)
                })
        }
        if FileManager.default.fileExists(atPath: model.appending(path: "echo-model.json").path) {
            func load(_ file: String) throws -> Waveform {
                let url = URL(fileURLWithPath: file, relativeTo: source.deletingLastPathComponent())
                return try Waveform(url: url)
            }
            return try .speech(
                Evidence.read([Batch<String>].self, at: source).map { batch in
                    let examples = try batch.examples.map(load)
                    let checks = try batch.qualification.map(load)
                    let hashes = (examples + checks).map { waveform in
                        waveform.samples.withUnsafeBytes { Evidence.digest(Data($0)) }
                    }
                    try check(Array(hashes.prefix(examples.count)), Array(hashes.suffix(checks.count)))
                    return try CalibrationSet(
                        examples: examples, qualification: checks,
                        sequenceDigest: Evidence.digest(Evidence.data(hashes)))
                })
        }
        return try .text(
            Evidence.read([Batch<Tokens>].self, at: source).map { batch in
                try check(batch.examples, batch.qualification)
                let digest = try Evidence.digest(Evidence.data(batch))
                return try CalibrationSet(
                    examples: batch.examples.map { Prompt($0.tokens, maximum: $0.maximum) },
                    qualification: batch.qualification.map { Prompt($0.tokens, maximum: $0.maximum) },
                    sequenceDigest: digest)
            })
    }
}
