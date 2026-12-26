import Foundation
import Testing
@testable import AdaptiveInference

/// Optional independent replay after the calibration and held-out comparisons
/// have finished. The results contain neither embeddings nor source paths.
func checkEmbeddings(_ runner: SpeechRunner, file: URL) async throws {
    struct Source: Decodable {
        let collection, path, sha256: String
        let clip: Int
    }
    struct Row: Encodable {
        let collection: String
        let clip, windows: Int
        let errors: [String: Double]
    }
    let output = URL(fileURLWithPath: try #require(configuration["ADAPTIVE_SPEECH_ERRORS"]))
    let observations = try Evidence.read([Source].self, at: file)
    var results = [Row]()
    for row in observations {
        let url = URL(fileURLWithPath: row.path)
        let actual = try Evidence.digest(file: url)
        try require(actual == row.sha256, "changed waveform")
        let waveform = try Waveform(url: url)
        let blocks = try MelBank.shared.blocks(waveform.samples)
        let reference = try await runner.encode(blocks, on: .system)
        var errors = [String: Double]()
        for preference in Preference.allCases {
            let comparison = try await runner.encode(blocks, on: preference)
            let relative = try SpeechWorkload.relativeError(comparison, reference)
            errors[preference.rawValue] = relative
            if preference == .system { #expect(relative < 0.005) }
        }
        results.append(Row(collection: row.collection, clip: row.clip, windows: blocks.count, errors: errors))
    }
    try Evidence.save(results, at: output)
    print("Independently checked \(results.count) speech encodings on \(Preference.allCases.count) preferences")
}
