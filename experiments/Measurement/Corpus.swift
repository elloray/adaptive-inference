import AdaptiveInference
import Foundation

struct Clip: Sendable {
    struct Entry: Decodable {
        let sha256: String
        let seconds: Double
        let reference: String?
    }
    let id: Int
    let waveform: Waveform
    let reference: String?

    static func read(_ manifest: URL, root: URL) throws -> [Clip] {
        let files = try Evidence.read([String: Entry].self, at: manifest)
        return try files.keys.sorted().enumerated().map { id, name in
            guard let file = files[name], name.hasSuffix(".wav"), !name.contains("/") else {
                throw AdaptiveError("expected local WAV basenames")
            }
            let url = root.appending(path: name)
            guard try url.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false,
                try Evidence.digest(file: url) == file.sha256
            else { throw AdaptiveError("changed audio") }
            let pcm = try Waveform(url: url)
            guard abs(pcm.seconds - file.seconds) <= 0.001 else { throw AdaptiveError("wrong duration") }
            return Clip(id: id, waveform: pcm, reference: file.reference)
        }
    }

    private static func words(_ text: String) -> [String] {
        text.lowercased().replacingOccurrences(of: "’", with: "'").matches(of: #/[a-z0-9]+(?:'[a-z0-9]+)*/#)
            .map { String($0.output) }
    }
    func errors(_ text: String) -> (Int?, Int?) {
        guard let reference else { return (nil, nil) }
        let truth = Self.words(reference)
        var row = Array(0...truth.count)
        for word in Self.words(text) {
            var next = [row[0] + 1]
            for (j, other) in truth.enumerated() {
                next.append(min(next[j] + 1, row[j + 1] + 1, row[j] + (other == word ? 0 : 1)))
            }
            row = next
        }
        return (row.last, truth.count)
    }
}

func fingerprint(_ tokenIDs: [Int]) -> String {
    tokenIDs.map { Int32($0).littleEndian }.withUnsafeBytes { Evidence.digest(Data($0)) }
}

struct Observation: Codable {
    let clip: Int
    let seconds: Double
    let encoder, decoder: Preference
    let prefill: Prefill
    let ids: String
    let sequenceDigest: String?
    let tokens, audioTokens, calls: Int
    let errors, words: Int?
    let ms, featureMS, encoderMS, prefillMS, decodeMS: Double
    init(
        _ input: Clip, _ transcript: Transcript, encoder: Preference, decoder: Preference,
        policy: Prefill, ms: Double
    ) {
        clip = input.id
        seconds = input.waveform.seconds
        self.encoder = encoder
        self.decoder = decoder
        prefill = policy
        ids = fingerprint(transcript.tokens)
        sequenceDigest = fingerprint(transcript.tokens + [transcript.stopToken])
        tokens = transcript.tokens.count
        audioTokens = transcript.audioTokens
        calls = transcript.prefillCalls
        (errors, words) = input.errors(transcript.text)
        self.ms = ms
        featureMS = transcript.featureMS
        encoderMS = transcript.encoderMS
        prefillMS = transcript.prefillMS
        decodeMS = transcript.decodeMS
    }
}
