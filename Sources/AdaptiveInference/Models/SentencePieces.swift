import Foundation

/// Data-only support for the HF SentencePiece BPE conversion. This does
/// not interpret a SentencePiece binary, a Unigram model, or a custom regex.
struct SentencePieces: Sendable {
    struct Transform: Decodable {
        let type: String
        let prepend, content: String?
        let pattern: [String: String]?
        let start, stop: Int?

        func replaces(_ from: String, with to: String) -> Bool {
            type == "Replace" && pattern == ["String": from] && content == to
        }
    }

    struct Decoder: Decodable {
        let type: String
        let decoders: [Transform]?
    }

    enum Prefix: String {
        case first, always, never, legacy
    }

    private let strip: Bool

    init(_ decoder: Decoder) throws {
        guard decoder.type == "Sequence", let stages = decoder.decoders,
            (3...4).contains(stages.count), stages[0].replaces("▁", with: " "),
            stages[1].type == "ByteFallback", stages[2].type == "Fuse"
        else { throw AdaptiveError("unsupported BPE decoder") }
        if stages.count == 4 {
            let item = stages[3]
            try require(
                item.type == "Strip" && item.content == " " && item.start == 1 && item.stop == 0,
                "unsupported BPE whitespace decoder")
        }
        strip = stages.count == 4
    }

    func decode(_ pieces: [String]) -> String {
        var bytes = [UInt8](), output = ""
        func flush() {
            if bytes.isEmpty { return }
            if let text = String(bytes: bytes, encoding: .utf8) { output += text }
            else { output += String(repeating: "\u{fffd}", count: bytes.count) }
            bytes.removeAll(keepingCapacity: true)
        }
        for word in pieces {
            let s = word.replacingOccurrences(of: "▁", with: " ")
            if s.utf8.count == 6, s.hasPrefix("<0x"), s.hasSuffix(">"),
                let b = UInt8(s.dropFirst(3).dropLast(), radix: 16)
            {
                bytes.append(b)
            } else {
                flush()
                output += s
            }
        }
        flush()
        if strip, output.unicodeScalars.first == " " { output.unicodeScalars.removeFirst() }
        return output
    }
}
