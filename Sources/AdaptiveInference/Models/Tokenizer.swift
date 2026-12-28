import Foundation

/// Only explicitly supported, data-only tokenizer configurations are decoded.
struct Vocabulary: Sendable {
    private struct Raw: Decodable {
        struct Model: Decodable {
            let type: String
            let vocab: [String: Int]
            let unk_token: String?
            let byte_fallback: Bool?
        }
        struct Added: Decodable {
            let id: Int
            let content: String
            let special: Bool
        }
        struct Kind: Decodable { let type: String }
        let model: Model
        let added_tokens: [Added]
        let decoder: SentencePieces.Decoder?
        let pre_tokenizer: Kind?
    }

    let tokens: [String: Int]
    let special: Set<Int>
    let unknown: Int?
    let isByteLevel: Bool
    private let words: [Int: String]
    private let pieces: SentencePieces?
    private let added: Set<Int>
    private let encoder: Result<BytePairEncoder, Error>?

    private static let byteForScalar: [Unicode.Scalar: UInt8] = {
        var dict: [Unicode.Scalar: UInt8] = [:]
        var continuation = 256
        for byte in 0...255 {
            let printable =
                (33...126).contains(byte) || (161...172).contains(byte) || (174...255).contains(byte)
            dict[Unicode.Scalar(printable ? byte : continuation)!] = UInt8(byte)
            if !printable { continuation += 1 }
        }
        return dict
    }()

    init(_ url: URL, prepareEncoding: Bool = false) throws {
        let raw = try Evidence.read(Raw.self, at: url)
        isByteLevel = raw.decoder?.type == "ByteLevel" && raw.model.type == "BPE"
        let fallback = raw.model.type == "BPE" && raw.model.byte_fallback == true
        if fallback, let decoder = raw.decoder { pieces = try SentencePieces(decoder) }
        else { pieces = nil }
        let supported = isByteLevel || pieces != nil
        try require(
            supported || (raw.model.type == "WordLevel" && raw.pre_tokenizer?.type == "Whitespace"),
            "unsupported tokenizer")
        var words = [Int: String]()
        var tokens = raw.model.vocab
        for (text, id) in raw.model.vocab {
            try require(id >= 0 && words.updateValue(text, forKey: id) == nil, "invalid vocabulary index")
        }
        var special = Set<Int>()
        var added = Set<Int>()
        for item in raw.added_tokens {
            try require(
                item.id >= 0 && (words[item.id] == nil || words[item.id] == item.content),
                "conflicting added token")
            words[item.id] = item.content
            tokens[item.content] = item.id
            if item.special { special.insert(item.id) }
            added.insert(item.id)
        }
        encoder =
            prepareEncoding && supported
            ? Result {
                try BytePairEncoder(url: url, tokens: tokens, bytes: Self.byteForScalar)
            } : nil
        self.words = words
        self.tokens = tokens
        self.added = added
        self.special = special
        unknown = raw.model.unk_token.flatMap { tokens[$0] }
    }

    func token(_ text: String) throws -> Int {
        guard let id = tokens[text] else { throw AdaptiveError("missing tokenizer entry") }
        return id
    }

    func decode(_ ids: [Int], skipSpecial: Bool = false) throws -> String {
        if let pieces {
            let selected = try ids.compactMap { id -> String? in
                if skipSpecial && special.contains(id) { return nil }
                guard let text = words[id] else { throw AdaptiveError("unknown generated token") }
                return text
            }
            return pieces.decode(selected)
        }
        var bytes = [UInt8]()
        for id in ids {
            if skipSpecial && special.contains(id) { continue }
            guard let text = words[id] else { throw AdaptiveError("unknown generated token") }
            if isByteLevel && !added.contains(id) {
                for scalar in text.unicodeScalars {
                    guard let byte = Self.byteForScalar[scalar] else {
                        throw AdaptiveError("not a byte-level token")
                    }
                    bytes.append(byte)
                }
            } else {
                if !bytes.isEmpty && !isByteLevel { bytes.append(32) }
                bytes.append(contentsOf: text.utf8)
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func encodeWords(_ text: String) throws -> [Int] {
        if let encoder { return try encoder.get().encode(text) }
        try require(!isByteLevel && pieces == nil, "use token IDs for this tokenizer")
        let pattern = try NSRegularExpression(pattern: #"\w+|[^\w\s]+"#)
        return try pattern.matches(in: text, range: NSRange(text.startIndex..., in: text)).map { match in
            guard let range = Range(match.range, in: text), let id = tokens[String(text[range])] ?? unknown
            else {
                throw AdaptiveError("unknown input token")
            }
            return id
        }
    }
}
