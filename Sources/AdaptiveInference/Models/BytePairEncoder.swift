import Foundation

/// Deterministic byte-level BPE. Recognize supported pretokenizers explicitly.
/// Do not execute arbitrary regular expressions supplied by an input package.
struct BytePairEncoder: Sendable {
    private struct Spec: Decodable {
        struct Model: Decodable {
            let dropout: Double?
            let continuing_subword_prefix, end_of_word_suffix: String?
            let byte_fallback, ignore_merges: Bool?
            let merges: [BPEMerges.Merge]
        }
        struct Split: Decodable {
            struct Pattern: Decodable { let Regex: String? }
            let type: String
            let behavior: String?
            let pattern: Pattern?
            let invert, add_prefix_space, use_regex: Bool?
        }
        struct Pretokenizer: Decodable {
            let type: String
            let pretokenizers: [Split]?
            let add_prefix_space, use_regex, split: Bool?
            let replacement, prepend_scheme: String?
        }
        struct Normalizer: Decodable {
            let type: String
            let normalizers: [SentencePieces.Transform]?
        }
        struct Added: Decodable {
            let single_word, lstrip, rstrip, normalized: Bool
            let content: String
            let id: Int
        }
        let model: Model
        let added_tokens: [Added]
        let normalizer: Normalizer?
        let pre_tokenizer: Pretokenizer?
    }

    private let merges: BPEMerges
    private let alphabet: [Int]
    private let byteSpelling: [Unicode.Scalar]
    private let vocabulary: [String: Int]
    private let wholePiece: Bool
    private let metaspace: SentencePieces.Prefix?
    private let specials: [String: Int]
    private let added: NSRegularExpression?
    private let split: NSRegularExpression?
    private let nfc, prefix: Bool

    init(url: URL, tokens: [String: Int], bytes: [Unicode.Scalar: UInt8]) throws {
        let spec = try Evidence.read(Spec.self, at: url)
        let model = spec.model
        try require(
            (model.dropout ?? 0) == 0 && (model.continuing_subword_prefix ?? "").isEmpty
                && (model.end_of_word_suffix ?? "").isEmpty, "unsupported BPE configuration")
        nfc = spec.normalizer?.type == "NFC"
        vocabulary = tokens
        wholePiece = model.ignore_merges == true
        var ids = [Int](repeating: -1, count: 256)
        var spelling = [Unicode.Scalar](repeating: " ", count: 256)
        if model.byte_fallback == true {
            split = nil
            prefix = false
            if let normalizer = spec.normalizer {
                guard spec.pre_tokenizer == nil, normalizer.type == "Sequence",
                    let stages = normalizer.normalizers, (1...2).contains(stages.count),
                    stages.last?.replaces(" ", with: "▁") == true,
                    stages.count == 1 || (stages[0].type == "Prepend" && stages[0].prepend == "▁")
                else { throw AdaptiveError("unsupported SentencePiece normalization") }
                metaspace = stages.count == 2 ? .legacy : .never
            } else {
                guard let pre = spec.pre_tokenizer, pre.type == "Metaspace", pre.replacement == "▁",
                    pre.split == false, let mode = SentencePieces.Prefix(rawValue: pre.prepend_scheme ?? "always"),
                    mode != .legacy && (pre.add_prefix_space == nil || pre.add_prefix_space == (mode != .never))
                else { throw AdaptiveError("unsupported SentencePiece pretokenizer") }
                metaspace = mode
            }
            for i in ids.indices {
                guard let id = tokens[String(format: "<0x%02X>", i)] else {
                    throw AdaptiveError("missing byte fallback token")
                }
                ids[i] = id
            }
        } else {
            metaspace = nil
            guard spec.normalizer == nil || spec.normalizer?.type == "NFC", let pre = spec.pre_tokenizer else {
                throw AdaptiveError("unsupported byte tokenizer")
            }
            let words =
                #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
            let triples = words.replacingOccurrences(of: #"|\p{N}|"#, with: #"|\p{N}{1,3}|"#)
            if pre.type == "Sequence", let parts = pre.pretokenizers, parts.count == 2,
                parts[0].type == "Split", parts[0].behavior == "Isolated", parts[0].invert == false,
                let pattern = parts[0].pattern?.Regex, pattern == words || pattern == triples,
                parts[1].type == "ByteLevel", parts[1].use_regex == false, parts[1].add_prefix_space == false
            {
                split = try NSRegularExpression(pattern: pattern == words ? words : triples)
                prefix = false
            } else if pre.type == "ByteLevel", pre.use_regex == true {
                split = try NSRegularExpression(
                    pattern: #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#)
                prefix = pre.add_prefix_space ?? true
            } else { throw AdaptiveError("unsupported BPE pretokenizer, provide token IDs") }
            for (c, i) in bytes {
                guard let id = tokens[String(c)] else { throw AdaptiveError("missing byte token") }
                ids[Int(i)] = id
                spelling[Int(i)] = c
            }
        }
        byteSpelling = spelling
        alphabet = ids
        merges = try BPEMerges(model.merges, tokens: tokens)
        var labels = [String: Int]()
        for token in spec.added_tokens {
            try require(
                !token.single_word && !token.lstrip && !token.rstrip && !token.normalized
                    && !token.content.isEmpty && labels[token.content] == nil,
                "unsupported added token behavior")
            labels[token.content] = token.id
        }
        specials = labels
        let literals = labels.keys.sorted { $0.utf16.count > $1.utf16.count }.map {
            NSRegularExpression.escapedPattern(for: $0)
        }
        added = literals.isEmpty ? nil : try NSRegularExpression(pattern: literals.joined(separator: "|"))
    }

    func encode(_ text: String) throws -> [Int] {
        let raw = text as NSString
        let matches = added?.matches(in: text, range: NSRange(location: 0, length: raw.length)) ?? []
        var cursor = 0, output = [Int]()
        for match in matches {
            try encodeOrdinary(
                raw.substring(with: NSRange(location: cursor, length: match.range.location - cursor)),
                first: cursor == 0, into: &output)
            guard let id = specials[raw.substring(with: match.range)] else {
                throw AdaptiveError("unknown added token")
            }
            output.append(id)
            cursor = NSMaxRange(match.range)
        }
        try encodeOrdinary(raw.substring(from: cursor), first: cursor == 0, into: &output)
        return output
    }

    private func encodeOrdinary(_ text: String, first: Bool, into output: inout [Int]) throws {
        guard !text.isEmpty else { return }
        if let metaspace {
            var word = text.replacingOccurrences(of: " ", with: "▁")
            if metaspace == .legacy || ((metaspace == .always || (metaspace == .first && first))
                && !word.hasPrefix("▁"))
            {
                word = "▁" + word
            }
            if wholePiece, let id = vocabulary[word] { output.append(id); return }
            var tokens = [Int]()
            for scalar in word.unicodeScalars {
                if let id = vocabulary[String(scalar)] { tokens.append(id) }
                else { tokens.append(contentsOf: String(scalar).utf8.map { alphabet[Int($0)] }) }
            }
            output += merges.apply(tokens)
            return
        }
        guard let split else { throw AdaptiveError("missing byte-level tokenizer") }
        var normalized = nfc ? text.precomposedStringWithCanonicalMapping : text
        if prefix && !normalized.hasPrefix(" ") { normalized = " " + normalized }
        let value = normalized as NSString
        var offset = 0
        for match in split.matches(in: normalized, range: NSRange(location: 0, length: value.length)) {
            try require(match.range.location == offset, "incomplete tokenizer split")
            offset = NSMaxRange(match.range)
            let piece = value.substring(with: match.range)
            if wholePiece {
                let scalars = piece.utf8.map { byteSpelling[Int($0)] }
                if let id = vocabulary[String(String.UnicodeScalarView(scalars))] {
                    output.append(id)
                    continue
                }
            }
            output += merges.apply(piece.utf8.map { alphabet[Int($0)] })
        }
        try require(offset == value.length, "tokenizer lost input")
    }
}
