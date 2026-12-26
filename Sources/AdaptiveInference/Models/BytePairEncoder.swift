import Foundation

/// Deterministic byte-level BPE. Recognize supported pretokenizers explicitly.
/// Do not execute arbitrary regular expressions supplied by an input package.
struct BytePairEncoder: Sendable {
    private struct Spec: Decodable {
        struct Model: Decodable {
            let dropout: Double?
            let continuing_subword_prefix, end_of_word_suffix: String?
            let byte_fallback, ignore_merges: Bool?
            let merges: [Merge]
        }
        struct Merge: Decodable {
            let left, right: String
            init(from decoder: Decoder) throws {
                let box = try decoder.singleValueContainer()
                let parts: [String]
                if let text = try? box.decode(String.self) {
                    parts = text.components(separatedBy: " ")
                } else {
                    parts = try box.decode([String].self)
                }
                try require(parts.count == 2 && !parts.contains(""), "malformed merge rule")
                left = parts[0]
                right = parts[1]
            }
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
            let add_prefix_space, use_regex: Bool?
        }
        struct Normalizer: Decodable { let type: String }
        struct Added: Decodable {
            let single_word, lstrip, rstrip, normalized: Bool
            let content: String
            let id: Int
        }
        let model: Model
        let added_tokens: [Added]
        let normalizer: Normalizer?
        let pre_tokenizer: Pretokenizer
    }

    private struct Pair: Hashable {
        let a, b: Int
        init(_ left: Int, _ right: Int) { a = left; b = right }
    }
    private struct Rule {
        let rank, id: Int
    }
    private let rules: [Pair: Rule]
    private let alphabet: [Int]
    private let specials: [String: Int]
    private let added: NSRegularExpression?
    private let split: NSRegularExpression
    private let nfc, prefix: Bool

    init(url: URL, tokens: [String: Int], bytes: [Unicode.Scalar: UInt8]) throws {
        let spec = try Evidence.read(Spec.self, at: url)
        let model = spec.model
        try require(
            (model.dropout ?? 0) == 0 && model.byte_fallback != true && model.ignore_merges != true
                && (model.continuing_subword_prefix ?? "").isEmpty && (model.end_of_word_suffix ?? "").isEmpty
                && (spec.normalizer == nil || spec.normalizer?.type == "NFC"), "unsupported BPE configuration")
        nfc = spec.normalizer?.type == "NFC"
        let pre = spec.pre_tokenizer
        let words =
            #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        if pre.type == "Sequence", let parts = pre.pretokenizers, parts.count == 2,
            parts[0].type == "Split", parts[0].behavior == "Isolated", parts[0].invert == false,
            parts[0].pattern?.Regex == words, parts[1].type == "ByteLevel",
            parts[1].use_regex == false, parts[1].add_prefix_space == false
        {
            split = try NSRegularExpression(pattern: words)
            prefix = false
        } else if pre.type == "ByteLevel", pre.use_regex == true {
            split = try NSRegularExpression(
                pattern: #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#)
            prefix = pre.add_prefix_space ?? true
        } else {
            throw AdaptiveError("unsupported BPE pretokenizer, provide token IDs")
        }
        var ids = [Int](repeating: -1, count: 256)
        for (c, i) in bytes {
            guard let id = tokens[String(c)] else { throw AdaptiveError("missing byte token") }
            ids[Int(i)] = id
        }
        alphabet = ids
        var pairs = [Pair: Rule]()
        pairs.reserveCapacity(model.merges.count)
        for (rank, m) in model.merges.enumerated() {
            guard let a = tokens[m.left], let b = tokens[m.right], let joined = tokens[m.left + m.right],
                pairs.updateValue(Rule(rank: rank, id: joined), forKey: Pair(a, b)) == nil
            else { throw AdaptiveError("unknown or repeated BPE merge") }
        }
        rules = pairs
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
                into: &output)
            guard let id = specials[raw.substring(with: match.range)] else {
                throw AdaptiveError("unknown added token")
            }
            output.append(id)
            cursor = NSMaxRange(match.range)
        }
        try encodeOrdinary(raw.substring(from: cursor), into: &output)
        return output
    }

    private func encodeOrdinary(_ text: String, into output: inout [Int]) throws {
        guard !text.isEmpty else { return }
        var normalized = nfc ? text.precomposedStringWithCanonicalMapping : text
        if prefix && !normalized.hasPrefix(" ") { normalized = " " + normalized }
        let value = normalized as NSString
        var offset = 0
        for match in split.matches(in: normalized, range: NSRange(location: 0, length: value.length)) {
            try require(match.range.location == offset, "incomplete tokenizer split")
            offset = NSMaxRange(match.range)
            let piece = value.substring(with: match.range)
            var ids = piece.utf8.map { alphabet[Int($0)] }
            // Merge all non-overlapping occurrences of the best-ranked pair,
            // left to right. Each split is independent of every other split.
            while ids.count > 1 {
                var best: (Pair, Rule)?
                for i in 1..<ids.count {
                    let key = Pair(ids[i - 1], ids[i])
                    if let rule = rules[key], rule.rank < (best?.1.rank ?? Int.max) { best = (key, rule) }
                }
                guard let (pair, rule) = best else { break }
                var read = 0, write = 0
                while read < ids.count {
                    if read + 1 < ids.count && pair.a == ids[read] && pair.b == ids[read + 1] {
                        ids[write] = rule.id
                        read += 2
                    } else {
                        ids[write] = ids[read]
                        read += 1
                    }
                    write += 1
                }
                ids.removeLast(ids.count - write)
            }
            output += ids
        }
        try require(offset == value.length, "tokenizer lost input")
    }
}
