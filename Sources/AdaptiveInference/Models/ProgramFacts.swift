import CoreAI
import Foundation

/// A narrow projection of artifact-owned public metadata. Never inspect
/// private IR, scan neighbouring files, or use sample contents as bounds.
struct ProgramFacts: Sendable {
    typealias Value = AIModelAsset.Metadata.CreatorDefinedValue
    typealias Fields = [String: Value]

    enum Axis: Sendable, Equatable {
        case fixed(Int), symbol(String), unknown
    }

    private var sizes = [String: Int]()
    private(set) var shapes = [String: [Axis]]()
    private(set) var invalidShapes = Set<String>()
    private(set) var invalidMetadata = false
    private(set) var embeddingComponent = false
    private(set) var packedLanguageCache = false
    private(set) var hasSlidingWindow = false

    var vocabulary: Int? { size("vocab_size") }
    var embeddingWidth: Int? { size("token_embedding_width") }
    var vocabularyConflict: Bool {
        sizes["vocab_size"] == 0 || sizes["token_embedding_width"] == 0
            || (invalidMetadata && sizes["vocab_size"] != nil)
    }

    func size(_ key: String) -> Int? {
        guard !invalidMetadata, let n = sizes[key], n > 0 else { return nil }
        return n
    }

    func conflicts(_ key: String) -> Bool { invalidMetadata || sizes[key] == 0 }

    init(
        _ fields: Fields = [:], language: Fields = [:], component: CoreAIComponent? = nil,
        packedLanguageCache: Bool = false
    ) {
        embeddingComponent = component == .embedding
        self.packedLanguageCache = packedLanguageCache && component == .main
        collect(fields, depth: 0)
        collect(language, depth: 0)
        if let hidden = size("hidden_size"), let heads = size("num_attention_heads"),
            hidden.isMultiple(of: heads), sizes["head_dim"] == nil {
            record("head_dim", hidden / heads)
        }
    }

    static func read(_ url: URL, package: ProgramBundle.Selection? = nil) -> Self {
        guard let fields = try? AIModelAsset(contentsOf: url).metadata.creatorDefinedMetadata else {
            var empty = Self()
            empty.invalidMetadata = true
            return empty
        }
        return Self(
            fields, language: package?.language ?? [:], component: package?.source.component,
            packedLanguageCache: package?.source.packedLanguageCache ?? false)
    }

    static func key(_ name: String) -> String {
        ProgramSymbols.tokens(name).joined(separator: "_")
    }

    private static let dimensions: Set<String> = [
        "vocab_size", "hidden_size", "head_dim", "num_attention_heads", "num_key_value_heads",
        "num_hidden_layers", "max_context_length", "cache_capacity", "batch_size",
    ]

    // Zero is a conflict sentinel. Prefer no deduction to the smallest,
    // the most recent, or the largest of several contradictory declarations.
    private mutating func record(_ key: String, _ number: Int?) {
        guard let n = number, n > 0, n <= Int(Int32.max), sizes[key] == nil || sizes[key] == n else {
            sizes[key] = 0
            return
        }
        sizes[key] = n
    }

    private mutating func collect(_ fields: Fields, depth: Int) {
        guard depth <= 4, fields.count <= 1024 else { invalidMetadata = true; return }
        for (raw, value) in fields where raw.utf8.count <= 128 {
            let key = Self.key(raw)
            switch key {
            case "config", "model_config", "text_config", "language":
                guard let object = Self.object(value) else { invalidMetadata = true; continue }
                collect(object, depth: depth + 1)
            case "state_shapes", "mutable_buffers":
                guard let object = Self.object(value), object.count <= 512 else {
                    invalidMetadata = true
                    continue
                }
                for (port, description) in object {
                    let shape = Self.object(description)?["shape"] ?? description
                    guard !port.isEmpty, port.utf8.count <= 512, let axes = Self.axes(shape),
                        shapes[port] == nil || shapes[port] == axes else {
                        invalidShapes.insert(port)
                        continue
                    }
                    shapes[port] = axes
                }
            case "token_embedding_shape", "word_embedding_shape":
                guard case .array(let shape) = value, shape.count == 2,
                    let width = Self.number(shape[1]), width > 0 else {
                    record("vocab_size", nil)
                    continue
                }
                record("vocab_size", Self.number(shape[0]))
                record("token_embedding_width", width)
            case "sliding_window", "sliding_window_size":
                if Self.number(value) != 0 { hasSlidingWindow = true }
            case "num_kv_heads": record("num_key_value_heads", Self.number(value))
            case "num_layers": record("num_hidden_layers", Self.number(value))
            case "vocabulary_size": record("vocab_size", Self.number(value))
            default:
                if Self.dimensions.contains(key) { record(key, Self.number(value)) }
            }
        }
    }

    private static func axes(_ value: Value) -> [Axis]? {
        guard case .array(let entries) = value, entries.count <= 64 else { return nil }
        var result = [Axis]()
        for entry in entries {
            if let n = number(entry) {
                guard n == -1 || n > 0 && n <= Int(Int32.max) else { return nil }
                result.append(n == -1 ? .unknown : .fixed(n))
            } else if case .string(let label) = entry, label.utf8.count <= 128, !key(label).isEmpty {
                result.append(.symbol(label))
            } else { return nil }
        }
        return result
    }

    private static func number(_ value: Value) -> Int? {
        switch value {
        case .integer(let n): return n
        case .number(let n): return Int(exactly: n)
        case .string(let s): return s.utf8.count <= 16 ? Int(s) : nil
        default: return nil
        }
    }

    private static func object(_ value: Value) -> Fields? {
        switch value {
        case .dictionary(let fields): return fields
        case .string(let json):
            guard json.utf8.count <= 262_144 else { return nil }
            return try? decode(Data(json.utf8))
        default: return nil
        }
    }

    static func decode(_ data: Data) throws -> Fields {
        guard data.count <= 262_144 else { throw AdaptiveError("oversized program metadata") }
        return try JSONDecoder().decode([String: Field].self, from: data).mapValues(\.value)
    }

    /// Keep booleans distinct from JSON numbers. Null and unsupported
    /// numeric fields cannot silently become an extent of one.
    private struct Field: Decodable {
        let value: Value

        init(from decoder: Decoder) throws {
            guard decoder.codingPath.count <= 12 else { throw AdaptiveError("program metadata depth") }
            let c = try decoder.singleValueContainer()
            if let n = try? c.decode(Int.self) { value = .integer(n) }
            else if let s = try? c.decode(String.self) { value = .string(s) }
            else if let flag = try? c.decode(Bool.self) { value = .bool(flag) }
            else if c.decodeNil() || (try? c.decode(Double.self)) != nil { value = .string("") }
            else if let list = try? c.decode([Field].self) { value = .array(list.map(\.value)) }
            else { value = .dictionary(try c.decode([String: Field].self).mapValues(\.value)) }
        }
    }
}
