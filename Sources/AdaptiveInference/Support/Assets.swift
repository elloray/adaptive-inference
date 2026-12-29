import CryptoKit
import Darwin
import Foundation
import Synchronization

/// Metadata-keyed SHA-256 verification cache for read-only model files.
/// Avoids re-hashing multi-GB weight files on repeated loads while immediately
/// invalidating if inode, byte length, or nanosecond mtime changes.
public final class FastDigestCache: Sendable {
    public static let shared = FastDigestCache()

    private struct Stamp: Hashable {
        let path: String
        let dev: dev_t
        let inode: ino_t
        let size: off_t
        let mtimeSec: Int
        let mtimeNsec: Int
    }

    private let entries = Mutex<[Stamp: String]>([:])

    public init() {}

    public func digest(file url: URL) throws -> String {
        let canonical = url.standardizedFileURL.resolvingSymlinksInPath()
        let before = Self.statStamp(canonical)
        if let before, let cached = entries.withLock({ $0[before] }) {
            return cached
        }
        let computed = try Evidence.digest(file: canonical)
        let after = Self.statStamp(canonical)
        // TOCTOU guard: only cache the hash if file metadata was unchanged across hashing.
        if let before, let after, before == after {
            entries.withLock { map in
                if map.count >= 512 { map.removeAll(keepingCapacity: true) }
                map[after] = computed
            }
        }
        return computed
    }

    public func invalidateAll() {
        entries.withLock { $0.removeAll(keepingCapacity: false) }
    }

    private static func statStamp(_ url: URL) -> Stamp? {
        var st = stat()
        guard lstat(url.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { return nil }
        return Stamp(
            path: url.path, dev: st.st_dev, inode: st.st_ino, size: st.st_size,
            mtimeSec: st.st_mtimespec.tv_sec, mtimeNsec: st.st_mtimespec.tv_nsec)
    }
}

public struct AdaptiveError: Error, CustomStringConvertible, LocalizedError, Sendable {
    public let description: String
    public var errorDescription: String? { description }
    public init(_ message: String) { description = message }
}

@inline(__always)
func require(_ condition: @autoclosure () -> Bool, _ message: @autoclosure () -> String) throws {
    if !condition() { throw AdaptiveError(message()) }
}

func product(_ shape: [Int]) throws -> Int {
    try shape.reduce(1) { value, n in
        let result = value.multipliedReportingOverflow(by: n)
        try require(n > 0 && !result.overflow, "invalid dimensions")
        return result.partialValue
    }
}

public enum Evidence {
    public static func data<T: Encodable>(_ value: T, readable: Bool = false) throws -> Data {
        let enc = JSONEncoder()
        enc.outputFormatting =
            readable
            ? [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes] : [.sortedKeys, .withoutEscapingSlashes]
        return try enc.encode(value)
    }

    public static func save<T: Encodable>(_ value: T, at url: URL) throws {
        let bytes = try data(value, readable: true)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try bytes.write(to: url, options: .atomic)
    }

    public static func read<T: Decodable>(_ type: T.Type, at url: URL) throws -> T {
        try JSONDecoder().decode(type, from: Data(contentsOf: url))
    }

    public static func digest(_ data: Data) -> String {
        hex(SHA256.hash(data: data))
    }

    public static func digest(file: URL) throws -> String {
        let stream = try FileHandle(forReadingFrom: file)
        defer { try? stream.close() }
        var state = SHA256()
        // FileHandle may return an autoreleased NSData per chunk. Keep
        // verification bounded even when the caller has no short-lived pool.
        while try autoreleasepool(invoking: {
            guard let chunk = try stream.read(upToCount: 1 << 20), !chunk.isEmpty else { return false }
            state.update(data: chunk)
            return true
        }) {}
        return hex(state.finalize())
    }

    static func hex<S: Sequence>(_ values: S) -> String where S.Element == UInt8 {
        let digits = Array("0123456789abcdef".utf8)
        return String(decoding: values.flatMap { [digits[Int($0 >> 4)], digits[Int($0 & 15)]] }, as: UTF8.self)
    }
}

/// A manifest supplied separately from its trust anchor. No package scripts are evaluated.
public struct AssetInventory: Decodable, Sendable {
    public struct File: Decodable, Sendable {
        public let path: String
        public let bytes: Int
        public let sha256: String
    }
    public let modelID: String
    public let version: Int
    public let files: [File]
    public let sha256: String

    public static func verify(
        at directory: URL, manifest: String, trustedDigest: String? = nil,
        required: Set<String> = [], programs: [String] = []
    ) throws -> Self {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let inventory = try Evidence.read(Self.self, at: checkedURL(root, manifest))
        if let trustedDigest {
            try require(trustedDigest == inventory.sha256, "model digest does not match the trusted inventory")
        }
        let members = Set(inventory.files.map(\.path))
        try require(
            !members.isEmpty && members.count == inventory.files.count && required.isSubset(of: members),
            "missing or duplicated model member")
        let recipe = inventory.files.map { "\($0.path)\t\($0.bytes)\t\($0.sha256)\n" }.joined()
        try require(Evidence.digest(Data(recipe.utf8)) == inventory.sha256, "inventory checksum mismatch")
        for program in programs {
            let url = try checkedURL(root, program, kind: .program)
            if try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
                try require(members.contains(program), "unverified program file")
                continue
            }
            var remaining = Set(members.filter { $0.hasPrefix(program + "/") })
            try require(!remaining.isEmpty, "no verified program files")
            try checkDirectory(url, prefix: program, remaining: &remaining)
            try require(remaining.isEmpty, "incomplete program")
        }
        for f in inventory.files {
            let url = try checkedURL(root, f.path)
            let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize
            try require(size == f.bytes, "incorrect model file length")
            let actual = try Evidence.digest(file: url)
            try require(actual == f.sha256, "model content changed")
        }
        return inventory
    }

    enum MemberKind { case file, directory, program }

    static func checkedURL(_ root: URL, _ path: String, kind: MemberKind = .file) throws -> URL {
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        try require(
            !path.contains("\t") && !path.contains("\n") && !path.contains("\0")
                && !parts.contains { $0.isEmpty || $0 == "." || $0 == ".." }, "unsafe package path")
        var url = root
        for part in parts {
            url.appendPathComponent(String(part))
            let info = try url.resourceValues(forKeys: [.isSymbolicLinkKey])
            try require(info.isSymbolicLink == false, "package contains a symlink")
        }
        let info = try url.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey])
        let valid =
            switch kind {
            case .file: info.isRegularFile == true
            case .directory: info.isDirectory == true
            case .program: info.isDirectory == true || info.isRegularFile == true
            }
        try require(valid, "wrong asset type")
        return url
    }

    private static func checkDirectory(_ url: URL, prefix: String, remaining: inout Set<String>) throws {
        let children = try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)
        for child in children {
            let info = try child.resourceValues(forKeys: [
                .isDirectoryKey, .isSymbolicLinkKey, .isRegularFileKey,
            ])
            let name = prefix + "/" + child.lastPathComponent
            try require(info.isSymbolicLink == false, "symlink in model program")
            if info.isDirectory == true {
                try checkDirectory(child, prefix: name, remaining: &remaining)
            } else {
                try require(
                    info.isRegularFile == true && remaining.remove(name) != nil, "unverified program member")
            }
        }
    }
}

/// Read-only Safetensors view. Slices stay backed by the mapping, not by a second model copy.
struct TensorFile: Sendable {
    struct Field: Decodable, Sendable {
        let dtype: String
        let shape: [Int]
        let data_offsets: [Int]
    }
    let bytes: Data
    let fields: [String: Field]
    let embeddedGraph: String?
    let start: Int

    init(_ url: URL) throws {
        let bytes = try Data(contentsOf: url, options: .alwaysMapped)
        try require(bytes.count >= 8, "truncated tensor file")
        let length = bytes.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        try require(length <= min(bytes.count - 8, 100_000_000), "invalid tensor header")
        let start = 8 + Int(length)
        guard var map = try JSONSerialization.jsonObject(with: bytes[8..<start]) as? [String: Any]
        else { throw AdaptiveError("invalid tensor map") }
        let metadata = map.removeValue(forKey: "__metadata__")
        try require(metadata == nil || metadata is [String: String], "invalid Safetensors metadata")
        embeddedGraph = (metadata as? [String: String])?["adaptive.graph"]
        let fields = try JSONDecoder().decode(
            [String: Field].self, from: JSONSerialization.data(withJSONObject: map))
        var previous = 0
        for f in fields.values.sorted(by: { ($0.data_offsets.first ?? 0) < ($1.data_offsets.first ?? 0) }) {
            guard let size = ["I8": 1, "U8": 1, "F16": 2, "BF16": 2, "F32": 4][f.dtype],
                f.data_offsets.count == 2, f.data_offsets[0] == previous, f.data_offsets[1] >= previous,
                f.data_offsets[1] <= bytes.count - start,
                try product(f.shape + [size]) == f.data_offsets[1] - previous
            else { throw AdaptiveError("bad tensor type, dimensions or offsets") }
            previous = f.data_offsets[1]
        }
        try require(previous == bytes.count - start && !fields.isEmpty, "unaccounted tensor data")
        self.bytes = bytes
        self.fields = fields
        self.start = start
    }

    func offset(_ name: String, _ shape: [Int], types: Set<String>) throws -> Int {
        guard let field = fields[name], field.shape == shape, types.contains(field.dtype) else {
            throw AdaptiveError("missing or incompatible tensor \(name)")
        }
        return start + field.data_offsets[0]
    }
}

extension TensorFile {
    func floats(_ name: String, shape: [Int]) throws -> [Float] {
        guard let field = fields[name] else { throw AdaptiveError("missing tensor parameter") }
        let start = try offset(name, shape, types: ["F32", "F16", "BF16"])
        let count = try product(shape)
        let values = bytes.withUnsafeBytes { bytes in
            (0..<count).map { offset -> Float in
                switch field.dtype {
                case "F32": return bytes.loadUnaligned(fromByteOffset: start + offset * 4, as: Float.self)
                case "F16":
                    return Float(bytes.loadUnaligned(fromByteOffset: start + offset * 2, as: Float16.self))
                default:
                    let bits = bytes.loadUnaligned(fromByteOffset: start + offset * 2, as: UInt16.self)
                    return Float(bitPattern: UInt32(bits) << 16)
                }
            }
        }
        try require(values.allSatisfy(\.isFinite), "non-finite weight")
        return values
    }
}
