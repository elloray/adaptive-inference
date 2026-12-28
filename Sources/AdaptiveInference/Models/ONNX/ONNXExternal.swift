import CryptoKit
import Darwin
import Foundation

extension ONNX {
    /// A synchronous, single-import snapshot. Nothing from this table
    /// survives lowering except ordinary validated tensor values and a digest.
    /// https://onnx.ai/onnx/repo-docs/ExternalData.html
    final class ExternalData {
        private struct Member {
            let bytes: Data
            let digest: String
            var checksum: String?
        }
        private let directory: URL
        private var files = [String: Member]()
        private var remaining = 128 << 20

        init(beside model: URL) {
            directory = model.deletingLastPathComponent()
        }

        func identity(graph: String) throws -> String {
            guard !files.isEmpty else { return graph }
            var parts = ["onnx-external-1", graph]
            for name in files.keys.sorted() {
                guard let member = files[name] else { throw AdaptiveError("missing ONNX member") }
                parts.append(name)
                parts.append(member.digest)
            }
            return try Evidence.digest(Evidence.data(parts))
        }

        private func read(_ path: String) throws -> Member {
            try Task.checkCancellation()
            try require(
                directory.isFileURL && !path.isEmpty && !path.contains("\\") && !path.contains(":")
                    && !path.split(separator: "/").contains(where: { $0.hasPrefix(".") }),
                "invalid ONNX external path")
            _ = try AssetInventory.checkedURL(directory, path)
            // Resolve the relative path under a held directory descriptor.
            // Recheck the opened file instead of trusting the earlier URL.
            let root = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
            guard root >= 0 else { throw AdaptiveError("cannot open ONNX model directory") }
            defer { Darwin.close(root) }
            let fd = Darwin.openat(root, path, O_RDONLY | O_NOFOLLOW_ANY | O_NONBLOCK | O_CLOEXEC)
            guard fd >= 0 else { throw AdaptiveError("cannot open ONNX external member") }
            let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
            defer { try? handle.close() }
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_nlink == 1,
                let size = Int(exactly: info.st_size), size > 0, size <= remaining
            else { throw AdaptiveError("invalid or excessive ONNX external member") }
            guard let bytes = try handle.read(upToCount: size + 1), bytes.count == size else {
                throw AdaptiveError("truncated or changed ONNX external member")
            }
            try Task.checkCancellation()
            remaining -= size
            return Member(bytes: bytes, digest: Evidence.digest(bytes), checksum: nil)
        }

        func payload(_ fields: [String: String], count: Int) throws -> Data {
            guard let name = fields["location"], count > 0, count <= remaining || files[name] != nil else {
                throw AdaptiveError("missing or excessive ONNX external tensor")
            }
            func number(_ key: String) throws -> Int? {
                guard let raw = fields[key] else { return nil }
                guard raw.utf8.allSatisfy({ (48...57).contains($0) }), let n = Int(raw) else {
                    throw AdaptiveError("invalid ONNX external byte range")
                }
                return n
            }
            let offset = try number("offset") ?? 0
            let length = try number("length")
            try require(length == nil || length == count, "incorrect ONNX external tensor length")
            var file = try files[name] ?? read(name)
            let size = file.bytes.count
            try require(
                offset <= size && count <= size - offset && (length != nil || count == size - offset),
                "ONNX external tensor outside its member")
            if let expected = fields["checksum"] {
                // Optional ONNX wire checksum for compatibility only. The plan
                // identity and trusted digest always use SHA-256 over all files.
                if file.checksum == nil {
                    file.checksum = Evidence.hex(Insecure.SHA1.hash(data: file.bytes))
                }
                try require(file.checksum == expected.lowercased(), "incorrect ONNX member checksum")
            }
            files[name] = file
            return file.bytes[offset..<(offset + count)]
        }
    }

    struct ExternalReference {
        private var fields = [String: String]()
        private var location = 0

        mutating func setLocation(_ n: Int) throws {
            try require(n == 0 || n == 1, "invalid ONNX tensor location")
            location = n
        }

        mutating func add(_ data: Data) throws {
            var pair = ONNXProto(data), name: String?, value: String?
            while let tag = try pair.next() {
                switch tag {
                case 1: name = try pair.string()
                case 2: value = try pair.string(maxBytes: 1024)
                default: throw AdaptiveError("malformed ONNX external entry")
                }
            }
            guard let name, let value, !value.isEmpty,
                ["location", "offset", "length", "checksum"].contains(name), fields[name] == nil
            else { throw AdaptiveError("unknown or duplicate ONNX external field") }
            fields[name] = value
        }

        func resolve(
            _ files: ExternalData?, inline: Bool, type: Int, count: Int, limit: Int
        ) throws -> Data? {
            guard location == 1 else {
                try require(fields.isEmpty, "unexpected external fields on inline ONNX tensor")
                return nil
            }
            guard !inline, let files else { throw AdaptiveError("missing or mixed ONNX tensor storage") }
            let stride: Int
            switch type {
            case 1: stride = 4
            case 2, 3: stride = 1
            case 10, 16: stride = 2
            case 6, 7: stride = type == 6 ? 4 : 8
            default: throw AdaptiveError("unsupported ONNX external precision")
            }
            try require(count <= (type == 6 || type == 7 ? 64 : limit), "excessive external ONNX tensor")
            return try files.payload(fields, count: product([count, stride]))
        }
    }
}
