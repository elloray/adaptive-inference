import CoreAI
import CryptoKit
import Foundation

struct Spec: Codable {
    let dtype: String?
    var shape: [Int?]?

    func matches(_ other: Spec?) -> Bool {
        guard let other, dtype == nil || dtype == other.dtype else {
            return false
        }
        guard let shape else { return true }
        guard let actual = other.shape, shape.count == actual.count else { return false }
        return zip(shape, actual).allSatisfy { $0 == nil || $0 == -1 || $0 == $1 }
    }

    static func tensors(_ names: [String], _ descriptor: (String) -> InferenceValue.Descriptor?) throws -> [String: Spec] {
        var specs = [String: Spec]()
        for key in names {
            guard case .ndArray(let d) = descriptor(key) else {
                throw Failure.invalid("unsupported non-tensor value \(key)")
            }
            specs[key] = Spec(dtype: String(describing: d.scalarType), shape: d.shape)
        }
        return specs
    }
}

struct Graph: Decodable {
    struct State: Decodable {
        let dtype: String
        let shape: [Int]

        init(from decoder: Decoder) throws {
            var fields = try decoder.unkeyedContainer()
            dtype = try fields.decode(String.self)
            var dims = [Int]()
            while !fields.isAtEnd { dims.append(try fields.decode(Int.self)) }
            shape = dims
        }
    }

    let inputs: [String: Spec]
    let entries: [String: [String: State]]
    let staticShapes: [String: [String: [String: [Int]]]]?

    enum CodingKeys: String, CodingKey {
        case inputs, entries, staticShapes = "static_shapes"
    }

    func check(_ name: String, _ fn: InferenceFunctionDescriptor, _ actual: [String: Spec]) throws {
        for (entry, configs) in staticShapes ?? [:] {
            for (tag, args) in configs where name == "\(entry)_\(tag)" {
                for (key, shape) in args {
                    guard var spec = inputs[key] else { throw Failure.invalid("unknown input \(key)") }
                    spec.shape = shape
                    guard spec.matches(actual[key]) else { throw Failure.invalid("\(name) input \(key) mismatch") }
                }
            }
        }
        guard let states = entries[name], Set(states.keys) == Set(fn.stateNames) else {
            throw Failure.invalid("\(name) state descriptor mismatch")
        }
        for (key, spec) in states {
            guard case .ndArray(let d) = fn.stateDescriptor(of: key),
                  String(describing: d.scalarType) == spec.dtype, d.shape == spec.shape else {
                throw Failure.invalid("\(name)/\(key) state type mismatch")
            }
        }
    }
}

private func digest(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private func files(_ url: URL, _ prefix: String, _ hashes: inout [String: String]) throws {
    let kind = try url.resourceValues(forKeys: [.isSymbolicLinkKey, .isDirectoryKey, .isRegularFileKey])
    if kind.isSymbolicLink == true { throw Failure.invalid("unexpected symlink \(prefix)") }
    if kind.isDirectory == true {
        for child in try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil) {
            try files(child, prefix + "/" + child.lastPathComponent, &hashes)
        }
    } else if kind.isRegularFile == true {
        hashes[prefix] = try digest(Data(contentsOf: url, options: .mappedIfSafe))
    } else {
        throw Failure.invalid("invalid Core AI asset \(prefix)")
    }
}

// v5 toolchain fields are strings or integers. Decode only the fields needed
// by the runtime. In particular, user JSON is never converted to NSNumber.
private enum Version: Equatable, Decodable {
    case text(String)
    case integer(Int)
    init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if let n = try? value.decode(Int.self) { self = .integer(n) }
        else { self = .text(try value.decode(String.self)) }
    }
}

private struct Manifest: Decodable {
    let compiler_info: [String: Version]
    let key: String
    let files: [String: String]
    let graph: Graph
}

func verify(_ root: URL, _ toolchain: CString?) throws -> (graph: Graph, payload: Data) {
    for name in [".committed", "meta.json", "meta.sha256"] {
        let url = root.appendingPathComponent(name)
        let kind = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        guard kind?.isRegularFile == true, kind?.isSymbolicLink != true else {
            throw Failure.invalid("uncommitted or invalid Core AI cache entry: \(name)")
        }
    }
    let payload = try Data(contentsOf: root.appendingPathComponent("meta.json"))
    let decoder = JSONDecoder()
    guard try String(contentsOf: root.appendingPathComponent("meta.sha256"), encoding: .utf8) == digest(payload),
          let meta = try? decoder.decode(Manifest.self, from: payload),
          meta.compiler_info["bridge"] == .integer(5) else {
        throw Failure.invalid("corrupt Core AI manifest or incompatible bridge")
    }
    if let toolchain {
        let expected = try decoder.decode([String: Version].self, from: Data(String(cString: toolchain).utf8))
        guard meta.compiler_info == expected else { throw Failure.invalid("incompatible Core AI toolchain") }
    }
    let parent = root.deletingLastPathComponent()
    let slot = root.lastPathComponent
    let key = meta.key
    if parent.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent == "cache_v2" {
        guard key == slot, parent.lastPathComponent == slot.prefix(2) else {
            throw Failure.invalid("Core AI cache key mismatch")
        }
    } else if parent.lastPathComponent == "cache", slot.contains("."), key != root.pathExtension {
        throw Failure.invalid("Core AI cache key mismatch")
    }
    var hashes = [String: String]()
    try files(root.appendingPathComponent("model.aimodel"), "model.aimodel", &hashes)
    guard !hashes.isEmpty, hashes == meta.files else {
        throw Failure.invalid("corrupt Core AI asset")
    }
    return (meta.graph, payload)
}

@c(adaptive_coreai_verify)
public func verifyModel(_ directory: UnsafePointer<CChar>, _ toolchain: UnsafePointer<CChar>?,
                        _ manifest: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?,
                        _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32 {
    checked(error) {
        let verified = try verify(URL(fileURLWithPath: String(cString: directory)), toolchain)
        manifest?.pointee = strdup(String(decoding: verified.payload, as: UTF8.self))
    }
}

func lock(_ url: URL, _ timeout: Int) throws -> Int32 {
    let fd = open(url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
    guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    let deadline = ContinuousClock.now + .milliseconds(timeout)
    while flock(fd, timeout == 0 ? LOCK_EX : LOCK_EX | LOCK_NB) != 0 {
        let code = errno
        if code == EINTR { continue }
        if code != EWOULDBLOCK {
            close(fd)
            throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO)
        }
        if ContinuousClock.now >= deadline {
            close(fd)
            throw Failure.timeout("Core AI cache lock timed out after \(timeout) ms")
        }
        usleep(10000)
    }
    return fd
}

// JSONDecoder checks fragment boundaries without coercing arbitrary numbers.
private struct Fragment: Decodable {
    init(from decoder: Decoder) {}
}

// Seal only files in the unpublished temporary entry. Runtime publishes it.
@c(adaptive_coreai_seal)
public func seal(_ directory: CString, _ key: CString, _ graph: CString, _ config: CString,
                 _ compiler: CString, _ options: CString, _ extra: CString?,
                 _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32 {
    checked(error) {
        let root = URL(fileURLWithPath: String(cString: directory))
        let decoder = JSONDecoder()
        var fields = ["key": String(decoding: try JSONEncoder().encode(String(cString: key)), as: UTF8.self),
                      "graph": String(cString: graph), "config": String(cString: config),
                      "compiler_info": String(cString: compiler), "compiler_options": String(cString: options)]
        if let extra { fields["extra"] = String(cString: extra) }
        // Check each field in isolation, then join the original JSON fragments
        // so weight descriptions, graph flags and arbitrary user numbers survive.
        for (key, value) in fields {
            let data = Data(value.utf8)
            if key == "compiler_options" {
                _ = try decoder.decode([String: Fragment].self, from: data)
            } else {
                _ = try decoder.decode(Fragment.self, from: data)
            }
        }
        var hashes = [String: String]()
        try files(root.appendingPathComponent("model.aimodel"), "model.aimodel", &hashes)
        guard !hashes.isEmpty else { throw Failure.invalid("empty Core AI asset") }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        fields["files"] = String(decoding: try encoder.encode(hashes), as: UTF8.self)
        let members = try fields.sorted(by: { $0.key < $1.key }).map { key, value in
            String(decoding: try encoder.encode(key), as: UTF8.self) + ":" + value
        }
        let payload = Data(("{" + members.joined(separator: ",") + "}").utf8)
        _ = try decoder.decode(Manifest.self, from: payload)
        try payload.write(to: root.appendingPathComponent("meta.json"))
        try Data(digest(payload).utf8).write(to: root.appendingPathComponent("meta.sha256"))
    }
}
