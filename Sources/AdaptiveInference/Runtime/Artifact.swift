import CoreAI
import Darwin
import Foundation

/// A snapshot belongs to the preparation transaction. Builders receive this copy,
/// never a mutable pointer captured when the key was computed.
public struct FrozenTensor: Sendable {
    public let dimensions: [Int]
    public let dtype: String
    public let bytes: Data
    public let digest: String

    public init(dimensions: [Int], dtype: String, data: Data) throws {
        guard let width = ["f32": 4, "f16": 2, "bf16": 2, "i8": 1, "u8": 1, "i32": 4][dtype],
            try product(dimensions + [width]) == data.count
        else { throw AdaptiveError("weight storage mismatch") }
        self.dimensions = dimensions
        self.dtype = dtype
        self.bytes = data.withUnsafeBytes { Data($0) }
        digest = Evidence.digest(bytes)
    }
}

/// A graph key is independent of the requested device and the user's goal.
public struct GraphRecipe: Sendable {
    public let key: String
    public let weights: [String: FrozenTensor]
    public let entries: [String]

    public init(
        graph: Data, revision: String, dependencies: [String: String],
        weights: [String: FrozenTensor], shapes: [String: [Int]], layout: String,
        precision: String, entries: [String], state: [String: String] = [:],
        rewrites: [String: String] = [:], signature: String = ""
    ) throws {
        struct Parameter: Encodable {
            let shape: [Int]
            let dtype, sha256: String
        }
        struct Identity: Encodable {
            let graph, revision, layout, precision, signature, system, runtime: String
            let dependencies, rewrites, state: [String: String]
            let shapes: [String: [Int]]
            let weights: [String: Parameter]
            let entries: [String]
        }
        try require(
            !graph.isEmpty && !revision.isEmpty && !layout.isEmpty && !precision.isEmpty && !entries.isEmpty
                && Set(entries).count == entries.count && entries.allSatisfy { !$0.isEmpty },
            "incomplete graph recipe")
        for shape in shapes.values { _ = try product(shape.map { $0 == -1 ? 1 : $0 }) }
        self.weights = weights
        self.entries = entries.sorted()
        let platform = HardwareProfile.current()
        let identity = Identity(
            graph: Evidence.digest(graph), revision: revision, layout: layout,
            precision: precision, signature: signature, system: platform.systemBuild,
            runtime: platform.runtimeVersion,
            dependencies: dependencies, rewrites: rewrites, state: state, shapes: shapes,
            weights: weights.mapValues { Parameter(shape: $0.dimensions, dtype: $0.dtype, sha256: $0.digest) },
            entries: self.entries)
        key = try Evidence.digest(Evidence.data(identity))
    }
}

public enum Publication: String, Sendable, Codable {
    case original, built, disk, rebuilt
}

/// Stable digest for a regular file or a directory package. Empty directories
/// do not matter. File names participate and no links or device files are followed.
func fingerprintAsset(_ url: URL, useFastCache: Bool = false) throws -> String {
    struct Member: Encodable {
        let path: String
        let sha256: String
    }
    let manager = FileManager.default
    var items = [Member]()
    func walk(_ item: URL, path: String) throws {
        let info = try item.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey, .isSymbolicLinkKey])
        try require(info.isSymbolicLink == false, "linked model member")
        if info.isDirectory == true {
            for child in try manager.contentsOfDirectory(at: item, includingPropertiesForKeys: nil) {
                try walk(child, path: path + "/" + child.lastPathComponent)
            }
        } else {
            try require(info.isRegularFile == true, "invalid asset member")
            let hash = useFastCache
                ? try FastDigestCache.shared.digest(file: item)
                : try Evidence.digest(file: item)
            items.append(Member(path: path, sha256: hash))
        }
    }
    try walk(url, path: "")
    try require(!items.isEmpty, "empty asset")
    return try Evidence.digest(Evidence.data(items.sorted { $0.path < $1.path }))
}

public struct Artifact: Sendable {
    public let url: URL
    public let digest: String
    public let summary: ProgramSummary
    public var entries: [String] { summary.entries.map(\.name).sorted() }
    public let source: Publication
    let owned: Bool
    let facts: ProgramFacts
    let bundle: ProgramBundle?
    /// The system cache and repair lock belong to the physical program,
    /// even when the planner also keys the component's manifest.
    let physicalDigest: String

    /// A prebuilt model is referenced at its original path. No copying, no implicit compilation.
    public static func open(
        _ root: URL, expectedDigest: String? = nil, component: CoreAIComponent? = nil
    ) throws -> Self {
        let package = try ProgramBundle.select(root, component: component)
        return try verified(root, expectedDigest: expectedDigest, package: package)
    }

    static func verified(
        _ root: URL, expectedDigest: String?, package: ProgramBundle.Selection?
    ) throws -> Self {
        let bundle = package?.source
        let url = try bundle.map { try AssetInventory.checkedURL(root, $0.member, kind: .program) } ?? root
        #if os(iOS)
        let content = try fingerprintAsset(url, useFastCache: true)
        #else
        let content = try fingerprintAsset(url, useFastCache: false)
        #endif
        let digest = try bundle?.fingerprint(content) ?? content
        try require(expectedDigest == nil || digest == expectedDigest, "untrusted model content")
        let summary = try ProgramSummary(asset: url)
        try require(!summary.entries.isEmpty, "no model functions")
        let facts = ProgramFacts.read(url, package: package)
        return Self(
            url: url, digest: digest, summary: summary, source: .original, owned: false,
            facts: facts, bundle: bundle, physicalDigest: content)
    }

    public func verify() throws {
        #if os(iOS)
        try verify(fast: true)
        #else
        try verify(fast: false)
        #endif
    }

    public func verify(fast: Bool) throws {
        try bundle?.verify(url)
        let content = try fingerprintAsset(url, useFastCache: fast)
        let current = try bundle?.fingerprint(content) ?? content
        try require(current == digest, "changed model content")
    }
}

final class FileLock: Sendable {
    let descriptor: Int32
    init(_ url: URL, wait: Bool = true) throws {
        let fd = open(url.path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw AdaptiveError("unable to open artifact lock") }
        var result: Int32
        repeat { result = flock(fd, wait ? LOCK_EX : LOCK_EX | LOCK_NB) } while result == -1 && errno == EINTR
        guard result == 0 else { close(fd); throw AdaptiveError("artifact lock acquisition") }
        descriptor = fd
    }
    deinit { close(descriptor) }

    /// Keep a potentially blocking interprocess wait off the cooperative pool.
    static func acquire(_ url: URL) async throws -> FileLock {
        let handle = try await withCheckedThrowingContinuation {
            (continuation: CheckedContinuation<FileLock, Error>) in
            DispatchQueue.global(qos: .utility).async {
                continuation.resume(with: Result { try FileLock(url) })
            }
        }
        try Task.checkCancellation()
        return handle
    }
}

/// The application supplies a trusted, in-process builder. A hit never evaluates
/// a serialized closure, script, dynamic library or executable from the cache.
public actor ArtifactStore {
    private struct Marker: Codable {
        let key, digest: String
        let entries: [String]
    }
    private let root: URL

    public init(directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        root = directory.standardizedFileURL.resolvingSymlinksInPath()
    }

    public func prepare(
        _ recipe: GraphRecipe,
        build: @Sendable (URL, [String: FrozenTensor]) throws -> Void
    ) async throws -> Artifact {
        let manager = FileManager.default
        let lock = try await FileLock.acquire(root.appending(path: recipe.key + ".lock"))
        defer { withExtendedLifetime(lock) {} }
        let target = root.appending(path: recipe.key, directoryHint: .isDirectory)
        let model = target.appending(path: "model.aimodel")
        let exists = manager.fileExists(atPath: target.path)
        if exists {
            let info = try target.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
            try require(info.isDirectory == true && info.isSymbolicLink == false, "unsafe artifact root")
            let marker = target.appending(path: "publication.json")
            if let data = try? marker.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey]),
                data.isSymbolicLink == false, data.isRegularFile == true,
                let record = try? Evidence.read(Marker.self, at: marker), record.key == recipe.key,
                record.entries == recipe.entries,
                let opened = try? Artifact.open(model, expectedDigest: record.digest),
                opened.entries == record.entries
            {
                return Artifact(
                    url: model, digest: opened.digest, summary: opened.summary, source: .disk, owned: true,
                    facts: opened.facts, bundle: nil, physicalDigest: opened.physicalDigest)
            }
        }
        let staging = root.appending(path: ".stage-" + UUID().uuidString, directoryHint: .isDirectory)
        try manager.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: staging) }
        let next = staging.appending(path: "model.aimodel")
        try build(next, recipe.weights)
        let built = try Artifact.open(next)
        try require(built.entries == recipe.entries, "published functions differ from graph contract")
        let marker = Marker(key: recipe.key, digest: built.digest, entries: built.entries)
        try Evidence.save(marker, at: staging.appending(path: "publication.json"))
        if exists {
            // Exchange two complete directories on the same volume. A failed
            // replacement leaves the old directory and all other keys intact.
            let status = renamex_np(staging.path, target.path, UInt32(RENAME_SWAP))
            try require(status == 0, "atomic artifact exchange unavailable")
        } else {
            try require(rename(staging.path, target.path) == 0, "atomic artifact publish failed")
        }
        return Artifact(
            url: model, digest: built.digest, summary: built.summary,
            source: exists ? .rebuilt : .built, owned: true,
            facts: built.facts, bundle: nil, physicalDigest: built.physicalDigest)
    }
}
