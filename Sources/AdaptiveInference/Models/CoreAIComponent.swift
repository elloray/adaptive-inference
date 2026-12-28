import Foundation

/// A tensor component of a model export. Loading the decoder does not
/// implicitly run a tokenizer, an image encoder or an embedding network.
public enum CoreAIComponent: String, Sendable, Codable {
    case main, embedding
}

/// Opt into package metadata by opening the enclosing export. Opening
/// an isolated .aimodel must never read a config from its parent directory.
struct ProgramBundle: Sendable {
    let root: URL
    let component: CoreAIComponent
    let member: String
    let manifestDigest: String
    let packedLanguageCache: Bool
    struct Selection {
        let source: ProgramBundle
        let language: ProgramFacts.Fields
    }

    private struct Identity: Encodable {
        let version, manifest, component, asset: String
    }

    private static func metadata(_ root: URL) throws -> Data {
        let url = try AssetInventory.checkedURL(root, "metadata.json")
        guard let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize,
            (1...262_144).contains(size) else { throw AdaptiveError("invalid Core AI bundle manifest size") }
        let bytes = try Data(contentsOf: url)
        guard bytes.count == size else { throw AdaptiveError("changed Core AI bundle manifest") }
        return bytes
    }

    static func parse(
        _ data: Data, component: CoreAIComponent
    ) throws -> (member: String, language: ProgramFacts.Fields, packed: Bool) {
        let fields = try ProgramFacts.decode(data)
        guard case .string("0.2") = fields["metadata_version"],
            case .string(let kind) = fields["kind"], ["vlm", "llm"].contains(kind),
            case .dictionary(let assets) = fields["assets"],
            case .string(let main) = assets["main"], main.hasSuffix(".aimodel"),
            case .string(let path) = assets[component.rawValue], path.hasSuffix(".aimodel"),
            assets.values.filter({ value in
                guard case .string(let other) = value else { return false }
                return other.lowercased() == path.lowercased()
            }).count == 1,
            case .dictionary(let language) = fields["language"] else {
            throw AdaptiveError("unsupported or ambiguous Core AI bundle component")
        }
        // Only the selected, relative asset path will be resolved.
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        guard path.utf8.count <= 1024, !path.contains("\\"),
            !parts.contains(where: { $0 == "." || $0 == ".." || $0.isEmpty }) else {
            throw AdaptiveError("invalid Core AI component path")
        }
        return (path, language, kind == "vlm" && component == .main)
    }

    static func select(_ root: URL, component: CoreAIComponent?) throws -> Selection? {
        if root.pathExtension == "aimodel" {
            guard component == nil else { throw AdaptiveError("expected a Core AI bundle root") }
            return nil
        }
        let role = component ?? .main
        func read() throws -> Selection {
            let bytes = try metadata(root)
            let parsed = try parse(bytes, component: role)
            let source = Self(
                root: root, component: role, member: parsed.member, manifestDigest: Evidence.digest(bytes),
                packedLanguageCache: parsed.packed)
            return Selection(source: source, language: parsed.language)
        }
        if component != nil { return try read() }
        guard FileManager.default.fileExists(atPath: root.appending(path: "metadata.json").path) else { return nil }
        return try? read()
    }

    func fingerprint(_ content: String) throws -> String {
        try Evidence.digest(Evidence.data(Identity(
            version: "program-component-1", manifest: manifestDigest,
            component: component.rawValue, asset: content)))
    }

    func verify(_ url: URL) throws {
        guard try Evidence.digest(Self.metadata(root)) == manifestDigest,
            try AssetInventory.checkedURL(root, member, kind: .program) == url else {
            throw AdaptiveError("changed Core AI bundle component")
        }
    }
}

public extension Artifact {
    static func recognizesBundle(_ root: URL) -> Bool {
        (try? ProgramBundle.select(root, component: nil)) != nil
    }
}

extension Artifact {
    /// The load and calibration entry points share one manifest read and
    /// apply the same selection and digest policy.
    static func program(at root: URL, options: LoadOptions) throws -> Self? {
        let package = try ProgramBundle.select(root, component: options.coreAIComponent)
        guard root.pathExtension == "aimodel" || package != nil else { return nil }
        return try verified(root, expectedDigest: options.digest, package: package)
    }
}
