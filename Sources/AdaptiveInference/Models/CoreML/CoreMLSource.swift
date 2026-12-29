import CoreML
import Foundation

extension Preference {
    var coreMLConfiguration: MLModelConfiguration {
        coreMLConfiguration(functionName: nil)
    }

    func coreMLConfiguration(functionName: String?, allowLowPrecisionGPU: Bool = false) -> MLModelConfiguration {
        let config = MLModelConfiguration()
        switch self {
        case .system: config.computeUnits = .all
        case .cpu: config.computeUnits = .cpuOnly
        case .gpu: config.computeUnits = .cpuAndGPU
        case .ane: config.computeUnits = .cpuAndNeuralEngine
        }
        config.allowLowPrecisionAccumulationOnGPU = allowLowPrecisionGPU
        if let functionName { config.functionName = functionName }
        return config
    }
}

/// A specification owns its bytes. Caller-supplied compiled directories are
/// borrowed. Only the exact temporary result of a package compilation is owned.
final class CoreMLSource: Sendable {
    private enum Storage: Sendable {
        case specification(Data)
        case compiled(URL, temporary: Bool)
    }

    private let storage: Storage
    let digest: String

    private init(_ storage: Storage, digest: String) {
        self.storage = storage
        self.digest = digest
    }

    deinit {
        if case .compiled(let url, true) = storage {
            try? FileManager.default.removeItem(at: url)
        }
    }

    func asset() throws -> MLModelAsset {
        switch storage {
        case .specification(let bytes): return try MLModelAsset(specification: bytes)
        case .compiled(let url, _): return try MLModelAsset(url: url)
        }
    }

    func verify() throws {
        if case .compiled(let url, false) = storage {
            let actual = try fingerprintAsset(url)
            try require(actual == digest, "compiled Core ML asset changed during preparation")
        }
    }

    static func open(_ root: URL, options: LoadOptions) async throws -> CoreMLSource {
        try Task.checkCancellation()
        try require(
            root.isFileURL && CoreMLWorkload.recognizes(root) && options.programIndexDigest == nil,
            "expected a local Core ML asset without an external program index")
        let info = try root.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey, .fileSizeKey])
        func check(_ digest: String) throws {
            try require(options.digest == nil || options.digest == digest, "untrusted Core ML asset")
        }
        if root.pathExtension.lowercased() == "mlmodel" {
            let size = info.fileSize ?? -1
            let limit = options.budget ?? Resources.current().available / 2
            try require(info.isRegularFile == true && size > 0 && size <= limit, "invalid or excessive Core ML specification")
            let bytes = try Data(contentsOf: root)
            try require(bytes.count == size, "changed Core ML specification")
            let digest = Evidence.digest(bytes)
            try check(digest)
            return CoreMLSource(.specification(bytes), digest: digest)
        }
        try require(info.isDirectory == true, "expected a Core ML directory")
        let digest = try fingerprintAsset(root)
        try check(digest)
        if root.pathExtension.lowercased() == "mlmodelc" {
            return CoreMLSource(.compiled(root, temporary: false), digest: digest)
        }
        try Task.checkCancellation()
        let url = try await MLModel.compileModel(at: root).standardizedFileURL
        let actual = url.resolvingSymlinksInPath()
        try require(
            url.isFileURL && actual.pathExtension.lowercased() == "mlmodelc"
                && !actual.pathComponents.starts(with: root.pathComponents)
                && !root.pathComponents.starts(with: actual.pathComponents),
            "unexpected Core ML compiler output")
        let source = CoreMLSource(.compiled(url, temporary: true), digest: digest)
        try Task.checkCancellation()
        let after = try fingerprintAsset(root)
        try require(digest == after, "Core ML package changed during compilation")
        return source
    }
}
