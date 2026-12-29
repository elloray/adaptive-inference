import Foundation
import Metal

/// Strict Safetensors reader. The optional HF shard index must agree with the
/// individual tensor tables. No callbacks are imported from the model folder.
struct Parameters {
    struct Index: Decodable { let weight_map: [String: String] }
    struct WeightLocation: Sendable {
        let url: URL
        let fileOffset: Int
        let byteCount: Int
        let shape: [Int]
        let dtype: TensorDType
    }
    private let files: [String: TensorFile]
    let locations: [String: WeightLocation]
    let identity: String
    let size: Int

    init(
        at root: URL, budget: Int, compactBytesPerElement: Double? = nil,
        fileDigestCache: CompactWeightCache? = nil
    ) throws {
        let index = "model.safetensors.index.json"
        let locations: [String: String]?
        if FileManager.default.fileExists(atPath: root.appending(path: index).path) {
            locations = try Evidence.read(Index.self, at: AssetInventory.checkedURL(root, index)).weight_map
        } else {
            locations = nil
        }
        let names = Set(locations.map { Array($0.values) } ?? ["model.safetensors"])
        var files = [String: TensorFile]()
        var weightLocations = [String: WeightLocation]()
        var bytes = 0
        var sources = ["config.json", "tokenizer.json"] + names.sorted()
        if locations != nil { sources.append(index) }
        for name in names.sorted() {
            try require(name.hasSuffix(".safetensors") && !name.contains("/"), "invalid tensor shard name")
            let shardURL = try AssetInventory.checkedURL(root, name)
            let shard = try TensorFile(shardURL)
            for (key, field) in shard.fields {
                try require(
                    files[key] == nil && (locations == nil || locations?[key] == name),
                    "wrong or duplicate parameter")
                let count: Int
                if let scale = compactBytesPerElement {
                    let elems = try product(field.shape)
                    count = max(1, Int((Double(elems) * scale).rounded(.up)))
                } else {
                    count = try product(field.shape + [4])
                }
                guard bytes <= budget && count <= budget - bytes else {
                    throw AdmissionFailure.insufficientMemory
                }
                bytes += count
                files[key] = shard
                if let dtype = TensorDType(safetensors: field.dtype) {
                    weightLocations[key] = WeightLocation(
                        url: shardURL,
                        fileOffset: shard.start + field.data_offsets[0],
                        byteCount: field.data_offsets[1] - field.data_offsets[0],
                        shape: field.shape,
                        dtype: dtype)
                }
            }
        }
        try require(
            !files.isEmpty && (locations == nil || locations?.count == files.count), "incomplete weight set")
        self.files = files
        self.locations = weightLocations
        size = bytes
        let recipe = try sources.map { name in
            let url = try AssetInventory.checkedURL(root, name)
            let digest = try fileDigestCache?.cachedFileDigest(for: url) ?? Evidence.digest(file: url)
            return "\(name)\t\(digest)\n"
        }.joined()
        identity = Evidence.digest(Data(recipe.utf8))
    }

    var names: Set<String> { Set(files.keys) }

    func read(_ name: String, _ shape: [Int]) throws -> [Float] {
        guard let file = files[name] else {
            throw AdaptiveError("missing \(name)")
        }
        return try file.floats(name, shape: shape)
    }

    func matrix(_ name: String, _ rows: Int, _ columns: Int) throws -> Matrix {
        try Matrix(rows: rows, columns: columns, read(name, [rows, columns]))
    }

    func mapWeight(_ name: String, device: (any MTLDevice)? = nil) throws -> MappedWeightBuffer {
        guard let loc = locations[name] else {
            throw AdaptiveError("missing or unmappable weight \(name)")
        }
        return try MappedWeightBuffer(
            file: loc.url, fileOffset: loc.fileOffset, byteCount: loc.byteCount,
            shape: loc.shape, dtype: loc.dtype, device: device)
    }
}
