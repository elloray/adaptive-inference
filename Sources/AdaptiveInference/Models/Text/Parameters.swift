import Foundation

/// Strict Safetensors reader. The optional HF shard index must agree with the
/// individual tensor tables. No callbacks are imported from the model folder.
struct Parameters {
    struct Index: Decodable { let weight_map: [String: String] }
    private let files: [String: TensorFile]
    let identity: String
    let size: Int

    init(at root: URL, budget: Int) throws {
        let index = "model.safetensors.index.json"
        let locations: [String: String]?
        if FileManager.default.fileExists(atPath: root.appending(path: index).path) {
            locations = try Evidence.read(Index.self, at: AssetInventory.checkedURL(root, index)).weight_map
        } else {
            locations = nil
        }
        let names = Set(locations.map { Array($0.values) } ?? ["model.safetensors"])
        var files = [String: TensorFile]()
        var bytes = 0
        var sources = ["config.json", "tokenizer.json"] + names.sorted()
        if locations != nil { sources.append(index) }
        for name in names.sorted() {
            try require(name.hasSuffix(".safetensors") && !name.contains("/"), "invalid tensor shard name")
            let shard = try TensorFile(AssetInventory.checkedURL(root, name))
            for (key, field) in shard.fields {
                try require(
                    files[key] == nil && (locations == nil || locations?[key] == name),
                    "wrong or duplicate parameter")
                let count = try product(field.shape + [4])
                guard bytes <= budget && count <= budget - bytes else {
                    throw AdmissionFailure.insufficientMemory
                }
                bytes += count
                files[key] = shard
            }
        }
        try require(
            !files.isEmpty && (locations == nil || locations?.count == files.count), "incomplete weight set")
        self.files = files
        size = bytes
        let recipe = try sources.map { name in
            let digest = try Evidence.digest(file: AssetInventory.checkedURL(root, name))
            return "\(name)\t\(digest)\n"
        }.joined()
        identity = Evidence.digest(Data(recipe.utf8))
    }

    var names: Set<String> { Set(files.keys) }

    func read(_ name: String, _ shape: [Int]) throws -> [Float] {
        guard let file = files[name], let field = file.fields[name] else {
            throw AdaptiveError("missing \(name)")
        }
        let start = try file.offset(name, shape, types: ["F32", "F16", "BF16"])
        let count = try product(shape)
        let values = file.bytes.withUnsafeBytes { bytes in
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

    func matrix(_ name: String, _ rows: Int, _ columns: Int) throws -> Matrix {
        try Matrix(rows: rows, columns: columns, read(name, [rows, columns]))
    }
}
