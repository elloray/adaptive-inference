import Foundation

extension ONNX {
    /// Data and structural constants occupy disjoint domains. Never interpret
    /// integer tensor bytes as executable graph inputs or floating weights.
    struct Weight {
        let name: String
        let dimensions: [Int]
        var rank: Int { dimensions.count }
        let dtype: Int
        let matrix: Matrix?
        let indices: [Int]?

        private init(_ name: String, rank: Int, matrix: Matrix? = nil, indices: [Int]? = nil) {
            self.name = name
            self.dimensions = rank == 0 ? [] : [indices?.count ?? 1]
            self.dtype = matrix == nil ? 7 : 1
            self.matrix = matrix
            self.indices = indices
        }

        /// A low-precision initializer can only become an executable
        /// parameter via an explicit, validated Float32 conversion.
        init(converted name: String, from source: Weight, matrix: Matrix) {
            self.name = name
            dimensions = source.dimensions
            dtype = 1
            self.matrix = matrix
            indices = nil
        }

        static func constant(_ node: Node, limit: Int, files: ExternalData?) throws -> Weight {
            guard node.attributes.count == 1, let attr = node.attributes.first else {
                throw AdaptiveError("expected one inline Constant attribute")
            }
            switch (attr.key, attr.value) {
            case ("value", .tensor(let tensor)):
                return try Weight(tensor, limit: limit, output: node.output, files: files)
            case ("value_float", .scalar(let scalar)):
                try require(limit > 0, "ONNX weight budget exceeded")
                return try Weight(node.output, rank: 0, matrix: Matrix(rows: 1, columns: 1, [scalar]))
            case ("value_int", .integer(let value)):
                return Weight(node.output, rank: 0, indices: [value])
            case ("value_ints", .integers(let values)):
                try require(!values.isEmpty, "empty integer constant")
                return Weight(node.output, rank: 1, indices: values)
            default: throw AdaptiveError("unsupported ONNX constant")
            }
        }

        init(_ data: Data, limit: Int, output: String? = nil, files: ExternalData? = nil) throws {
            var tensor = ONNXProto(data), label = "", type = 0
            var dims = [Int](), values = [Float](), integers = [Int]()
            var storage: Int?, raw: Data?
            var external = ExternalReference()
            while let field = try tensor.next(repeated: [1, 4, 5, 7, 13, 16]) {
                if [4, 5, 7, 9].contains(field) {
                    try require(storage == nil || storage == field, "mixed ONNX weight encodings")
                    storage = field
                }
                switch field {
                case 1: try tensor.dimensions(into: &dims)
                case 2: type = try tensor.integer()
                case 4: try tensor.floats(into: &values, limit: limit)
                case 5: try tensor.integers(into: &integers, maximum: max(64, min(limit, 1 << 20)))
                case 7: try tensor.integers(into: &integers)
                case 8: label = try tensor.string()
                case 9: raw = try tensor.bytes()
                case 12, 16: _ = try tensor.bytes()
                case 13: try external.add(tensor.bytes())
                case 14: try external.setLocation(tensor.integer())
                default: throw AdaptiveError("expected a dense ONNX tensor")
                }
            }
            let name = output ?? label
            self.name = name
            dimensions = dims
            dtype = type
            let count = try product(dims)
            try require(!name.isEmpty, "unnamed ONNX initializer")
            if let bytes = try external.resolve(files, inline: storage != nil, type: type, count: count, limit: limit) {
                raw = bytes
                storage = 9
            }
            switch type {
            case 1:
                try require(count <= limit && (storage == 4 || storage == 9), "invalid Float32 weight or budget")
                if let raw {
                    try require(raw.count == count * 4, "inconsistent ONNX weight length")
                    values = raw.withUnsafeBytes { bytes in
                        (0..<count).map { i in
                            let bits = bytes.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)
                            return Float(bitPattern: UInt32(littleEndian: bits))
                        }
                    }
                }
                let height = dims.count >= 2 ? dims[0] : 1
                matrix = try Matrix(rows: height, columns: count / height, values)
                indices = nil
            case 2, 3, 10, 16:
                try require(count <= limit && (storage == 5 || storage == 9), "invalid compact weight or budget")
                let compact = try Self.compactValues(type, count: count, raw: raw, packed: integers)
                let height = dims.count >= 2 ? dims[0] : 1
                matrix = try Matrix(rows: height, columns: count / height, compact)
                indices = nil
            case 6, 7:
                let bytes = type == 6 ? 4 : 8
                try require(
                    dims.count <= 1 && count <= 64 && (storage == (type == 6 ? 5 : 7) || storage == 9),
                    "invalid structural integer tensor")
                if let raw {
                    try require(raw.count == count * bytes, "inconsistent integer tensor length")
                    integers = raw.withUnsafeBytes { buffer in
                        (0..<count).map { i -> Int in
                            if type == 6 {
                                return Int(Int32(littleEndian: buffer.loadUnaligned(fromByteOffset: i * 4, as: Int32.self)))
                            }
                            return Int(Int64(littleEndian: buffer.loadUnaligned(fromByteOffset: i * 8, as: Int64.self)))
                        }
                    }
                }
                try require(
                    integers.count == count && (type == 7 || integers.allSatisfy { Int32(exactly: $0) != nil }),
                    "invalid structural integer values")
                indices = integers
                matrix = nil
            default: throw AdaptiveError("unsupported ONNX weight type")
            }
        }

        private static func compactValues(_ type: Int, count: Int, raw: Data?, packed: [Int]) throws -> [Float] {
            func fromBits(_ bits: UInt16) -> Float {
                if type == 10 { return Float(Float16(bitPattern: bits)) }
                return Float(bitPattern: UInt32(bits) << 16)
            }
            if let raw {
                let step = type == 2 || type == 3 ? 1 : 2
                try require(raw.count == count * step, "inconsistent compact tensor length")
                return raw.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                    (0..<count).map { i in
                        if type == 2 { return Float(bytes[i]) }
                        if type == 3 { return Float(Int8(bitPattern: bytes[i])) }
                        let bits = bytes.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self)
                        return fromBits(UInt16(littleEndian: bits))
                    }
                }
            }
            try require(packed.count == count, "incorrect int32_data length")
            return try packed.map { value in
                if type == 2 || type == 3 {
                    let range = type == 2 ? (0...255) : (-128...127)
                    try require(range.contains(value), "invalid 8-bit weight")
                    return Float(value)
                }
                guard let bits = UInt16(exactly: value) else { throw AdaptiveError("invalid 16-bit weight") }
                return fromBits(bits)
            }
        }

        func matches(_ hint: Port) -> Bool {
            hint.dtype == dtype && hint.dimensions == dimensions.map { Optional($0) }
        }
    }
}
