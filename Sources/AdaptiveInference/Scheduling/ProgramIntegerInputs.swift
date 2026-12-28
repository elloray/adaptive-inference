import CoreAI

/// Evidence for synthetic comparison inputs. A range is a safe subset,
/// not an assertion that all other values are illegal application data.
/// Multiple intervals correspond to coordinates in the last dimension.
public struct ProgramIntegerInput: Codable, Sendable, Equatable {
    public enum Basis: String, Codable, Sendable {
        case data, gatherND, gatherAlongAxis, reshape, broadcast, tile, transpose, expandDims
    }

    public let basis: Basis
    public let ranges: [IntegerDomain]

    var pattern: IntegerPattern { .components(ranges) }

    /// The public summary is an asset-wide census. Infer operand roles
    /// only when the complete signature and the sole operation force
    /// them. In particular a hidden constant is never a vocabulary size.
    static func infer(
        operations: [String: Int], inputs: [String: ProgramTensor],
        outputs: [String: ProgramTensor], complete: Bool
    ) throws -> [String: Self] {
        let integers = inputs.filter { $0.value.type.probeIntegerMax != nil }
        guard !integers.isEmpty, operations.values.allSatisfy({ $0 > 0 }) else { return [:] }
        if ProgramProbes.permitsBinaryData(operations) {
            let pair = try IntegerDomain(0, 1)
            return integers.mapValues { _ in Self(basis: .data, ranges: [pair]) }
        }
        guard complete, inputs.count == 2, integers.count == 1, outputs.count == 1,
            let (key, control) = integers.first, let maximum = control.type.probeIntegerMax,
            let data = inputs.first(where: { $0.key != key })?.value,
            data.type == .float16 || data.type == .float32,
            let output = outputs.values.first, output.type == data.type,
            [data, control, output].allSatisfy({
                $0.shape.count <= 64 && $0.shape.allSatisfy { $0 > 0 && $0 <= Int(Int32.max) }
            }) else { return [:] }
        var counts = operations
        let constants = counts.removeValue(forKey: "const") ?? 0
        guard counts.count == 1, let (op, count) = counts.first, count == 1 else { return [:] }
        let x = data.shape, y = output.shape
        let shape = control.shape
        // A public output that could simply forward the data does not
        // identify the operand roles of an otherwise unobservable operation.
        guard x != y, !shape.isEmpty else { return [:] }

        func indices(_ sizes: [Int], _ basis: Basis) throws -> [String: Self] {
            let domains = try sizes.map { try IntegerDomain(0, min(maximum, Int64($0 - 1))) }
            return [key: Self(basis: basis, ranges: domains)]
        }
        func vector(_ values: [Int], _ basis: Basis) throws -> [String: Self] {
            guard shape == [values.count], values.allSatisfy({ $0 >= 0 && Int64($0) <= maximum }) else {
                return [:]
            }
            let domains = try values.map { try IntegerDomain(Int64($0), Int64($0)) }
            return [key: Self(basis: basis, ranges: domains)]
        }

        // Axis is a scalar operand. The only constant must supply it,
        // leaving the ranked float and integer ports as data and indices.
        if op == "gather_along_axis" {
            guard constants == 1, x.count == shape.count, y == shape,
                let common = x.min() else { return [:] }
            return try indices([common], .gatherAlongAxis)
        }
        guard constants == 0 else { return [:] }
        switch op {
        case "gather_nd":
            guard let depth = shape.last, depth <= x.count,
                y == Array(shape.dropLast()) + Array(x.dropFirst(depth)) else { return [:] }
            return try indices(Array(x.prefix(depth)), .gatherND)
        case "reshape":
            guard try product(x) == product(y) else { return [:] }
            return try vector(y, .reshape)
        case "broadcast_to":
            guard x.count <= y.count, zip(x.reversed(), y.reversed()).allSatisfy({ $0 == 1 || $0 == $1 })
            else { return [:] }
            return try vector(y, .broadcast)
        case "tile":
            guard x.count == y.count, zip(x, y).allSatisfy({ $1.isMultiple(of: $0) }) else { return [:] }
            return try vector(zip(x, y).map { $1 / $0 }, .tile)
        case "transpose":
            guard x.count == y.count, Set(x).count == x.count, Set(x) == Set(y) else { return [:] }
            return try vector(y.compactMap { x.firstIndex(of: $0) }, .transpose)
        case "expand_dims":
            // Without existing singleton axes the insertion is unique.
            guard !x.contains(1), y.filter({ $0 != 1 }) == x, y.count > x.count else { return [:] }
            return try vector(y.indices.filter { y[$0] == 1 }, .expandDims)
        default: return [:]
        }
    }
}

private extension NDArray.ScalarType {
    // All inferred controls are nonnegative. UInt64 needs no more than
    // Int64.max here because extents are representable Swift dimensions.
    var probeIntegerMax: Int64? {
        switch self {
        case .int8: Int64(Int8.max)
        case .uint8: Int64(UInt8.max)
        case .int16: Int64(Int16.max)
        case .uint16: Int64(UInt16.max)
        case .int32: Int64(Int32.max)
        case .uint32: Int64(UInt32.max)
        case .int64, .uint64: .max
        default: nil
        }
    }
}
