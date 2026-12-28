import Foundation

/// Inclusive bounds in the caller's integer type, before packing,
/// conversion or lookup. A proof may restrict rather than exhaust the
/// legal domain of an opaque model.
public struct IntegerDomain: Hashable, Codable, Sendable {
    public let lower, upper: Int64

    init(_ lower: Int64, _ upper: Int64) throws {
        guard lower <= upper else { throw AdaptiveError("empty integer input domain") }
        self.lower = lower
        self.upper = upper
    }

    func intersecting(_ other: Self) throws -> Self {
        try Self(max(lower, other.lower), min(upper, other.upper))
    }

    func contains(_ value: Int64) -> Bool { value >= lower && value <= upper }
}

/// A nonconstant integer expression scale * input + offset. A signed
/// 64-bit product plus a signed 64-bit term always fits in Int128.
/// Store only checked 64-bit coefficients in the graph identity.
struct IndexTransform: Hashable, Encodable, Sendable {
    let scale, offset: Int64

    /// Invert the inclusive interval exactly. Swift integer division
    /// rounds toward zero, so ceil and floor need opposite corrections.
    func preimage(of bounds: IntegerDomain) throws -> IntegerDomain {
        guard scale != 0 else { throw AdaptiveError("expected an input-dependent row index") }
        let a = Int128(bounds.lower) - Int128(offset)
        let b = Int128(bounds.upper) - Int128(offset)
        let (low, high) = scale > 0 ? (a, b) : (-b, -a)
        let divisor = abs(Int128(scale))
        let left = low / divisor + (low % divisor > 0 ? 1 : 0)
        let right = high / divisor - (high % divisor < 0 ? 1 : 0)
        guard let lower = Int64(exactly: max(left, Int128(Int64.min))),
            let upper = Int64(exactly: min(right, Int128(Int64.max))) else {
            throw AdaptiveError("index expression has no representable input")
        }
        return try IntegerDomain(lower, upper)
    }

    func packed(_ raw: Int64) throws -> Float {
        let value = Int128(scale) * Int128(raw) + Int128(offset)
        guard let row = Int64(exactly: value), let exact = Float(exactly: row) else {
            throw AdaptiveError("unrepresentable gather index")
        }
        return exact
    }
}

/// Every intermediate integer type places a constraint on the original
/// public value. Preserve it even if later arithmetic cancels the shift.
struct IndexTranslation: Sendable {
    let domain: IntegerDomain
    let transform: IndexTransform

    init(type: TensorProgram.Input.IndexType) throws {
        domain = type == .int32
            ? try IntegerDomain(Int64(Int32.min), Int64(Int32.max)) : try IntegerDomain(.min, .max)
        transform = IndexTransform(scale: 1, offset: 0)
    }

    private init(domain: IntegerDomain, transform: IndexTransform) {
        self.domain = domain
        self.transform = transform
    }

    func applying(
        multiplier: Int64 = 1, adding term: Int128 = 0, type: TensorProgram.Input.IndexType
    ) throws -> Self {
        let shifted = (Int128(transform.offset) * Int128(multiplier)).addingReportingOverflow(term)
        guard !shifted.overflow, let offset = Int64(exactly: shifted.partialValue),
            let scale = Int64(exactly: Int128(transform.scale) * Int128(multiplier))
        else { throw AdaptiveError("unrepresentable index coefficients") }
        let next = IndexTransform(scale: scale, offset: offset)
        let limit = try next.preimage(of: Self(type: type).domain)
        return try Self(domain: domain.intersecting(limit), transform: next)
    }

    func lookingUp(rows: Int) throws -> Self {
        guard (1...(1 << 24)).contains(rows) else { throw AdaptiveError("invalid row lookup size") }
        let legal = try transform.preimage(of: IntegerDomain(-Int64(rows), Int64(rows - 1)))
        return try Self(domain: domain.intersecting(legal), transform: transform)
    }
}

/// Pack one column per distinct expression in deterministic order. No
/// original or intermediate ID goes through FP32 before its range check.
struct IndexPacking: Encodable, Sendable {
    let domain: IntegerDomain
    let transforms: [IndexTransform]

    init(readers: [IndexTranslation]) throws {
        guard let first = readers.first else { throw AdaptiveError("unused integer input") }
        domain = try readers.dropFirst().reduce(first.domain) { try $0.intersecting($1.domain) }
        transforms = Set(readers.map(\.transform)).sorted {
            ($0.scale, $0.offset) < ($1.scale, $1.offset)
        }
    }

    func write(_ raw: Int64, into data: inout [Float], at start: Int) throws {
        guard domain.contains(raw), start >= 0, transforms.count <= data.count - start else {
            throw AdaptiveError("gather index outside the lookup table")
        }
        for (i, transform) in transforms.enumerated() {
            data[start + i] = try transform.packed(raw)
        }
    }
}
