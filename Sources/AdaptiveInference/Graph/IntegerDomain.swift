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

    /// The preimage of this interval under x -> x + offset, restricted
    /// to representable Int64 inputs. Exact even at either integer limit.
    func translatedBack(by offset: Int64) throws -> Self {
        let a = lower.subtractingReportingOverflow(offset)
        let b = upper.subtractingReportingOverflow(offset)
        guard !(a.overflow && offset < 0), !(b.overflow && offset > 0) else {
            throw AdaptiveError("index translation has no representable input")
        }
        return try Self(a.overflow ? .min : a.partialValue, b.overflow ? .max : b.partialValue)
    }

    func contains(_ value: Int64) -> Bool { value >= lower && value <= upper }
}

/// Every intermediate integer type places a constraint on the original
/// public value. Resolve those constraints prior to doing any arithmetic.
struct IndexTranslation: Hashable, Encodable, Sendable {
    let domain: IntegerDomain
    let offset: Int64

    init(type: TensorProgram.Input.IndexType) throws {
        domain = type == .int32
            ? try IntegerDomain(Int64(Int32.min), Int64(Int32.max)) : try IntegerDomain(.min, .max)
        offset = 0
    }

    private init(domain: IntegerDomain, offset: Int64) {
        self.domain = domain
        self.offset = offset
    }

    func adding(_ delta: Int64, type: TensorProgram.Input.IndexType) throws -> Self {
        let next = offset.addingReportingOverflow(delta)
        guard !next.overflow else { throw AdaptiveError("unrepresentable integer index offset") }
        let limit = try Self(type: type).domain.translatedBack(by: next.partialValue)
        return try Self(domain: domain.intersecting(limit), offset: next.partialValue)
    }

    func sharing(_ other: Self) throws -> Self {
        guard offset == other.offset else { throw AdaptiveError("different offsets for a shared index input") }
        return try Self(domain: domain.intersecting(other.domain), offset: offset)
    }

    func lookingUp(rows: Int) throws -> Self {
        guard (1...(1 << 24)).contains(rows) else { throw AdaptiveError("invalid row lookup size") }
        let legal = try IntegerDomain(-Int64(rows), Int64(rows - 1)).translatedBack(by: offset)
        return try Self(domain: domain.intersecting(legal), offset: offset)
    }

    func packed(_ raw: Int64) throws -> Int64 {
        let index = raw.addingReportingOverflow(offset)
        guard domain.contains(raw), !index.overflow else {
            throw AdaptiveError("gather index outside the lookup table")
        }
        return index.partialValue
    }
}
