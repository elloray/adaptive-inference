import CoreAI
import Foundation

/// Data-only rules for synthesizing small integer-valued controls. No route, code,
/// caller tensor or model-specific token convention is part of this contract.
public struct ProgramProbes: Sendable {
    public enum Rule: Sendable {
        case range(lower: Int64, upper: Int64)
        case constant(Int64)
        case coordinate(axis: Int, start: Int64)
        case extent(input: String, axis: Int)
        case step(start: Int64, stride: Int64)
        case position(prompt: String, axis: Int)
        case vector(values: [Int64], stepAt: Int, stride: Int64, prompt: String? = nil, promptAxis: Int = 0)
        case oneHot(axis: Int, prompt: String, promptAxis: Int)
        case prefixMask(axis: Int, prompt: String, promptAxis: Int, masked: Int64, appendCurrent: Bool)
    }

    public typealias Ports = [String: [String: Rule]]
    public let inputs: Ports
    /// Optional per-port overrides when the same native entry accepts a
    /// prompt and a continuation with different position or mask semantics.
    public let decode: Ports

    public init(inputs: Ports = [:], decode: Ports = [:]) {
        self.inputs = inputs
        self.decode = decode
    }

    func rule(entry: String, input: String, step: Int?) -> Rule? {
        if step != nil, let override = decode[entry]?[input] { return override }
        return inputs[entry]?[input]
    }

    /// Ignore neither malformed rules nor typos in a function or port name.
    /// The caller can still execute the original model without exploration.
    static func resolve(_ asset: Artifact, override: Self?) throws -> Self {
        let rules: Self
        if let override {
            rules = override
        } else if let json = try ProgramTopology.metadata("adaptive.probes", at: asset.url) {
            rules = try parse(json)
        } else {
            rules = Self(inputs: [:])
        }
        for ports in [rules.inputs, rules.decode] {
            for (entry, inputs) in ports {
                guard let d = asset.summary.entries.first(where: { $0.name == entry }),
                    !inputs.isEmpty, Set(inputs.keys).isSubset(of: d.inputs) else {
                    throw AdaptiveError("unknown probe input")
                }
            }
        }
        return rules
    }

    static func parse(_ json: String) throws -> Self {
        struct Declaration: Decodable {
            let version: Int
            let inputs, decode: Ports?
        }
        let bytes = Data(json.utf8)
        guard bytes.count <= 16_384, let object = try JSONSerialization.jsonObject(with: bytes) as? [String: Any],
            Set(object.keys).isSubset(of: ["version", "inputs", "decode"])
        else { throw AdaptiveError("invalid adaptive.probes metadata") }
        let value = try JSONDecoder().decode(Declaration.self, from: bytes)
        let data = Self(inputs: value.inputs ?? [:], decode: value.decode ?? [:])
        guard value.version == 1, !data.inputs.isEmpty || !data.decode.isEmpty else {
            throw AdaptiveError("invalid adaptive.probes version or empty domains")
        }
        return data
    }

    /// No operation in this set can use a public integer as an index,
    /// axis, extent, denominator, shift amount or other control.
    static func permitsBinaryData(_ operations: [String: Int]) -> Bool {
        let safe: Set<String> = [
            "const", "identity", "get_shape", "add", "sub", "mul", "maximum", "minimum", "relu", "cast",
            "equal", "not_equal", "less", "greater", "where", "batch_matmul", "matmul",
            "broadcasting_add", "broadcasting_sub", "broadcasting_mul", "broadcasting_maximum",
            "broadcasting_minimum", "broadcasting_equal", "broadcasting_not_equal", "broadcasting_less",
            "broadcasting_greater", "broadcasting_where", "broadcasting_batch_matmul",
        ]
        return !operations.isEmpty && operations.values.allSatisfy { $0 > 0 } && Set(operations.keys).isSubset(of: safe)
    }
}

extension ProgramProbes.Rule: Decodable {
    public init(from decoder: Decoder) throws {
        let fields = try decoder.singleValueContainer().decode([String: Field].self)
        func keys(_ expected: Set<String>) throws {
            try require(Set(fields.keys) == expected.union(["kind"]), "unknown or missing integer probe field")
        }
        func number(_ key: String) throws -> Int64 {
            guard case .number(let n) = fields[key] else { throw AdaptiveError("invalid probe integer") }
            return n
        }
        func text(_ key: String) throws -> String {
            guard case .text(let s) = fields[key], !s.isEmpty else { throw AdaptiveError("invalid probe string") }
            return s
        }
        func axis(_ name: String = "axis") throws -> Int {
            let n = try number(name)
            guard (0...63).contains(n) else { throw AdaptiveError("invalid probe axis") }
            return Int(n)
        }
        switch try text("kind") {
        case "range":
            try keys(["lower", "upper"])
            let lower = try number("lower"), upper = try number("upper")
            guard lower <= upper else { throw AdaptiveError("invalid integer interval") }
            self = .range(lower: lower, upper: upper)
        case "constant":
            try keys(["value"])
            self = .constant(try number("value"))
        case "coordinate":
            try keys(["axis", "start"])
            self = try .coordinate(axis: axis(), start: number("start"))
        case "extent":
            try keys(["input", "axis"])
            self = try .extent(input: text("input"), axis: axis())
        case "step":
            try keys(["start", "stride"])
            self = try .step(start: number("start"), stride: number("stride"))
        case "position":
            try keys(["prompt", "axis"])
            self = try .position(prompt: text("prompt"), axis: axis())
        case "vector":
            let relative = fields["prompt"] != nil
            try keys(relative ? ["values", "stepAt", "stride", "prompt", "promptAxis"] : ["values", "stepAt", "stride"])
            guard case .array(let values) = fields["values"] else { throw AdaptiveError("invalid index vector") }
            self = try .vector(
                values: values, stepAt: axis("stepAt"), stride: number("stride"),
                prompt: relative ? text("prompt") : nil, promptAxis: relative ? axis("promptAxis") : 0)
        case "oneHot":
            try keys(["axis", "prompt", "promptAxis"])
            self = try .oneHot(axis: axis(), prompt: text("prompt"), promptAxis: axis("promptAxis"))
        case "prefixMask":
            try keys(["axis", "prompt", "promptAxis", "masked", "appendCurrent"])
            guard case .flag(let append) = fields["appendCurrent"] else { throw AdaptiveError("invalid mask mode") }
            self = try .prefixMask(
                axis: axis(), prompt: text("prompt"), promptAxis: axis("promptAxis"),
                masked: number("masked"), appendCurrent: append)
        default: throw AdaptiveError("unknown integer probe rule")
        }
    }

    private enum Field: Decodable {
        case number(Int64), text(String), array([Int64]), flag(Bool)
        init(from decoder: Decoder) throws {
            let value = try decoder.singleValueContainer()
            if let n = try? value.decode(Int64.self) { self = .number(n) }
            else if let b = try? value.decode(Bool.self) { self = .flag(b) }
            else if let a = try? value.decode([Int64].self) { self = .array(a) }
            else { self = .text(try value.decode(String.self)) }
        }
    }

    /// Resolve once per port, before allocating or executing anything. All
    /// arithmetic, including representability in the eventual dtype, is checked.
    func resolve(
        shape: [Int], inputs: [String: [Int]], prompt: [String: [Int]], step: Int?
    ) throws -> IntegerPattern {
        func extent(_ shape: [Int]?, _ axis: Int) throws -> Int {
            guard let shape, shape.indices.contains(axis), shape[axis] > 0 else {
                throw AdaptiveError("unknown probe dimension")
            }
            return shape[axis]
        }
        func add(_ a: Int64, _ b: Int64) throws -> Int64 {
            let result = a.addingReportingOverflow(b)
            guard !result.overflow else { throw AdaptiveError("integer probe overflow") }
            return result.partialValue
        }
        func increment(_ start: Int64, _ stride: Int64) throws -> Int64 {
            let delta = Int64(step ?? 0).multipliedReportingOverflow(by: stride)
            guard !delta.overflow else { throw AdaptiveError("probe step overflow") }
            return try add(start, delta.partialValue)
        }
        switch self {
        case .range(let lower, let upper):
            guard lower <= upper else { throw AdaptiveError("empty probe interval") }
            return .range(lower, upper)
        case .constant(let value): return .range(value, value)
        case .coordinate(let axis, let start):
            let n = try extent(shape, axis)
            let stride = try product(Array(shape.dropFirst(axis + 1)))
            _ = try add(start, Int64(n - 1))
            return .coordinate(start, n, stride)
        case .extent(let input, let axis):
            let value = Int64(try extent(inputs[input], axis))
            return .range(value, value)
        case .step(let start, let stride):
            let value = try increment(start, stride)
            return .range(value, value)
        case .position(let input, let axis):
            guard let step, step >= 0 else { throw AdaptiveError("position rule needs a continuation") }
            let value = try add(Int64(extent(prompt[input], axis)), Int64(step))
            return .range(value, value)
        case .vector(var values, let index, let stride, let name, let axis):
            guard values.count <= 64, values.indices.contains(index), try product(shape) == values.count else {
                throw AdaptiveError("probe vector size or step index")
            }
            if let name {
                guard let step, step >= 0 else { throw AdaptiveError("relative vector requires a continuation") }
                values[index] = try add(values[index], Int64(extent(prompt[name], axis)))
            } else if axis != 0 { throw AdaptiveError("vector has no prompt") }
            values[index] = try increment(values[index], stride)
            return .vector(values)
        case .oneHot(let axis, let input, let source), .prefixMask(let axis, let input, let source, _, _):
            guard let step, step >= 0 else { throw AdaptiveError("mask requires a continuation") }
            let n = try extent(shape, axis)
            let index = try extent(prompt[input], source).addingReportingOverflow(step)
            guard !index.overflow, index.partialValue < n else { throw AdaptiveError("mask exceeds capacity") }
            let stride = try product(Array(shape.dropFirst(axis + 1)))
            if case .prefixMask(_, _, _, let masked, let append) = self {
                return .mask(n, stride, index.partialValue, masked, append)
            }
            return .hot(n, stride, index.partialValue)
        }
    }
}

enum IntegerPattern: Sendable {
    case components([IntegerDomain])
    case range(Int64, Int64)
    case coordinate(Int64, Int, Int)
    case vector([Int64])
    case hot(Int, Int, Int)
    case mask(Int, Int, Int, Int64, Bool)

    /// Floating mask ports accept only exactly representable integer controls.
    func tensor<T: Numeric & Scalar>(
        _ type: T.Type, shape: [Int], seed: inout UInt64
    ) throws -> NDArray {
        try NDArray(elements(type, shape: shape, seed: &seed), shape)
    }

    func bfloatTensor(shape: [Int], seed: inout UInt64) throws -> NDArray {
        let values = try elements(Float.self, shape: shape, seed: &seed)
        let exact = try values.map { value -> ProgramBFloat16 in
            let word = ProgramBFloat16(probe: value)
            guard word.value == value else { throw AdaptiveError("probe value exceeds bfloat16 precision") }
            return word
        }
        return try NDArray(exact, shape)
    }

    private func elements<T: Numeric>(
        _ type: T.Type, shape: [Int], seed: inout UInt64
    ) throws -> [T] {
        let count = try product(shape)
        switch self {
        case .components(let ranges):
            guard !ranges.isEmpty, ranges.count == 1 || ranges.count == shape.last,
                ranges.allSatisfy({ $0.lower <= $0.upper && T(exactly: $0.lower) != nil && T(exactly: $0.upper) != nil })
            else { throw AdaptiveError("inferred controls exceed shape or dtype") }
        case .range(let lower, let upper):
            guard lower <= upper, T(exactly: lower) != nil, T(exactly: upper) != nil else {
                throw AdaptiveError("probe interval exceeds tensor type")
            }
        case .vector(let array):
            guard array.count == count else { throw AdaptiveError("probe vector length mismatch") }
        case .coordinate(_, let n, let stride), .hot(let n, let stride, _), .mask(let n, let stride, _, _, _):
            guard n > 0, stride > 0 else { throw AdaptiveError("invalid probe axis extent") }
        }
        func draw(_ lower: Int64, _ upper: Int64, _ state: inout UInt64) -> Int64 {
            let width = UInt64(bitPattern: upper &- lower) &+ 1
            state = state &* 6_364_136_223_846_793_005 &+ 1
            let random = state ^ (state >> 33)
            let offset = width == 0 ? random : random % width
            return lower &+ Int64(bitPattern: offset)
        }
        var values = [T]()
        values.reserveCapacity(count)
        for index in 0..<count {
            if index.isMultiple(of: 4096) { try Task.checkCancellation() }
            let value: Int64
            switch self {
            case .components(let ranges):
                let component = ranges[index % ranges.count]
                value = draw(component.lower, component.upper, &seed)
            case .range(let lower, let upper):
                value = draw(lower, upper, &seed)
            case .coordinate(let start, let n, let stride):
                value = start + Int64(index / stride % n)
            case .vector(let array): value = array[index]
            case .hot(let n, let stride, let position):
                value = index / stride % n == position ? 1 : 0
            case .mask(let n, let stride, let position, let masked, let append):
                let column = index / stride % n
                value = column < position || (append && column == n - 1) ? 0 : masked
            }
            guard let x = T(exactly: value) else { throw AdaptiveError("probe value exceeds tensor type") }
            values.append(x)
        }
        return values
    }
}
