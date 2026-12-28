import CoreAI
import CoreML
import Foundation

/// The default Core ML function's public multi-array ABI. It is independent
/// of the compute-unit mask used to instantiate the model.
public struct CoreMLInterface: Encodable, Sendable, Equatable {
    public struct Feature: Encodable, Sendable, Equatable {
        public struct Dimension: Encodable, Sendable, Equatable {
            public let lower: Int
            public let upper: Int?
        }
        public let name: String
        public let dtype: TensorValues.DType
        public let defaultShape: [Int]
        public let choices: [[Int]]
        public let ranges: [Dimension]

        private static func kind(_ type: MLMultiArrayDataType) throws -> TensorValues.DType {
            switch type {
            case .float16: return .float16
            case .float32: return .float32
            case .int32: return .int32
            default: throw AdaptiveError("unsupported Core ML array precision")
            }
        }

        init(_ feature: MLFeatureDescription, state: Bool) throws {
            name = feature.name
            try require(!feature.name.isEmpty, "empty Core ML port")
            if state {
                guard let constraint = feature.stateConstraint else {
                    throw AdaptiveError("expected a bounded Core ML state buffer")
                }
                dtype = try Self.kind(constraint.dataType)
                defaultShape = constraint.bufferShape
                choices = []
                ranges = []
                _ = try product(constraint.bufferShape)
            } else {
                guard let c = feature.multiArrayConstraint else {
                    throw AdaptiveError("expected a Core ML multi-array feature")
                }
                dtype = try Self.kind(c.dataType)
                defaultShape = c.shape.map(\.intValue)
                switch c.shapeConstraint.type {
                case .enumerated:
                    choices = c.shapeConstraint.enumeratedShapes.map { $0.map(\.intValue) }
                    ranges = []
                case .range:
                    choices = []
                    ranges = c.shapeConstraint.sizeRangeForDimension.map { value in
                        let range = value.rangeValue
                        let end = range.location.addingReportingOverflow(range.length)
                        let unlimited = end.overflow || range.length == NSNotFound || range.length <= 0
                        return Dimension(lower: range.location, upper: unlimited ? nil : end.partialValue - 1)
                    }
                case .unspecified:
                    choices = []
                    ranges = []
                @unknown default:
                    throw AdaptiveError("unknown Core ML shape constraint")
                }
            }
        }

        var bytes: Int {
            get throws {
                try product(defaultShape + [dtype == .float16 ? 2 : 4])
            }
        }

        func accepts(_ value: NDArray) -> Bool {
            let shape = value.shape
            guard shape.allSatisfy({ $0 > 0 }) else { return false }
            switch (dtype, value.scalarType) {
            case (.float32, .float32), (.float16, .float16), (.int32, .int32): break
            default: return false
            }
            if !choices.isEmpty { return choices.contains(shape) }
            if !ranges.isEmpty {
                return shape.count == ranges.count && zip(shape, ranges).allSatisfy { n, range in
                    n >= range.lower && n <= (range.upper ?? Int.max)
                }
            }
            return defaultShape.isEmpty || shape == defaultShape
        }
    }

    /// "main" names the default function at the Adaptive boundary, even
    /// when a package gives its default function a different internal name.
    public let entry = "main"
    public let inputs, outputs, states: [Feature]
    public let stateBytes: Int

    init(_ description: MLModelDescription) throws {
        func ports(_ map: [String: MLFeatureDescription], state: Bool = false) throws -> [Feature] {
            try map.keys.sorted().map { key in
                guard let item = map[key], item.name == key else { throw AdaptiveError("invalid Core ML port") }
                return try Feature(item, state: state)
            }
        }
        let x = try ports(description.inputDescriptionsByName)
        let y = try ports(description.outputDescriptionsByName)
        let memory = try ports(description.stateDescriptionsByName, state: true)
        try require(!x.isEmpty && !y.isEmpty, "expected Core ML tensor inputs and outputs")
        inputs = x
        outputs = y
        states = memory
        var total = 0
        for slot in memory {
            let cost = try slot.bytes
            try require(cost <= Int.max - total, "excessive Core ML state")
            total += cost
        }
        stateBytes = total
    }

    func validate(_ values: [String: NDArray]) throws {
        try require(values.count == inputs.count, "missing or extra Core ML input")
        for port in inputs {
            guard let x = values[port.name], port.accepts(x) else {
                throw AdaptiveError("incompatible Core ML input \(port.name)")
            }
        }
    }

    func classify(_ input: FunctionInput) throws -> RequestClass {
        let names = inputs.map(\.name)
        if input.entry == entry {
            try validate(input.tensors)
            return try input.request(ordered: names)
        }
        try require(!states.isEmpty, "a recurrent Core ML call needs declared state")
        let key = try SequenceBindings.classify(input, prompt: names, token: names, allowed: { _ in true })
        try validate(SequenceBindings.read(input, names, "prefill/"))
        for i in 0..<key.expectedSteps {
            try validate(SequenceBindings.read(input, names, "decode/\(i)/"))
        }
        return key
    }

    func admit(_ key: RequestClass, budget: MemoryBudget, resources: Resources) throws {
        guard key.phase == "function/" + entry && key.expectedSteps == 0
            || key.phase == SequenceBindings.phase && !states.isEmpty
                && (0...SequenceBindings.maximumSteps).contains(key.expectedSteps)
        else { throw AdmissionFailure.unavailable }
        guard stateBytes <= budget.remaining, stateBytes <= resources.available else {
            throw AdmissionFailure.insufficientMemory
        }
        var remaining = resources.available - stateBytes
        let calls = key.expectedSteps + 1
        for output in outputs where output.choices.isEmpty && output.ranges.isEmpty && !output.defaultShape.isEmpty {
            guard let size = try? output.bytes, size <= remaining / calls else {
                throw AdmissionFailure.insufficientMemory
            }
            remaining -= size * calls
        }
    }
}
