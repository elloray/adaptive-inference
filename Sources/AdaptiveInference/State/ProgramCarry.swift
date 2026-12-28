import CoreAI

/// An explicit state edge has two producers (or one for a retained
/// prompt) and one consumer. A concrete prompt extent does not constrain
/// later lengths when both recurrent ports accept a dynamic dimension.
struct ProgramCarryPort: Sendable {
    let input, prompt: NDArrayDescriptor
    let update: NDArrayDescriptor?

    init?(input: NDArrayDescriptor, prompt: NDArrayDescriptor, update: NDArrayDescriptor? = nil) throws {
        let producers = [prompt] + (update.map { [$0] } ?? [])
        guard producers.allSatisfy({ $0.scalarType == input.scalarType }) else {
            throw AdaptiveError("incompatible feedback scalar types")
        }
        let recurring = try ProgramDimensions.template([input.shape, (update ?? prompt).shape], with: nil)
        _ = try ProgramDimensions.template([recurring, prompt.shape], with: nil)
        guard recurring.contains(where: { $0 < 0 }) else { return nil }
        guard input.scalarType.probeWidth != nil, input.interleaveLayout == nil,
            producers.allSatisfy({ $0.interleaveLayout == nil }) else {
            throw AdaptiveError("dynamic feedback requires ordinary scalar tensors")
        }
        self.input = input
        self.prompt = prompt
        self.update = update
    }

    func compatible(with other: Self) -> Bool {
        input.scalarType == other.input.scalarType && input.shape == other.input.shape
            && prompt.shape == other.prompt.shape && update?.shape == other.update?.shape
    }
}

/// Metadata for one committed frame. Shapes are learned from the actual
/// output. Only a single increasing axis per feedback tensor is portable.
/// An unchanged dimension can represent a saturated sliding window.
struct ProgramCarryLayout: Sendable {
    var decoding = false
    private(set) var shapes = [String: [Int]]()
    private(set) var axes = [String: Int]()
    private(set) var feedback = 0, retained = 0
    private(set) var logical = 0, updateBytes = 0
    var bytes: Int { feedback + retained }

    static func growthAxis(
        from old: [Int], to next: [Int], prior: Int?, retained: Bool
    ) throws -> Int? {
        guard old.count == next.count, !retained || old == next else {
            throw AdaptiveError("retained shape or feedback rank changed")
        }
        var axis = prior
        for i in old.indices where old[i] != next[i] {
            guard next[i] > old[i], axis == nil || axis == i else {
                throw AdaptiveError("feedback must be stable or grow along one axis")
            }
            axis = i
        }
        return axis
    }

    mutating func bind(
        _ port: ProgramCarryPort, named name: String, shape: [Int], previous: Self?,
        value: NDArray?, limit: Int
    ) throws -> NDArrayDescriptor {
        if let previous {
            guard let old = previous.shapes[name] else { throw AdmissionFailure.unavailable }
            axes[name] = try Self.growthAxis(
                from: old, to: shape, prior: previous.axes[name], retained: port.update == nil)
        }
        let input = try ProgramDimensions.resolve(port.input, shape: shape)
        let producer = decoding ? (port.update ?? port.prompt) : port.prompt
        let output = try ProgramDimensions.resolve(producer, shape: shape)
        // The next recurrent output must also admit the fixed axes of
        // this prompt, even if the first producer leaves them unspecified.
        if !decoding, let update = port.update {
            _ = try ProgramDimensions.resolve(update, shape: shape)
        }
        let spec = ProgramTensor(shape: shape, type: input.scalarType)
        let count = try spec.bytes
        var padded = max(input.minimumByteCount, output.minimumByteCount)
        if let value {
            guard value.shape == shape, value.scalarType == spec.type, value.interleaveLayout == nil,
                value.strides.count == shape.count, let width = value.scalarType.probeWidth else {
                throw AdaptiveError("invalid dynamic state tensor")
            }
            // Returned views can have more padding than the minimum of
            // either descriptor. Account for the addressed span as well.
            var elements = 1
            for (n, stride) in zip(shape, value.strides) where n > 1 {
                guard stride >= 0, stride <= (Int.max - elements) / (n - 1) else {
                    throw AdaptiveError("invalid dynamic state strides")
                }
                elements += (n - 1) * stride
            }
            padded = max(padded, try product([elements, width]))
        }
        guard count > 0, count <= min(input.minimumByteCount, output.minimumByteCount),
            bytes <= limit, padded <= limit - bytes else { throw AdmissionFailure.insufficientMemory }
        shapes[name] = shape
        logical += count
        if port.update == nil { retained += padded }
        else {
            feedback += padded
            updateBytes += count
        }
        return input
    }
}
