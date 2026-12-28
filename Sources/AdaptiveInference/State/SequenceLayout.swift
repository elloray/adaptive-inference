/// A layout belongs to an activation edge. The private KV ring, recurrent
/// state and convolution history always retain their original canonical ABI.
/// The compiler proposes this policy only alongside the ordinary row path.
struct SequenceLayout: Sendable {
    static let rows = SequenceLayout(channels: [])
    private let channels: Set<String>
    var isEmpty: Bool { channels.isEmpty }

    private init(channels: Set<String>) { self.channels = channels }

    static func supports(_ op: TensorProgram.Step.Kernel) -> Bool {
        switch op {
        case .attention(_, causal: true, window: _), .rotary, .rotaryTable,
            .cumulativeSum, .add, .multiply, .binary, .channel: true
        case .convolution(let conv, _): conv.right == 0
        default: false
        }
    }

    /// Only actual producer/consumer edges count. A pending Metal writer
    /// must never require a separate transpose command before it completes.
    /// Keep a row output if any non-region reader cannot use its strides.
    init(program: TensorProgram, path: GeneratedPath, splitExperts: Set<String> = []) {
        let channelBlocks = path.blocks.filter { $0.order == .channels }
        let outputs = Set(channelBlocks.map { $0.region.output })
        var inputs = Set(channelBlocks.map { $0.region.input })
        var capable = Set<String>(), writers = Set<String>(), requiresRows = Set<String>()
        for step in program.steps where path.owner[step.name] == nil {
            if splitExperts.contains(step.name) {
                inputs.formUnion(step.inputs)
            } else if Self.supports(step.kernel) {
                capable.formUnion(step.inputs)
                writers.insert(step.name)
            } else {
                requiresRows.formUnion(step.inputs)
            }
        }
        for block in path.blocks where block.order == .rows { requiresRows.insert(block.region.input) }
        let reads = outputs.intersection(capable)
        let writes = inputs.intersection(writers).subtracting(requiresRows)
        channels = reads.union(writes)
    }

    func input(_ name: String, to op: TensorProgram.Step.Kernel) -> ResidentTensor.Order {
        channels.contains(name) && Self.supports(op) ? .channels : .rows
    }

    func output(_ name: String) -> ResidentTensor.Order {
        channels.contains(name) ? .channels : .rows
    }

    /// Relative indexing exposure, including repeated current-tile K/V
    /// reads for grouped attention. Older keys are always dense private rows.
    /// This is a conservative work proxy, not a physical bandwidth counter.
    func stridedBytes(
        _ step: TensorProgram.Step, rows: Int, bytesPerRow: [String: Int], start: Int = 0, runs: Int = 1
    ) -> Double {
        guard rows > 1, runs > 0, !isEmpty, Self.supports(step.kernel) else { return 0 }
        let count = rows * runs
        let out = bytesPerRow[step.name] ?? 0
        var result = output(step.name) == .channels && out > 4 ? Double(out) * Double(count) : 0
        for (index, name) in step.inputs.enumerated() where channels.contains(name) {
            let width = bytesPerRow[name] ?? 0
            guard width > 4 else { continue }
            let bytes = Double(width) * Double(count)
            switch step.kernel {
            case .attention(let a, _, let window):
                let pairs: Double
                if index == 0 {
                    // Query lanes also participate when reading older keys.
                    pairs = StreamCompiler.pairs(through: start + count, window: window)
                        - StreamCompiler.pairs(through: start, window: window)
                } else {
                    pairs = StreamCompiler.pairs(through: rows, window: window) * Double(runs)
                    result += Double(width) * Double(min(window ?? rows, rows)) * Double(runs)
                }
                result += pairs * Double(a.queryWidth) * 4
            case .convolution(let conv, _):
                result += bytes * Double(conv.taps) * Double(out / 4 / conv.groups)
            default: result += bytes
            }
        }
        return result
    }
}
