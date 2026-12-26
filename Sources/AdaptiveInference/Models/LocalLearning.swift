import Foundation

/// Ordinary calls never retain inputs unless the application supplies a
/// collector. A collector belongs to one identity and one enrollment cycle.
public enum LearningPolicy: Sendable {
    case disabled
    case bundled
    case local(LocalLearning)
}

enum LearningSample: Sendable {
    case graph(FunctionInput)
    case text(Prompt)
    case speech(Waveform)

    /// Copies must not alias an NDArray the caller can change after inference.
    /// Swift arrays for tokens and PCM already have value semantics.
    func snapshot(limit: Int) throws -> (LearningSample, String, Int) {
        switch self {
        case .graph(let input):
            var bytes = 0
            for value in input.tensors.values {
                let size = try product(value.shape + [MemoryLayout<Double>.stride])
                try require(size <= limit - bytes, "sample budget exceeded")
                bytes += size
            }
            let copy = try FunctionInput(
                input.entry, input.tensors.mapValues { try TensorValues($0).materialize() })
            return (.graph(copy), try copy.sampleDigest(), bytes)
        case .text(let prompt):
            let size = try product([prompt.tokens.count, MemoryLayout<Int>.stride])
            try require(size <= limit, "sample budget exceeded")
            return (self, prompt.sampleDigest, size)
        case .speech(let audio):
            let size = try product([audio.samples.count, MemoryLayout<Float>.stride])
            try require(size <= limit, "sample budget exceeded")
            return (self, audio.sampleDigest, size)
        }
    }
}

/// A short-lived, explicitly opted-in collection of completed reference
/// requests. Pass the same collector on the next load when the app is idle.
/// Collection never starts an inference, a worker or a timer.
public actor LocalLearning {
    private struct Pair {
        let first: LearningSample
        let key: String
        var check: LearningSample?
    }

    private let budget: Int
    private var used = 0
    private var owner: PlanIdentity?
    private var pairs = [RequestClass: Pair]()
    private var order = [RequestClass]()
    private var closed = false

    public init(maximumBytes: Int = 16 << 20) {
        budget = max(0, maximumBytes)
    }

    public var ready: Bool { pairs.values.contains { $0.check != nil } }
    public var retainedBytes: Int { used }

    /// Discard snapshots and permanently stop this collector. Create a fresh
    /// instance to opt in again. Cancel an already started load separately.
    public func stop() {
        pairs.removeAll()
        order.removeAll()
        used = 0
        closed = true
    }

    func record(_ sample: LearningSample, request: RequestClass, identity: PlanIdentity) {
        guard !closed, owner == nil || owner == identity, used < budget,
            pairs[request]?.check == nil, pairs[request] != nil || pairs.count < 4,
            let (copy, key, size) = try? sample.snapshot(limit: budget - used)
        else { return }
        if let pair = pairs[request] {
            guard pair.key != key else { return }
            pairs[request]?.check = copy
        } else {
            pairs[request] = Pair(first: copy, key: key)
            order.append(request)
        }
        owner = identity
        used += size
    }

    func accepts(_ identity: PlanIdentity) -> Bool {
        !closed && budget > 0 && (owner == nil || owner == identity)
    }

    func take(for identity: PlanIdentity) throws -> TuningInputs? {
        guard accepts(identity), ready else { return nil }
        defer { stop() }
        var graphs = [CalibrationSet<FunctionInput>]()
        var prompts = [CalibrationSet<Prompt>]()
        var audio = [CalibrationSet<Waveform>]()
        for request in order {
            guard let pair = pairs[request], let check = pair.check else { continue }
            // Pairing rounds only needs a per-set nonce. Do not persist a hash
            // that could be used to recognize the same private input later.
            func set<T: Sendable>(_ a: T, _ b: T) throws -> CalibrationSet<T> {
                try CalibrationSet(examples: [a], qualification: [b], sequenceDigest: UUID().uuidString)
            }
            switch (pair.first, check) {
            case (.graph(let a), .graph(let b)): graphs.append(try set(a, b))
            case (.text(let a), .text(let b)): prompts.append(try set(a, b))
            case (.speech(let a), .speech(let b)): audio.append(try set(a, b))
            default: throw AdaptiveError("inconsistent sample pair")
            }
        }
        try require([graphs.count, prompts.count, audio.count].filter { $0 > 0 }.count == 1, "mixed inputs")
        if !graphs.isEmpty { return .graph(graphs) }
        if !prompts.isEmpty { return .text(prompts) }
        return .speech(audio)
    }
}
