import Foundation

/// One session owns all layers. Failure after any layer write blocks further
/// decoding until reset or a new prefill replaces the sequence.
public actor TextSession {
    private let model: DenseDecoder
    private let device: ProjectionDevice
    private let fused: Bool
    public let precision: KVStoragePrecision
    private let cache: [PagedKV]
    public private(set) var position = 0
    public private(set) var valid = false

    init(
        model: DenseDecoder, device: ProjectionDevice, pageSize: Int, fused: Bool,
        budget: MemoryBudget, precision: KVStoragePrecision = .float32
    ) throws {
        self.model = model
        self.device = device
        self.fused = fused
        self.precision = precision
        self.cache = try model.windows.map { window in
            try PagedKV(
                attention: model.attention, pageSize: pageSize, limit: model.context, budget: budget,
                window: window, precision: precision)
        }
    }

    public func reset() {
        for page in cache { page.reset() }
        position = 0
        valid = false
    }

    /// Exports per-layer retained KV tensors (`[retainedRows * kvWidth]` FP32 each)
    /// for ANE/CPU prefill -> GPU decode state handoff.
    public func exportKV() throws -> (keys: [[Float]], values: [[Float]], length: Int) {
        try require(valid && position > 0, "cannot export empty text session KV")
        var keys = [[Float]]()
        var values = [[Float]]()
        keys.reserveCapacity(cache.count)
        values.reserveCapacity(cache.count)
        for page in cache {
            let exported = try page.exportKV()
            keys.append(exported.keys)
            values.append(exported.values)
        }
        return (keys, values, position)
    }

    /// Returns true if every layer's KV cache can roll back in `O(1)` to `targetPosition`.
    public func canRollback(to targetPosition: Int) -> Bool {
        guard valid && targetPosition >= 0 && targetPosition <= position else { return false }
        return cache.allSatisfy { $0.canRollback(to: targetPosition) }
    }

    /// Atomically rewinds every layer's KV cache to `targetPosition` in `O(1)` time
    /// so speculative decoding never recomputes an already-verified prefix.
    public func rollback(to targetPosition: Int) throws {
        try require(valid && targetPosition >= 0 && targetPosition <= position, "invalid session rollback target")
        try require(
            cache.allSatisfy { $0.canRollback(to: targetPosition) },
            "sliding-window KV layer wrapped; full prefill required")
        for page in cache {
            try page.rollback(to: targetPosition)
        }
        position = targetPosition
        if targetPosition == 0 { valid = false }
    }

    public func prefill(_ ids: [Int]) throws -> Matrix {
        try require(
            !ids.isEmpty && ids.count <= model.context && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt")
        reset()
        return try apply(ids)
    }

    public func decode(_ token: Int) throws -> Matrix {
        try require(
            valid && position < model.context && (0..<model.vocabSize).contains(token), "decode rejected")
        return try apply([token])
    }

    /// Appends a batch of `ids` onto the existing KV cache in a single causal pass
    /// and returns the hidden states (`[ids.count, width]`) for every token in `ids`.
    public func decodeBatchHidden(_ ids: [Int]) throws -> Matrix {
        try require(
            valid && position > 0 && !ids.isEmpty && ids.count <= model.context - position
                && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "batch decode rejected")
        return try applyHidden(ids)
    }

    /// Appends a batch of `ids` onto the existing KV cache in a single causal pass
    /// and returns logits only for the final token (`[1, vocabSize]`).
    public func decodeBatch(_ ids: [Int]) throws -> Matrix {
        let hidden = try decodeBatchHidden(ids)
        return try model.logits(hidden, device: device)
    }

    /// Appends a batch of `ids` onto the existing KV cache and returns logits for
    /// EVERY row (`[ids.count, vocabSize]`), used for speculative batch verification.
    public func decodeBatchAllLogits(_ ids: [Int]) throws -> Matrix {
        let hidden = try decodeBatchHidden(ids)
        return try model.allLogits(hidden, device: device)
    }

    /// Prefills the KV cache and returns logits for every row in `ids` (`[ids.count, vocabSize]`).
    public func prefillAllLogits(_ ids: [Int]) throws -> Matrix {
        let hidden = try prefillHidden(ids)
        return try model.allLogits(hidden, device: device)
    }

    /// Prefills the KV cache and returns the final hidden states before `lm_head`,
    /// allowing `MetalLanguageHead` to run device-side argmax with zero CPU readback.
    public func prefillHidden(_ ids: [Int]) throws -> Matrix {
        try require(
            !ids.isEmpty && ids.count <= model.context && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "invalid prompt")
        reset()
        return try applyHidden(ids)
    }

    /// Decodes one token and returns the hidden state before `lm_head`.
    public func decodeHidden(_ token: Int) throws -> Matrix {
        try require(
            valid && position < model.context && (0..<model.vocabSize).contains(token), "decode rejected")
        return try applyHidden([token])
    }

    private func applyHidden(_ ids: [Int]) throws -> Matrix {
        do {
            let hidden = try model.stepHidden(ids, at: position, pages: cache, on: device, fused: fused)
            position += ids.count
            valid = true
            return hidden
        } catch {
            if cache.contains(where: { $0.length != position }) {
                valid = false
                for page in cache { page.invalidate() }
                throw AdaptiveError("partial KV write, prefill again. \(error)")
            }
            throw error
        }
    }

    private func apply(_ ids: [Int]) throws -> Matrix {
        let hidden = try applyHidden(ids)
        return try model.logits(hidden, device: device)
    }
}
