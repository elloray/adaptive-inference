import Foundation

/// One session owns all layers. Failure after any layer write blocks further
/// decoding until reset or a new prefill replaces the sequence.
public actor TextSession {
    private let model: DenseDecoder
    private let device: ProjectionDevice
    private let fused: Bool
    private let cache: [PagedKV]
    public private(set) var position = 0
    public private(set) var valid = false

    init(model: DenseDecoder, device: ProjectionDevice, pageSize: Int, fused: Bool, budget: MemoryBudget) throws {
        self.model = model
        self.device = device
        self.fused = fused
        self.cache = try model.windows.map { window in
            try PagedKV(
                attention: model.attention, pageSize: pageSize, limit: model.context, budget: budget,
                window: window)
        }
    }

    public func reset() {
        for page in cache { page.reset() }
        position = 0
        valid = false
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

    private func apply(_ ids: [Int]) throws -> Matrix {
        do {
            let logits = try model.step(ids, at: position, pages: cache, on: device, fused: fused)
            position += ids.count
            valid = true
            return logits
        } catch {
            if cache.contains(where: { $0.length != position }) {
                valid = false
                for page in cache { page.invalidate() }
                throw AdaptiveError("partial KV write, prefill again. \(error)")
            }
            throw error
        }
    }
}
