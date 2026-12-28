import Foundation

/// A request-owned memory bank for repeated cross-attention queries. Construct
/// a new bank for a new encoder output or weights. There is no global lookup by
/// model ID and the caller never needs to fingerprint private input sequences.
public final class CrossAttentionMemory: Sendable {
    public let geometry: Attention
    public let batch, bytes: Int
    public let projectionMS: Double
    private let keys, values: Matrix
    private let valid: [Int]?
    private let budget: MemoryBudget?

    public init(
        source: Matrix, attention: Attention, keyWeights: Matrix, valueWeights: Matrix,
        batch: Int = 1, validKeys: [Int]? = nil, device: ProjectionDevice = .cpu,
        fused: Bool = true, budget: MemoryBudget? = nil
    ) throws {
        try require(
            batch > 0 && source.rows.isMultiple(of: batch) && keyWeights.rows == attention.kvWidth
                && valueWeights.rows == attention.kvWidth && keyWeights.columns == source.columns
                && valueWeights.columns == source.columns,
            "invalid cross-attention projection")
        if let mask = validKeys {
            try require(
                mask.count == batch && mask.allSatisfy { (1...source.rows / batch).contains($0) },
                "invalid encoder length")
        }
        let amount = try product([2, source.rows, attention.kvWidth, MemoryLayout<Float>.stride])
        try budget?.acquire(amount)
        let start = ContinuousClock.now
        do {
            if fused {
                let both = try device.fused(source, weights: [keyWeights, valueWeights])
                keys = both[0]
                values = both[1]
            } else {
                keys = try device.project(source, weights: keyWeights)
                values = try device.project(source, weights: valueWeights)
            }
        } catch {
            budget?.release(amount)
            throw error
        }
        projectionMS = milliseconds(.now - start)
        bytes = amount
        self.budget = budget
        self.batch = batch
        self.geometry = attention
        valid = validKeys
    }

    /// The composed path has already reserved the packed bank alongside
    /// decoder state. Split channels once and reuse the immutable matrices.
    init(packed: Matrix, attention: Attention) throws {
        try require(
            packed.columns.isMultiple(of: 2) && packed.columns / 2 == attention.kvWidth,
            "encoder memory must contain equally sized K and V")
        let width = attention.kvWidth
        keys = try TensorProgram.Step.Kernel.slice(start: 0, count: width).evaluate([packed], weights: [:])
        values = try TensorProgram.Step.Kernel.slice(start: width, count: width).evaluate([packed], weights: [:])
        bytes = packed.elements.count * MemoryLayout<Float>.stride
        geometry = attention
        projectionMS = 0
        batch = 1
        valid = nil
        budget = nil
    }

    deinit { budget?.release(bytes) }

    public func evaluate(_ projectedQuery: Matrix, strategy: Attention.Strategy = .init()) throws -> Matrix {
        try geometry.evaluate(
            query: projectedQuery, key: keys, value: values, batch: batch,
            validKeys: valid, strategy: strategy)
    }
}
