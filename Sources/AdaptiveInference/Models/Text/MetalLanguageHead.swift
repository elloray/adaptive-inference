import Foundation
import Metal

/// GPU-resident language modeling head (`RMSNorm + LM Head + Device Argmax`)
/// eliminating CPU FP32 vocabulary projection bottlenecks on large-vocab LLMs.
public final class MetalLanguageHead: Sendable {
    private enum Storage: Sendable {
        case fp16(ResidentBufferLease, offset: Int)
        case quantized4Bit(ResidentPackedWeights)
        case quantized8Bit(ResidentPackedWeights)
    }

    public let vocabSize: Int
    public let width: Int
    public let zeroCopyMapped: Bool
    private let finalScale: [Float]
    private let epsilon: Float
    private let metal: MetalExecutor
    private let storage: Storage

    public init(
        head: Matrix, finalScale: [Float], epsilon: Float, metal: MetalExecutor,
        quantized4Bit: Bool = true, groupSize: Int = 64
    ) throws {
        try require(head.columns == finalScale.count && head.rows > 0, "invalid GPU language head dimensions")
        self.vocabSize = head.rows
        self.width = head.columns
        self.zeroCopyMapped = false
        self.finalScale = finalScale
        self.epsilon = epsilon
        self.metal = metal
        if quantized4Bit && head.columns >= 8 {
            let group = min(groupSize, head.columns)
            let packed = try PackedWeights(head, bits: 4, groupSize: group)
            storage = .quantized4Bit(try packed.prepareResident(on: metal))
        } else {
            let halves = head.elements.map(Float16.init)
            let buffer = try metal.copy(halves)
            storage = .fp16(metal.leaseResident(buffer), offset: 0)
        }
    }

    /// Creates a zero-copy GPU FP16 language head directly backed by an `mmap`-aliased
    /// Safetensors `MTLBuffer` without inflating or duplicating weights in RAM.
    public init(
        mappedHead: MappedWeightBuffer, finalScale: [Float], epsilon: Float, metal: MetalExecutor
    ) throws {
        try require(
            mappedHead.dtype == .float16 && mappedHead.shape.count == 2
                && mappedHead.shape[0] > 0 && mappedHead.shape[1] == finalScale.count
                && mappedHead.byteOffset.isMultiple(of: 4),
            "mapped GPU language head requires 4-byte-aligned 2D float16 weights")
        guard let buffer = mappedHead.metalBuffer else {
            throw AdaptiveError("mapped weight buffer has no Metal backing")
        }
        self.vocabSize = mappedHead.shape[0]
        self.width = mappedHead.shape[1]
        self.zeroCopyMapped = true
        self.finalScale = finalScale
        self.epsilon = epsilon
        self.metal = metal
        // Retain the `MTLBuffer` via `ResidentBufferLease`; `MappedWeightBuffer`
        // transferred `munmap` ownership to the buffer's deallocator.
        self.storage = .fp16(metal.leaseResident(buffer), offset: mappedHead.byteOffset)
    }

    /// Reuses an existing GPU-resident 4-bit or 8-bit `ResidentPackedWeights`
    /// allocation so callers like `CompactDenseDecoder` never duplicate large
    /// vocabulary heads and keep `generate()` 100% consistent with session logits.
    init(
        residentPackedHead: ResidentPackedWeights, finalScale: [Float], epsilon: Float, metal: MetalExecutor
    ) throws {
        try require(
            (residentPackedHead.bits == 4 || residentPackedHead.bits == 8)
                && residentPackedHead.columns == finalScale.count
                && residentPackedHead.rows > 0,
            "invalid resident quantized GPU language head")
        self.vocabSize = residentPackedHead.rows
        self.width = residentPackedHead.columns
        self.zeroCopyMapped = residentPackedHead.zeroCopyMapped
        self.finalScale = finalScale
        self.epsilon = epsilon
        self.metal = metal
        self.storage = residentPackedHead.bits == 4
            ? .quantized4Bit(residentPackedHead)
            : .quantized8Bit(residentPackedHead)
    }

    /// Reuses an existing GPU-resident FP16 buffer lease (zero-copy `mmap` or
    /// uploaded) without allocating a second copy of `lm_head`.
    init(
        residentFP16Lease: ResidentBufferLease, offset: Int, vocabSize: Int, width: Int,
        zeroCopyMapped: Bool, finalScale: [Float], epsilon: Float, metal: MetalExecutor
    ) throws {
        try require(
            vocabSize > 0 && width == finalScale.count && offset >= 0 && offset.isMultiple(of: 2),
            "invalid resident FP16 GPU language head")
        self.vocabSize = vocabSize
        self.width = width
        self.zeroCopyMapped = zeroCopyMapped
        self.finalScale = finalScale
        self.epsilon = epsilon
        self.metal = metal
        self.storage = .fp16(residentFP16Lease, offset: offset)
    }

    /// Computes RMSNorm on the final hidden row and returns the winning token ID
    /// + logit directly from GPU without transferring the full vocabulary back to CPU.
    public func nextToken(from hidden: Matrix) async throws -> (token: Int, logit: Float) {
        let last = try hidden.taking(hidden.rows - 1..<hidden.rows)
            .rmsNorm(gain: finalScale, epsilon: epsilon)
        let halfLimit = Float(Float16.greatestFiniteMagnitude)
        let halfInput = last.elements.map { Float16(min(halfLimit, max(-halfLimit, $0))) }
        let mpp = try metal.mpp()
        switch storage {
        case .fp16(let weights, let offset):
            return try await mpp.argmaxLMHeadFP16(
                hidden: halfInput, weightBuffer: weights.buffer,
                vocabSize: vocabSize, width: width, weightOffset: offset)
        case .quantized4Bit(let packed):
            return try await mpp.argmaxLMHeadQ4(hidden: halfInput, weights: packed)
        case .quantized8Bit(let packed):
            return try await mpp.argmaxLMHeadQ8(hidden: halfInput, weights: packed)
        }
    }
}
