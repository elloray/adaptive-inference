import Foundation
import Metal

/// Reusable per-session GPU scratch allocations eliminating all per-token
/// `MTLHeap` pool lookups, `Mutex` locks, and `addCompletedHandler` closures
/// during single-command-buffer decode.
final class CompactGPUScratch: @unchecked Sendable {
    private let metal: MetalExecutor
    let width: Int
    let queryWidth: Int
    let kvWidth: Int
    let intermediateWidth: Int
    let heads: Int
    let headDim: Int
    let argmaxGroups: Int

    private(set) var capacityRows: Int = 0
    private(set) var xBuf: any MTLBuffer
    private(set) var normBuf: any MTLBuffer
    private(set) var qkvBuf: any MTLBuffer
    private(set) var qBuf: any MTLBuffer
    private(set) var kBuf: any MTLBuffer
    private(set) var vBuf: any MTLBuffer
    private(set) var attnBuf: any MTLBuffer
    private(set) var projBuf: any MTLBuffer
    private(set) var gateUpBuf: any MTLBuffer
    private(set) var ffnBuf: any MTLBuffer
    let partialValsBuf: any MTLBuffer
    let partialIdsBuf: any MTLBuffer
    let finalValBuf: any MTLBuffer
    let finalIdBuf: any MTLBuffer
    let splitKOutBuf: any MTLBuffer
    let splitKStatsBuf: any MTLBuffer
    private var logitsBuf: (any MTLBuffer)?
    private var logitsVocabCapacity: Int = 0
    private(set) var partialRowsCapacity: Int = 1
    private(set) var batchPartialValsBuf: any MTLBuffer
    private(set) var batchPartialIdsBuf: any MTLBuffer
    private(set) var batchOutIdsBuf: any MTLBuffer
    let curTokenBuf: any MTLBuffer
    let generatedCountBuf: any MTLBuffer
    let stoppedFlagBuf: any MTLBuffer
    private(set) var autonomousOutTokensBuf: any MTLBuffer
    private(set) var autonomousStepsCapacity: Int = 64
    /// Tracks the most recently submitted command buffer referencing this scratch
    /// so even after an aborted/cancelled task, the next write waits if still running.
    var lastSubmittedCommand: (any MTLCommandBuffer)?

    func ensureLogitsBuffer(vocabSize: Int) throws -> any MTLBuffer {
        if let existing = logitsBuf, logitsVocabCapacity >= vocabSize {
            return existing
        }
        waitIfInFlight()
        let bytes = max(16, try product([vocabSize, 2]))
        guard let buf = metal.device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw AdmissionFailure.insufficientMemory
        }
        logitsBuf = buf
        logitsVocabCapacity = vocabSize
        return buf
    }

    func ensureAutonomousCapacity(steps: Int) throws {
        guard steps > autonomousStepsCapacity else { return }
        waitIfInFlight()
        let bytes = max(16, try product([steps, 4]))
        guard let buf = metal.device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw AdmissionFailure.insufficientMemory
        }
        autonomousOutTokensBuf = buf
        autonomousStepsCapacity = steps
    }

    func ensureBatchArgmaxCapacity(rows: Int) throws {
        guard rows > partialRowsCapacity else { return }
        waitIfInFlight()
        let partialBytes = max(16, try product([rows, argmaxGroups, 4]))
        let idsBytes = max(16, try product([rows, 4]))
        guard let pv = metal.device.makeBuffer(length: partialBytes, options: .storageModeShared),
            let pi = metal.device.makeBuffer(length: partialBytes, options: .storageModeShared),
            let oi = metal.device.makeBuffer(length: idsBytes, options: .storageModeShared)
        else { throw AdmissionFailure.insufficientMemory }
        batchPartialValsBuf = pv
        batchPartialIdsBuf = pi
        batchOutIdsBuf = oi
        partialRowsCapacity = rows
    }

    init(
        metal: MetalExecutor, width: Int, attention: Attention,
        intermediateWidth: Int, argmaxGroups: Int, initialRows: Int = 1
    ) throws {
        self.metal = metal
        self.width = width
        self.queryWidth = attention.queryWidth
        self.kvWidth = attention.kvWidth
        self.intermediateWidth = intermediateWidth
        self.heads = attention.heads
        self.headDim = attention.width
        self.argmaxGroups = max(1, argmaxGroups)

        func makeBuf(_ bytes: Int) throws -> any MTLBuffer {
            guard let b = metal.device.makeBuffer(length: max(16, bytes), options: .storageModeShared) else {
                throw AdmissionFailure.insufficientMemory
            }
            return b
        }
        let rows = max(1, initialRows)
        self.capacityRows = rows
        self.xBuf = try makeBuf(try product([rows, width, 2]))
        self.normBuf = try makeBuf(try product([rows, width, 2]))
        self.qkvBuf = try makeBuf(try product([rows, attention.queryWidth + 2 * attention.kvWidth, 2]))
        self.qBuf = try makeBuf(try product([rows, attention.queryWidth, 2]))
        self.kBuf = try makeBuf(try product([rows, attention.kvWidth, 2]))
        self.vBuf = try makeBuf(try product([rows, attention.kvWidth, 2]))
        self.attnBuf = try makeBuf(try product([rows, attention.queryWidth, 2]))
        self.projBuf = try makeBuf(try product([rows, width, 2]))
        self.gateUpBuf = try makeBuf(try product([rows, 2 * intermediateWidth, 2]))
        self.ffnBuf = try makeBuf(try product([rows, intermediateWidth, 2]))

        self.partialValsBuf = try makeBuf(self.argmaxGroups * 4)
        self.partialIdsBuf = try makeBuf(self.argmaxGroups * 4)
        self.batchPartialValsBuf = self.partialValsBuf
        self.batchPartialIdsBuf = self.partialIdsBuf
        self.batchOutIdsBuf = try makeBuf(64 * 4)
        self.finalValBuf = try makeBuf(4)
        self.finalIdBuf = try makeBuf(4)
        self.curTokenBuf = try makeBuf(4)
        self.generatedCountBuf = try makeBuf(4)
        self.stoppedFlagBuf = try makeBuf(4)
        self.autonomousOutTokensBuf = try makeBuf(64 * 4)
        self.splitKOutBuf = try makeBuf(try product([attention.heads, 32, attention.width, 4]))
        self.splitKStatsBuf = try makeBuf(try product([attention.heads, 32, 2, 4]))
    }

    func waitIfInFlight() {
        if let prev = lastSubmittedCommand, prev.status != .completed && prev.status != .error {
            prev.waitUntilCompleted()
        }
        lastSubmittedCommand = nil
    }

    func ensureCapacity(rows: Int) throws {
        guard rows > capacityRows else { return }
        waitIfInFlight()
        func makeBuf(_ bytes: Int) throws -> any MTLBuffer {
            guard let b = metal.device.makeBuffer(length: max(16, bytes), options: .storageModeShared) else {
                throw AdmissionFailure.insufficientMemory
            }
            return b
        }
        self.xBuf = try makeBuf(try product([rows, width, 2]))
        self.normBuf = try makeBuf(try product([rows, width, 2]))
        self.qkvBuf = try makeBuf(try product([rows, queryWidth + 2 * kvWidth, 2]))
        self.qBuf = try makeBuf(try product([rows, queryWidth, 2]))
        self.kBuf = try makeBuf(try product([rows, kvWidth, 2]))
        self.vBuf = try makeBuf(try product([rows, kvWidth, 2]))
        self.attnBuf = try makeBuf(try product([rows, queryWidth, 2]))
        self.projBuf = try makeBuf(try product([rows, width, 2]))
        self.gateUpBuf = try makeBuf(try product([rows, 2 * intermediateWidth, 2]))
        self.ffnBuf = try makeBuf(try product([rows, intermediateWidth, 2]))
        self.capacityRows = rows
    }
}

/// GPU-resident KV cache and fused Transformer execution kernels for
/// `CompactDenseDecoder`. Encodes ALL transformer layers plus final RMSNorm and
/// `lm_head` argmax onto ONE SINGLE `MTLComputeCommandEncoder` inside ONE SINGLE
/// `MTLCommandBuffer` per step, with zero per-token buffer allocations.
final class CompactGPUKernels: Sendable {
    let rmsNorm: any MTLComputePipelineState
    let embedRMSNorm: any MTLComputePipelineState
    let batchedEmbedRMSNorm: any MTLComputePipelineState
    let biasHeadNormRope: any MTLComputePipelineState
    let qkvRope: any MTLComputePipelineState
    let batchedQKVRope: any MTLComputePipelineState
    let splitQKV: any MTLComputePipelineState
    let kvAppendF16: any MTLComputePipelineState
    let kvAppendI8: any MTLComputePipelineState
    let attentionF16: any MTLComputePipelineState
    let batchedAttentionAppendF16: any MTLComputePipelineState
    let flashPrefillF16: any MTLComputePipelineState
    let attentionI8: any MTLComputePipelineState
    let attentionSplitKF16: any MTLComputePipelineState
    let attentionSplitKI8: any MTLComputePipelineState
    let attentionMerge: any MTLComputePipelineState
    let biasResidual: any MTLComputePipelineState
    let biasResidualRMSNorm: any MTLComputePipelineState
    let swiGLU: any MTLComputePipelineState
    let swiGLUConcat: any MTLComputePipelineState
    let dummyScalar: MetalAllocation

    /// Lowered Split-K threshold (128 tokens, 64-token chunks) so Apple Silicon
    /// GPUs saturate all cores even on short-to-medium mobile chat contexts.
    static let splitKThreshold = 128
    static let splitKChunk = 64

    init(_ metal: MetalExecutor) throws {
        let cache = metal.binaryCache
        rmsNorm = try cache.pipeline(function: "compact_rmsnorm_f16", source: Self.source, mathMode: .safe)
        embedRMSNorm = try cache.pipeline(
            function: "compact_embed_rmsnorm_f16", source: Self.source, mathMode: .safe)
        batchedEmbedRMSNorm = try cache.pipeline(
            function: "compact_batched_embed_rmsnorm_f16", source: Self.source, mathMode: .safe)
        biasHeadNormRope = try cache.pipeline(
            function: "compact_bias_headnorm_rope_f16", source: Self.source, mathMode: .safe)
        qkvRope = try cache.pipeline(
            function: "compact_qkv_rope_f16", source: Self.source, mathMode: .safe)
        batchedQKVRope = try cache.pipeline(
            function: "compact_batched_qkv_rope_f16", source: Self.source, mathMode: .safe)
        splitQKV = try cache.pipeline(function: "compact_split_qkv_f16", source: Self.source, mathMode: .relaxed)
        kvAppendF16 = try cache.pipeline(function: "compact_kv_append_f16", source: Self.source, mathMode: .relaxed)
        kvAppendI8 = try cache.pipeline(function: "compact_kv_append_i8", source: Self.source, mathMode: .safe)
        attentionF16 = try cache.pipeline(function: "compact_causal_attention_f16", source: Self.source, mathMode: .safe)
        batchedAttentionAppendF16 = try cache.pipeline(
            function: "compact_batched_attention_append_f16", source: Self.source, mathMode: .safe)
        flashPrefillF16 = try cache.pipeline(
            function: "compact_flash_prefill_f16", source: Self.source, mathMode: .safe)
        attentionI8 = try cache.pipeline(function: "compact_causal_attention_i8", source: Self.source, mathMode: .safe)
        attentionSplitKF16 = try cache.pipeline(
            function: "compact_causal_attention_splitk_f16", source: Self.source, mathMode: .safe)
        attentionSplitKI8 = try cache.pipeline(
            function: "compact_causal_attention_splitk_i8", source: Self.source, mathMode: .safe)
        attentionMerge = try cache.pipeline(
            function: "compact_causal_attention_merge_f16", source: Self.source, mathMode: .safe)
        biasResidual = try cache.pipeline(function: "compact_bias_residual_f16", source: Self.source, mathMode: .relaxed)
        biasResidualRMSNorm = try cache.pipeline(
            function: "compact_bias_residual_rmsnorm_f16", source: Self.source, mathMode: .safe)
        swiGLU = try cache.pipeline(function: "compact_swiglu_f16", source: Self.source, mathMode: .safe)
        swiGLUConcat = try cache.pipeline(function: "compact_swiglu_concat_f16", source: Self.source, mathMode: .safe)
        let dummy = try metal.copy([Float(0)])
        dummyScalar = MetalAllocation(dummy)
        guard attentionF16.threadExecutionWidth == 32 && biasHeadNormRope.threadExecutionWidth == 32 else {
            throw AdmissionFailure.unavailable
        }
    }

    /// Fused on-GPU embedding lookup (from device `curTokenBuf`) + Layer-0 RMSNorm
    /// enabling multi-token GPU-autonomous decode with zero CPU↔GPU round-trips.
    func encodeEmbedAndRMSNorm(
        on encoder: any MTLComputeCommandEncoder,
        embedding: any MTLBuffer,
        embeddingOffset: Int,
        dtypeCode: UInt32,
        curToken: any MTLBuffer,
        stoppedFlag: any MTLBuffer,
        gain: any MTLBuffer,
        xOut: any MTLBuffer,
        normOut: any MTLBuffer,
        width: Int,
        epsilon: Float
    ) throws {
        let simdWidth = max(1, embedRMSNorm.threadExecutionWidth)
        let maxTG = min(256, min(embedRMSNorm.maxTotalThreadsPerThreadgroup, simdWidth * 16))
        let desired = min(maxTG, max(simdWidth, ((width + simdWidth - 1) / simdWidth) * simdWidth))
        let tgWidth = max(simdWidth, (desired / simdWidth) * simdWidth)
        var params = SIMD4<UInt32>(
            UInt32(width), epsilon.bitPattern, UInt32(tgWidth / simdWidth), dtypeCode)
        encoder.setComputePipelineState(embedRMSNorm)
        encoder.setBuffer(embedding, offset: embeddingOffset, index: 0)
        encoder.setBuffer(curToken, offset: 0, index: 1)
        encoder.setBuffer(stoppedFlag, offset: 0, index: 2)
        encoder.setBuffer(gain, offset: 0, index: 3)
        encoder.setBuffer(xOut, offset: 0, index: 4)
        encoder.setBuffer(normOut, offset: 0, index: 5)
        encoder.setBytes(&params, length: 16, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
    }

    /// Batched on-GPU embedding lookup + Layer-0 RMSNorm for autonomous multi-step
    /// `CompactBatchSession` decode (`B` token IDs read from `tokensBuf + tokensOffset`).
    func encodeBatchedEmbedAndRMSNorm(
        on encoder: any MTLComputeCommandEncoder,
        embedding: any MTLBuffer,
        embeddingOffset: Int,
        dtypeCode: UInt32,
        tokens: any MTLBuffer,
        tokensOffset: Int,
        gain: any MTLBuffer,
        xOut: any MTLBuffer,
        normOut: any MTLBuffer,
        batch: Int,
        width: Int,
        epsilon: Float
    ) {
        let simdWidth = max(1, batchedEmbedRMSNorm.threadExecutionWidth)
        let maxTG = min(256, min(batchedEmbedRMSNorm.maxTotalThreadsPerThreadgroup, simdWidth * 16))
        let desired = min(maxTG, max(simdWidth, ((width + simdWidth - 1) / simdWidth) * simdWidth))
        let tgWidth = max(simdWidth, (desired / simdWidth) * simdWidth)
        var params = SIMD4<UInt32>(
            UInt32(width), epsilon.bitPattern, UInt32(tgWidth / simdWidth), dtypeCode)
        encoder.setComputePipelineState(batchedEmbedRMSNorm)
        encoder.setBuffer(embedding, offset: embeddingOffset, index: 0)
        encoder.setBuffer(tokens, offset: tokensOffset, index: 1)
        encoder.setBuffer(gain, offset: 0, index: 2)
        encoder.setBuffer(xOut, offset: 0, index: 3)
        encoder.setBuffer(normOut, offset: 0, index: 4)
        encoder.setBytes(&params, length: 16, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: batch, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
    }

    /// Batched multi-sequence Q/K/V Bias + Head-RMSNorm + per-sequence RoPE on
    /// `[batch, qWidth + 2 * kvWidth]` fused QKV output for `CompactBatchSession`.
    func encodeBatchedQKVRope(
        on encoder: any MTLComputeCommandEncoder,
        qkv: any MTLBuffer,
        positions: any MTLBuffer,
        qBias: (any MTLBuffer)?,
        kBias: (any MTLBuffer)?,
        vBias: (any MTLBuffer)?,
        qNorm: (any MTLBuffer)?,
        kNorm: (any MTLBuffer)?,
        batch: Int,
        attention: Attention,
        theta: Float,
        epsilon: Float,
        posOffset: Int = 0
    ) throws {
        var flags: UInt32 = 0
        if qBias != nil { flags |= 1 }
        if qNorm != nil { flags |= 2 }
        if kBias != nil { flags |= 4 }
        if kNorm != nil { flags |= 8 }
        if vBias != nil { flags |= 16 }
        let groupsPerSeq = attention.heads + attention.kvHeads + (vBias != nil ? attention.kvHeads : 0)
        var params: [UInt32] = [
            UInt32(attention.heads), UInt32(attention.kvHeads), UInt32(attention.width),
            UInt32(batch), theta.bitPattern, epsilon.bitPattern, flags, UInt32(posOffset),
        ]
        encoder.setComputePipelineState(batchedQKVRope)
        encoder.setBuffer(qkv, offset: 0, index: 0)
        encoder.setBuffer(positions, offset: 0, index: 1)
        encoder.setBuffer(qBias ?? dummyScalar.buffer, offset: 0, index: 2)
        encoder.setBuffer(kBias ?? dummyScalar.buffer, offset: 0, index: 3)
        encoder.setBuffer(vBias ?? dummyScalar.buffer, offset: 0, index: 4)
        encoder.setBuffer(qNorm ?? dummyScalar.buffer, offset: 0, index: 5)
        encoder.setBuffer(kNorm ?? dummyScalar.buffer, offset: 0, index: 6)
        encoder.setBytes(&params, length: params.count * 4, index: 7)
        encoder.dispatchThreadgroups(
            MTLSize(width: groupsPerSeq, height: batch, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Batched multi-sequence FP16 attention + fused KV append for `CompactBatchSession`,
    /// where each sequence `b` reads from `[b * span ..< (b+1) * span]` using its own
    /// live cursor `positions[b] + posOffset` while sharing one weight read across all `B` sequences.
    func encodeBatchedAttentionAndAppend(
        on encoder: any MTLComputeCommandEncoder,
        qkv: any MTLBuffer,
        positions: any MTLBuffer,
        kCache: any MTLBuffer,
        vCache: any MTLBuffer,
        out: any MTLBuffer,
        batch: Int,
        span: Int,
        attention: Attention,
        posOffset: Int = 0
    ) {
        var params: [UInt32] = [
            UInt32(attention.heads), UInt32(attention.kvHeads), UInt32(attention.width),
            UInt32(span), UInt32(batch), UInt32(posOffset), 0, 0,
        ]
        encoder.setComputePipelineState(batchedAttentionAppendF16)
        encoder.setBuffer(qkv, offset: 0, index: 0)
        encoder.setBuffer(positions, offset: 0, index: 1)
        encoder.setBuffer(kCache, offset: 0, index: 2)
        encoder.setBuffer(vCache, offset: 0, index: 3)
        encoder.setBuffer(out, offset: 0, index: 4)
        encoder.setBytes(&params, length: params.count * 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: attention.heads, height: batch, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    func encodeRMSNorm(
        on encoder: any MTLComputeCommandEncoder,
        input: any MTLBuffer,
        inputOffset: Int = 0,
        gain: any MTLBuffer,
        output: any MTLBuffer,
        outputOffset: Int = 0,
        rows: Int,
        width: Int,
        epsilon: Float
    ) throws {
        try require(rows > 0 && width > 0, "invalid GPU RMSNorm shape")
        let simdWidth = max(1, rmsNorm.threadExecutionWidth)
        let maxTG = min(256, min(rmsNorm.maxTotalThreadsPerThreadgroup, simdWidth * 16))
        let desired = min(maxTG, max(simdWidth, ((width + simdWidth - 1) / simdWidth) * simdWidth))
        let tgWidth = max(simdWidth, (desired / simdWidth) * simdWidth)
        var params = SIMD4<UInt32>(UInt32(rows), UInt32(width), epsilon.bitPattern, UInt32(tgWidth / simdWidth))
        encoder.setComputePipelineState(rmsNorm)
        encoder.setBuffer(input, offset: inputOffset, index: 0)
        encoder.setBuffer(gain, offset: 0, index: 1)
        encoder.setBuffer(output, offset: outputOffset, index: 2)
        encoder.setBytes(&params, length: 16, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
    }

    func encodeSplitQKV(
        on encoder: any MTLComputeCommandEncoder,
        qkv: any MTLBuffer,
        q: any MTLBuffer,
        k: any MTLBuffer,
        v: any MTLBuffer,
        rows: Int,
        qWidth: Int,
        kvWidth: Int
    ) {
        let totalWidth = qWidth + 2 * kvWidth
        var params = SIMD4<UInt32>(UInt32(rows), UInt32(qWidth), UInt32(kvWidth), UInt32(totalWidth))
        encoder.setComputePipelineState(splitQKV)
        encoder.setBuffer(qkv, offset: 0, index: 0)
        encoder.setBuffer(q, offset: 0, index: 1)
        encoder.setBuffer(k, offset: 0, index: 2)
        encoder.setBuffer(v, offset: 0, index: 3)
        encoder.setBytes(&params, length: 16, index: 4)
        let total = rows * totalWidth
        let tg = min(128, splitQKV.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(
            MTLSize(width: total, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    func encodeBiasHeadNormRope(
        on encoder: any MTLComputeCommandEncoder,
        buffer: any MTLBuffer,
        bufferOffset: Int = 0,
        bias: (any MTLBuffer)?,
        headGain: (any MTLBuffer)?,
        rows: Int,
        heads: Int,
        headDim: Int,
        start: Int,
        theta: Float,
        epsilon: Float,
        applyRope: Bool
    ) throws {
        if bias == nil && headGain == nil && !applyRope { return }
        try require(
            rows > 0 && heads > 0 && headDim > 0 && headDim <= 256 && headDim.isMultiple(of: 2),
            "invalid GPU headNorm/RoPE dimensions")
        var flags: UInt32 = 0
        if bias != nil { flags |= 1 }
        if headGain != nil { flags |= 2 }
        if applyRope { flags |= 4 }
        var params: [UInt32] = [
            UInt32(rows), UInt32(heads), UInt32(headDim), UInt32(start),
            theta.bitPattern, epsilon.bitPattern, flags, 0,
        ]
        encoder.setComputePipelineState(biasHeadNormRope)
        encoder.setBuffer(buffer, offset: bufferOffset, index: 0)
        encoder.setBuffer(bias ?? dummyScalar.buffer, offset: 0, index: 1)
        encoder.setBuffer(headGain ?? dummyScalar.buffer, offset: 0, index: 2)
        encoder.setBytes(&params, length: params.count * 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows * heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Fused single-dispatch Q/K/V Bias + Head-RMSNorm + RoPE for single-token
    /// decode on contiguous `[Q, K, V]` fused projection output.
    func encodeFusedQKVRope(
        on encoder: any MTLComputeCommandEncoder,
        qkv: any MTLBuffer,
        qBias: (any MTLBuffer)?,
        kBias: (any MTLBuffer)?,
        vBias: (any MTLBuffer)?,
        qNorm: (any MTLBuffer)?,
        kNorm: (any MTLBuffer)?,
        attention: Attention,
        start: Int,
        theta: Float,
        epsilon: Float
    ) throws {
        try require(
            attention.width > 0 && attention.width <= 256 && attention.width.isMultiple(of: 2),
            "invalid fused QKV RoPE headDim")
        var flags: UInt32 = 0
        if qBias != nil { flags |= 1 }
        if qNorm != nil { flags |= 2 }
        if kBias != nil { flags |= 4 }
        if kNorm != nil { flags |= 8 }
        if vBias != nil { flags |= 16 }
        let groups = attention.heads + attention.kvHeads + (vBias != nil ? attention.kvHeads : 0)
        var params: [UInt32] = [
            UInt32(attention.heads), UInt32(attention.kvHeads), UInt32(attention.width),
            UInt32(start), theta.bitPattern, epsilon.bitPattern, flags, 0,
        ]
        encoder.setComputePipelineState(qkvRope)
        encoder.setBuffer(qkv, offset: 0, index: 0)
        encoder.setBuffer(qBias ?? dummyScalar.buffer, offset: 0, index: 1)
        encoder.setBuffer(kBias ?? dummyScalar.buffer, offset: 0, index: 2)
        encoder.setBuffer(vBias ?? dummyScalar.buffer, offset: 0, index: 3)
        encoder.setBuffer(qNorm ?? dummyScalar.buffer, offset: 0, index: 4)
        encoder.setBuffer(kNorm ?? dummyScalar.buffer, offset: 0, index: 5)
        encoder.setBytes(&params, length: params.count * 4, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Encodes causal attention (or parallel Split-K FlashDecoding when
    /// `visibleHistory >= splitKThreshold`, or shared-memory tiled FlashPrefill
    /// for multi-row FP16 prefill) + KV append onto an ALREADY-OPEN compute encoder.
    /// For single-token FP16 decode (`rows == 1`), KV append is fused directly into
    /// the attention/merge kernel, saving 1 full GPU dispatch barrier per layer!
    func encodeAttentionAndAppend(
        on encoder: any MTLComputeCommandEncoder,
        q: any MTLBuffer,
        qOffset: Int = 0,
        k: any MTLBuffer,
        kOffset: Int = 0,
        v: any MTLBuffer,
        vOffset: Int = 0,
        out: any MTLBuffer,
        layerKV: CompactGPUKVLayer,
        attention: Attention,
        start: Int,
        rows: Int,
        splitKOut: any MTLBuffer,
        splitKStats: any MTLBuffer,
        preferExactRowParity: Bool = false
    ) throws {
        let span = layerKV.span
        try require(
            rows > 0 && start >= 0 && attention.width <= 256
                && span > 0 && rows <= span,
            "invalid GPU attention parameters")
        let visibleHistory = min(start + 1, span)
        let useSplitK = !preferExactRowParity && rows == 1 && visibleHistory >= Self.splitKThreshold
        let isInt8 = layerKV.precision == .int8
        var fusedAppendDone = false

        if useSplitK {
            let splits = min(
                visibleHistory,
                min(32, max(2, (visibleHistory + Self.splitKChunk - 1) / Self.splitKChunk)))
            var params: [UInt32] = [
                UInt32(attention.heads), UInt32(attention.kvHeads), UInt32(attention.width),
                UInt32(span), UInt32(start), UInt32(rows), UInt32(splits), isInt8 ? 0 : 1,
            ]
            encoder.setComputePipelineState(isInt8 ? attentionSplitKI8 : attentionSplitKF16)
            encoder.setBuffer(q, offset: qOffset, index: 0)
            encoder.setBuffer(k, offset: kOffset, index: 1)
            encoder.setBuffer(v, offset: vOffset, index: 2)
            encoder.setBuffer(layerKV.keysBuffer, offset: 0, index: 3)
            encoder.setBuffer(layerKV.valuesBuffer, offset: 0, index: 4)
            encoder.setBuffer(layerKV.keyScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 5)
            encoder.setBuffer(layerKV.valueScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 6)
            encoder.setBuffer(splitKOut, offset: 0, index: 7)
            encoder.setBuffer(splitKStats, offset: 0, index: 8)
            encoder.setBytes(&params, length: params.count * 4, index: 9)
            encoder.dispatchThreadgroups(
                MTLSize(width: attention.heads * splits, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            encoder.setComputePipelineState(attentionMerge)
            encoder.setBuffer(splitKOut, offset: 0, index: 0)
            encoder.setBuffer(splitKStats, offset: 0, index: 1)
            encoder.setBuffer(out, offset: 0, index: 2)
            encoder.setBuffer(k, offset: kOffset, index: 3)
            encoder.setBuffer(v, offset: vOffset, index: 4)
            encoder.setBuffer(layerKV.keysBuffer, offset: 0, index: 5)
            encoder.setBuffer(layerKV.valuesBuffer, offset: 0, index: 6)
            encoder.setBytes(&params, length: params.count * 4, index: 7)
            encoder.dispatchThreadgroups(
                MTLSize(width: attention.heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            if !isInt8 { fusedAppendDone = true }
        } else if !preferExactRowParity && !isInt8 && rows >= 16 && attention.width <= 64 && attention.width.isMultiple(of: 4)
            && flashPrefillF16.maxTotalThreadsPerThreadgroup >= 128
        {
            var params: [UInt32] = [
                UInt32(attention.heads), UInt32(attention.kvHeads), UInt32(attention.width),
                UInt32(span), UInt32(start), UInt32(rows), 0, 0,
            ]
            encoder.setComputePipelineState(flashPrefillF16)
            encoder.setBuffer(q, offset: qOffset, index: 0)
            encoder.setBuffer(k, offset: kOffset, index: 1)
            encoder.setBuffer(v, offset: vOffset, index: 2)
            encoder.setBuffer(layerKV.keysBuffer, offset: 0, index: 3)
            encoder.setBuffer(layerKV.valuesBuffer, offset: 0, index: 4)
            encoder.setBuffer(out, offset: 0, index: 5)
            encoder.setBytes(&params, length: params.count * 4, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: attention.heads, height: (rows + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            let fuseSingleF16 = !isInt8 && rows == 1
            let preAppendInt8 = isInt8 && preferExactRowParity && layerKV.window == nil && (start + rows <= span)
            if preAppendInt8 {
                var appendParams: [UInt32] = [
                    UInt32(attention.kvHeads), UInt32(attention.width), UInt32(span), UInt32(start), UInt32(rows), 0,
                ]
                encoder.setComputePipelineState(kvAppendI8)
                encoder.setBuffer(k, offset: kOffset, index: 0)
                encoder.setBuffer(v, offset: vOffset, index: 1)
                encoder.setBuffer(layerKV.keysBuffer, offset: 0, index: 2)
                encoder.setBuffer(layerKV.valuesBuffer, offset: 0, index: 3)
                encoder.setBuffer(layerKV.keyScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 4)
                encoder.setBuffer(layerKV.valueScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 5)
                encoder.setBytes(&appendParams, length: appendParams.count * 4, index: 6)
                encoder.dispatchThreadgroups(
                    MTLSize(width: rows * attention.kvHeads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                fusedAppendDone = true
            }
            var params: [UInt32] = [
                UInt32(attention.heads), UInt32(attention.kvHeads), UInt32(attention.width),
                UInt32(span), UInt32(start), UInt32(rows), 0, (fuseSingleF16 || preAppendInt8) ? 1 : 0,
            ]
            encoder.setComputePipelineState(isInt8 ? attentionI8 : attentionF16)
            encoder.setBuffer(q, offset: qOffset, index: 0)
            encoder.setBuffer(k, offset: kOffset, index: 1)
            encoder.setBuffer(v, offset: vOffset, index: 2)
            encoder.setBuffer(layerKV.keysBuffer, offset: 0, index: 3)
            encoder.setBuffer(layerKV.valuesBuffer, offset: 0, index: 4)
            encoder.setBuffer(layerKV.keyScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 5)
            encoder.setBuffer(layerKV.valueScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 6)
            encoder.setBuffer(out, offset: 0, index: 7)
            encoder.setBytes(&params, length: params.count * 4, index: 8)
            encoder.dispatchThreadgroups(
                MTLSize(width: rows * attention.heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            if fuseSingleF16 { fusedAppendDone = true }
        }

        if fusedAppendDone { return }

        // Append newly computed K/V rows into device KV storage AFTER attention reads history.
        var appendParams: [UInt32] = [
            UInt32(attention.kvHeads), UInt32(attention.width), UInt32(span), UInt32(start), UInt32(rows), 0,
        ]
        if isInt8 {
            encoder.setComputePipelineState(kvAppendI8)
            encoder.setBuffer(k, offset: kOffset, index: 0)
            encoder.setBuffer(v, offset: vOffset, index: 1)
            encoder.setBuffer(layerKV.keysBuffer, offset: 0, index: 2)
            encoder.setBuffer(layerKV.valuesBuffer, offset: 0, index: 3)
            encoder.setBuffer(layerKV.keyScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 4)
            encoder.setBuffer(layerKV.valueScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 5)
            encoder.setBytes(&appendParams, length: appendParams.count * 4, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: rows * attention.kvHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            let count = rows * attention.kvWidth
            encoder.setComputePipelineState(kvAppendF16)
            encoder.setBuffer(k, offset: kOffset, index: 0)
            encoder.setBuffer(v, offset: vOffset, index: 1)
            encoder.setBuffer(layerKV.keysBuffer, offset: 0, index: 2)
            encoder.setBuffer(layerKV.valuesBuffer, offset: 0, index: 3)
            encoder.setBytes(&appendParams, length: appendParams.count * 4, index: 4)
            let tg = min(128, kvAppendF16.maxTotalThreadsPerThreadgroup)
            encoder.dispatchThreads(
                MTLSize(width: count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        }
    }

    /// Convenience command-buffer overload used by standalone microbenchmarks/tests.
    func encodeAttentionAndAppend(
        on command: any MTLCommandBuffer,
        metal: MetalExecutor,
        q: any MTLBuffer,
        k: any MTLBuffer,
        v: any MTLBuffer,
        out: any MTLBuffer,
        layerKV: CompactGPUKVLayer,
        attention: Attention,
        start: Int,
        rows: Int,
        inFlight: inout [PooledMetalBuffer]
    ) throws {
        let splitOut = try metal.acquirePooledBuffer(bytes: try product([attention.heads, 32, attention.width, 4]))
        let splitStats = try metal.acquirePooledBuffer(bytes: try product([attention.heads, 32, 2, 4]))
        inFlight.append(splitOut)
        inFlight.append(splitStats)
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no GPU attention encoder")
        }
        defer { encoder.endEncoding() }
        try encodeAttentionAndAppend(
            on: encoder, q: q, k: k, v: v, out: out, layerKV: layerKV,
            attention: attention, start: start, rows: rows,
            splitKOut: splitOut.buffer, splitKStats: splitStats.buffer)
    }

    /// Fused `residual += delta + bias` followed immediately by `normOut = RMSNorm(residual, gain)`
    /// in ONE single GPU dispatch (halves residual bandwidth and eliminates 2 dispatches per layer).
    func encodeBiasResidualRMSNorm(
        on encoder: any MTLComputeCommandEncoder,
        residual: any MTLBuffer,
        delta: any MTLBuffer,
        bias: (any MTLBuffer)?,
        gain: any MTLBuffer,
        normOut: any MTLBuffer,
        rows: Int,
        width: Int,
        epsilon: Float
    ) throws {
        try require(rows > 0 && width > 0, "invalid fused residual RMSNorm shape")
        let simdWidth = max(1, biasResidualRMSNorm.threadExecutionWidth)
        let maxTG = min(256, min(biasResidualRMSNorm.maxTotalThreadsPerThreadgroup, simdWidth * 16))
        let desired = min(maxTG, max(simdWidth, ((width + simdWidth - 1) / simdWidth) * simdWidth))
        let tgWidth = max(simdWidth, (desired / simdWidth) * simdWidth)
        let flagsAndSG = UInt32(tgWidth / simdWidth) | (bias != nil ? 0x8000_0000 : 0)
        var params = SIMD4<UInt32>(UInt32(rows), UInt32(width), epsilon.bitPattern, flagsAndSG)
        encoder.setComputePipelineState(biasResidualRMSNorm)
        encoder.setBuffer(residual, offset: 0, index: 0)
        encoder.setBuffer(delta, offset: 0, index: 1)
        encoder.setBuffer(bias ?? dummyScalar.buffer, offset: 0, index: 2)
        encoder.setBuffer(gain, offset: 0, index: 3)
        encoder.setBuffer(normOut, offset: 0, index: 4)
        encoder.setBytes(&params, length: 16, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
    }

    func encodeBiasResidual(
        on encoder: any MTLComputeCommandEncoder,
        residual: any MTLBuffer,
        delta: any MTLBuffer,
        bias: (any MTLBuffer)?,
        rows: Int,
        width: Int
    ) {
        var params = SIMD4<UInt32>(UInt32(rows), UInt32(width), bias == nil ? 0 : 1, 0)
        encoder.setComputePipelineState(biasResidual)
        encoder.setBuffer(residual, offset: 0, index: 0)
        encoder.setBuffer(delta, offset: 0, index: 1)
        encoder.setBuffer(bias ?? dummyScalar.buffer, offset: 0, index: 2)
        encoder.setBytes(&params, length: 16, index: 3)
        let total = rows * width
        let tg = min(128, biasResidual.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(
            MTLSize(width: total, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    func encodeSwiGLU(
        on encoder: any MTLComputeCommandEncoder,
        gate: any MTLBuffer,
        gateOffset: Int = 0,
        up: any MTLBuffer,
        upOffset: Int = 0,
        gateBias: (any MTLBuffer)?,
        upBias: (any MTLBuffer)?,
        output: any MTLBuffer,
        rows: Int,
        width: Int
    ) {
        var params = SIMD4<UInt32>(
            UInt32(rows), UInt32(width), gateBias == nil ? 0 : 1, upBias == nil ? 0 : 1)
        encoder.setComputePipelineState(swiGLU)
        encoder.setBuffer(gate, offset: gateOffset, index: 0)
        encoder.setBuffer(up, offset: upOffset, index: 1)
        encoder.setBuffer(gateBias ?? dummyScalar.buffer, offset: 0, index: 2)
        encoder.setBuffer(upBias ?? dummyScalar.buffer, offset: 0, index: 3)
        encoder.setBuffer(output, offset: 0, index: 4)
        encoder.setBytes(&params, length: 16, index: 5)
        let total = rows * width
        let tg = min(128, swiGLU.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(
            MTLSize(width: total, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    /// Reads fused `[rows, 2 * width]` Gate+Up buffer and computes `silu(gate + gBias) * (up + uBias)`.
    func encodeSwiGLUConcat(
        on encoder: any MTLComputeCommandEncoder,
        gateUp: any MTLBuffer,
        gateBias: (any MTLBuffer)?,
        upBias: (any MTLBuffer)?,
        output: any MTLBuffer,
        rows: Int,
        width: Int
    ) {
        var params = SIMD4<UInt32>(
            UInt32(rows), UInt32(width), gateBias == nil ? 0 : 1, upBias == nil ? 0 : 1)
        encoder.setComputePipelineState(swiGLUConcat)
        encoder.setBuffer(gateUp, offset: 0, index: 0)
        encoder.setBuffer(gateBias ?? dummyScalar.buffer, offset: 0, index: 1)
        encoder.setBuffer(upBias ?? dummyScalar.buffer, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&params, length: 16, index: 4)
        let total = rows * width
        let tg = min(128, swiGLUConcat.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(
            MTLSize(width: total, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    // MARK: - Fused MSL Kernels

    private static let source = """
        #include <metal_stdlib>
        using namespace metal;

        // Fused on-GPU embedding lookup + Layer-0 RMSNorm for multi-token autonomous decode.
        // dtypeCode: 0 = FP16, 1 = BF16, 2 = FP32.
        kernel void compact_embed_rmsnorm_f16(
            device const uchar *embRaw [[buffer(0)]],
            device const uint *curToken [[buffer(1)]],
            device const uint *stoppedFlag [[buffer(2)]],
            device const float *gain [[buffer(3)]],
            device half *xOut [[buffer(4)]],
            device half *normOut [[buffer(5)]],
            constant uint4 &p [[buffer(6)]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            if (stoppedFlag[0] != 0u) return;
            uint width = p.x;
            float eps = as_type<float>(p.y);
            uint numSG = p.z;
            uint dtype = p.w;
            uint tok = curToken[0];

            threadgroup float sharedMax[16];
            threadgroup float sharedSum[16];
            threadgroup float tgScale;
            threadgroup float tgFactor;
            float localMax = 0.0f;
            if (dtype == 0u) {
                device const half *src = ((device const half *)embRaw) + tok * width;
                for (uint c = tid; c < width; c += tgSize) {
                    half h = src[c];
                    xOut[c] = h;
                    localMax = max(localMax, fabs(float(h)));
                }
            } else if (dtype == 1u) {
                device const ushort *src = ((device const ushort *)embRaw) + tok * width;
                for (uint c = tid; c < width; c += tgSize) {
                    float f = as_type<float>(uint(src[c]) << 16u);
                    half h = half(clamp(f, -65504.0f, 65504.0f));
                    xOut[c] = h;
                    localMax = max(localMax, fabs(float(h)));
                }
            } else {
                device const float *src = ((device const float *)embRaw) + tok * width;
                for (uint c = tid; c < width; c += tgSize) {
                    half h = half(clamp(src[c], -65504.0f, 65504.0f));
                    xOut[c] = h;
                    localMax = max(localMax, fabs(float(h)));
                }
            }
            float sgMax = simd_max(localMax);
            if (lane == 0u) sharedMax[simd_id] = sgMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float m = sharedMax[0];
                for (uint s = 1u; s < numSG; ++s) m = max(m, sharedMax[s]);
                tgScale = max(m, sqrt(eps));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float scale = tgScale;

            float localSum = 0.0f;
            for (uint c = tid; c < width; c += tgSize) {
                float v = float(xOut[c]) / scale;
                localSum = fma(v, v, localSum);
            }
            float sgSum = simd_sum(localSum);
            if (lane == 0u) sharedSum[simd_id] = sgSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < numSG; ++s) total += sharedSum[s];
                tgFactor = rsqrt(total / float(width) + eps / (scale * scale));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float factor = tgFactor;

            for (uint c = tid; c < width; c += tgSize) {
                float out = (float(xOut[c]) / scale) * factor * gain[c];
                normOut[c] = half(clamp(out, -65504.0f, 65504.0f));
            }
        }

        // Batched on-GPU embedding lookup + Layer-0 RMSNorm for multi-step autonomous
        // CompactBatchSession decode (1 threadgroup per batch lane).
        kernel void compact_batched_embed_rmsnorm_f16(
            device const uchar *embRaw [[buffer(0)]],
            device const uint *tokens [[buffer(1)]],
            device const float *gain [[buffer(2)]],
            device half *xOut [[buffer(3)]],
            device half *normOut [[buffer(4)]],
            constant uint4 &p [[buffer(5)]],
            uint row [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint width = p.x;
            float eps = as_type<float>(p.y);
            uint numSG = p.z;
            uint dtype = p.w;
            uint tok = tokens[row];
            uint base = row * width;

            threadgroup float sharedMax[16];
            threadgroup float sharedSum[16];
            threadgroup float tgScale;
            threadgroup float tgFactor;
            float localMax = 0.0f;
            if (dtype == 0u) {
                device const half *src = ((device const half *)embRaw) + tok * width;
                for (uint c = tid; c < width; c += tgSize) {
                    half h = src[c];
                    xOut[base + c] = h;
                    localMax = max(localMax, fabs(float(h)));
                }
            } else if (dtype == 1u) {
                device const ushort *src = ((device const ushort *)embRaw) + tok * width;
                for (uint c = tid; c < width; c += tgSize) {
                    float f = as_type<float>(uint(src[c]) << 16u);
                    half h = half(clamp(f, -65504.0f, 65504.0f));
                    xOut[base + c] = h;
                    localMax = max(localMax, fabs(float(h)));
                }
            } else {
                device const float *src = ((device const float *)embRaw) + tok * width;
                for (uint c = tid; c < width; c += tgSize) {
                    half h = half(clamp(src[c], -65504.0f, 65504.0f));
                    xOut[base + c] = h;
                    localMax = max(localMax, fabs(float(h)));
                }
            }
            float sgMax = simd_max(localMax);
            if (lane == 0u) sharedMax[simd_id] = sgMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float m = sharedMax[0];
                for (uint s = 1u; s < numSG; ++s) m = max(m, sharedMax[s]);
                tgScale = max(m, sqrt(eps));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float scale = tgScale;

            float localSum = 0.0f;
            for (uint c = tid; c < width; c += tgSize) {
                float v = float(xOut[base + c]) / scale;
                localSum = fma(v, v, localSum);
            }
            float sgSum = simd_sum(localSum);
            if (lane == 0u) sharedSum[simd_id] = sgSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < numSG; ++s) total += sharedSum[s];
                tgFactor = rsqrt(total / float(width) + eps / (scale * scale));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float factor = tgFactor;

            for (uint c = tid; c < width; c += tgSize) {
                float out = (float(xOut[base + c]) / scale) * factor * gain[c];
                normOut[base + c] = half(clamp(out, -65504.0f, 65504.0f));
            }
        }

        kernel void compact_rmsnorm_f16(
            device const half *x [[buffer(0)]],
            device const float *gain [[buffer(1)]],
            device half *y [[buffer(2)]],
            constant uint4 &p [[buffer(3)]],
            uint row [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint width = p.y;
            float eps = as_type<float>(p.z);
            uint numSG = p.w;
            uint base = row * width;

            threadgroup float sharedMax[16];
            threadgroup float sharedSum[16];
            threadgroup float tgScale;
            threadgroup float tgFactor;
            float localMax = 0.0f;
            for (uint c = tid; c < width; c += tgSize) {
                localMax = max(localMax, fabs(float(x[base + c])));
            }
            float sgMax = simd_max(localMax);
            if (lane == 0u) sharedMax[simd_id] = sgMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float m = sharedMax[0];
                for (uint s = 1u; s < numSG; ++s) m = max(m, sharedMax[s]);
                tgScale = max(m, sqrt(eps));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float scale = tgScale;

            float localSum = 0.0f;
            for (uint c = tid; c < width; c += tgSize) {
                float v = float(x[base + c]) / scale;
                localSum = fma(v, v, localSum);
            }
            float sgSum = simd_sum(localSum);
            if (lane == 0u) sharedSum[simd_id] = sgSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < numSG; ++s) total += sharedSum[s];
                tgFactor = rsqrt(total / float(width) + eps / (scale * scale));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float factor = tgFactor;

            for (uint c = tid; c < width; c += tgSize) {
                float out = (float(x[base + c]) / scale) * factor * gain[c];
                y[base + c] = half(clamp(out, -65504.0f, 65504.0f));
            }
        }

        kernel void compact_split_qkv_f16(
            device const half *qkv [[buffer(0)]],
            device half *q [[buffer(1)]],
            device half *k [[buffer(2)]],
            device half *v [[buffer(3)]],
            constant uint4 &p [[buffer(4)]],
            uint i [[thread_position_in_grid]])
        {
            uint rows = p.x, qW = p.y, kvW = p.z, totalW = p.w;
            if (i >= rows * totalW) return;
            uint r = i / totalW;
            uint c = i % totalW;
            half val = qkv[i];
            if (c < qW) {
                q[r * qW + c] = val;
            } else if (c < qW + kvW) {
                k[r * kvW + (c - qW)] = val;
            } else {
                v[r * kvW + (c - qW - kvW)] = val;
            }
        }

        kernel void compact_bias_headnorm_rope_f16(
            device half *buf [[buffer(0)]],
            device const float *bias [[buffer(1)]],
            device const float *headGain [[buffer(2)]],
            constant uint *p [[buffer(3)]],
            uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[1], d = p[2], start = p[3];
            float theta = as_type<float>(p[4]);
            float eps = as_type<float>(p[5]);
            uint flags = p[6];
            uint row = group / heads;
            uint head = group % heads;
            uint width = heads * d;
            uint base = row * width + head * d;

            float vals[8];
            float localMax = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint c = lane + k * 32u;
                if (c < d) {
                    float v = float(buf[base + c]);
                    if ((flags & 1u) != 0u) v += bias[head * d + c];
                    vals[k] = v;
                    localMax = max(localMax, fabs(v));
                } else {
                    vals[k] = 0.0f;
                }
            }

            if ((flags & 2u) != 0u) {
                float scale = max(simd_max(localMax), sqrt(eps));
                float localSum = 0.0f;
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) {
                        float s = vals[k] / scale;
                        localSum = fma(s, s, localSum);
                    }
                }
                float total = simd_sum(localSum);
                float factor = rsqrt(total / float(d) + eps / (scale * scale));
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) vals[k] = (vals[k] / scale) * factor * headGain[c];
                }
            }

            if ((flags & 4u) != 0u) {
                threadgroup float shared[256];
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) shared[c] = vals[k];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint halfD = d >> 1u;
                float pos = float(start + row);
                float log2Step = -log2(theta) / float(halfD);
                for (uint i = lane; i < halfD; i += 32u) {
                    float angle = pos * exp2(float(i) * log2Step);
                    float cs = cos(angle), sn = sin(angle);
                    float a = shared[i], b = shared[i + halfD];
                    buf[base + i] = half(clamp(a * cs - b * sn, -65504.0f, 65504.0f));
                    buf[base + i + halfD] = half(clamp(b * cs + a * sn, -65504.0f, 65504.0f));
                }
            } else {
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) buf[base + c] = half(clamp(vals[k], -65504.0f, 65504.0f));
                }
            }
        }

        kernel void compact_kv_append_f16(
            device const half *k [[buffer(0)]],
            device const half *v [[buffer(1)]],
            device half *kCache [[buffer(2)]],
            device half *vCache [[buffer(3)]],
            constant uint *p [[buffer(4)]],
            uint i [[thread_position_in_grid]])
        {
            uint kvWidth = p[0] * p[1];
            uint span = p[2], start = p[3];
            uint row = i / kvWidth;
            uint col = i % kvWidth;
            uint dest = ((start + row) % span) * kvWidth + col;
            kCache[dest] = k[i];
            vCache[dest] = v[i];
        }

        kernel void compact_kv_append_i8(
            device const half *k [[buffer(0)]],
            device const half *v [[buffer(1)]],
            device char *kCache [[buffer(2)]],
            device char *vCache [[buffer(3)]],
            device float *kScales [[buffer(4)]],
            device float *vScales [[buffer(5)]],
            constant uint *p [[buffer(6)]],
            uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint kvHeads = p[0], d = p[1], span = p[2], start = p[3];
            uint row = group / kvHeads;
            uint head = group % kvHeads;
            uint kvWidth = kvHeads * d;
            uint srcBase = row * kvWidth + head * d;
            uint slot = (start + row) % span;
            uint dstBase = slot * kvWidth + head * d;
            uint scaleIdx = slot * kvHeads + head;

            float kMax = 0.0f, vMax = 0.0f;
            for (uint c = lane; c < d; c += 32u) {
                kMax = max(kMax, fabs(float(k[srcBase + c])));
                vMax = max(vMax, fabs(float(v[srcBase + c])));
            }
            float ks = max(simd_max(kMax) / 127.0f, 1e-8f);
            float vs = max(simd_max(vMax) / 127.0f, 1e-8f);
            if (lane == 0u) {
                kScales[scaleIdx] = ks;
                vScales[scaleIdx] = vs;
            }
            for (uint c = lane; c < d; c += 32u) {
                kCache[dstBase + c] = char(clamp(rint(float(k[srcBase + c]) / ks), -127.0f, 127.0f));
                vCache[dstBase + c] = char(clamp(rint(float(v[srcBase + c]) / vs), -127.0f, 127.0f));
            }
        }

        // Fused single-dispatch Q/K/V Bias + Head-RMSNorm + RoPE on contiguous [Q, K, V] row.
        kernel void compact_qkv_rope_f16(
            device half *qkv [[buffer(0)]],
            device const float *qBias [[buffer(1)]],
            device const float *kBias [[buffer(2)]],
            device const float *vBias [[buffer(3)]],
            device const float *qNorm [[buffer(4)]],
            device const float *kNorm [[buffer(5)]],
            constant uint *p [[buffer(6)]],
            uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2], start = p[3];
            float theta = as_type<float>(p[4]);
            float eps = as_type<float>(p[5]);
            uint flags = p[6];

            bool isQ = group < heads;
            bool isK = !isQ && group < heads + kvHeads;
            uint head = isQ ? group : (isK ? (group - heads) : (group - heads - kvHeads));
            uint base = isQ ? (head * d)
                      : (isK ? (heads * d + head * d) : ((heads + kvHeads) * d + head * d));
            device const float *bias = isQ ? qBias : (isK ? kBias : vBias);
            device const float *headGain = isQ ? qNorm : kNorm;
            bool hasBias = isQ ? ((flags & 1u) != 0u) : (isK ? ((flags & 4u) != 0u) : ((flags & 16u) != 0u));
            bool hasNorm = isQ ? ((flags & 2u) != 0u) : (isK ? ((flags & 8u) != 0u) : false);
            bool doRope = isQ || isK;

            float vals[8];
            float localMax = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint c = lane + k * 32u;
                if (c < d) {
                    float v = float(qkv[base + c]);
                    if (hasBias) v += bias[head * d + c];
                    vals[k] = v;
                    localMax = max(localMax, fabs(v));
                } else {
                    vals[k] = 0.0f;
                }
            }
            if (hasNorm) {
                float scale = max(simd_max(localMax), sqrt(eps));
                float localSum = 0.0f;
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) {
                        float s = vals[k] / scale;
                        localSum = fma(s, s, localSum);
                    }
                }
                float total = simd_sum(localSum);
                float factor = rsqrt(total / float(d) + eps / (scale * scale));
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) vals[k] = (vals[k] / scale) * factor * headGain[c];
                }
            }
            if (doRope) {
                threadgroup float shared[256];
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) shared[c] = vals[k];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint halfD = d >> 1u;
                float pos = float(start);
                float log2Step = -log2(theta) / float(halfD);
                for (uint i = lane; i < halfD; i += 32u) {
                    float angle = pos * exp2(float(i) * log2Step);
                    float cs = cos(angle), sn = sin(angle);
                    float a = shared[i], b = shared[i + halfD];
                    qkv[base + i] = half(clamp(a * cs - b * sn, -65504.0f, 65504.0f));
                    qkv[base + i + halfD] = half(clamp(b * cs + a * sn, -65504.0f, 65504.0f));
                }
            } else {
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) qkv[base + c] = half(clamp(vals[k], -65504.0f, 65504.0f));
                }
            }
        }

        // Batched multi-sequence Q/K/V Bias + Head-RMSNorm + per-sequence RoPE.
        kernel void compact_batched_qkv_rope_f16(
            device half *qkv [[buffer(0)]],
            device const uint *positions [[buffer(1)]],
            device const float *qBias [[buffer(2)]],
            device const float *kBias [[buffer(3)]],
            device const float *vBias [[buffer(4)]],
            device const float *qNorm [[buffer(5)]],
            device const float *kNorm [[buffer(6)]],
            constant uint *p [[buffer(7)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2];
            float theta = as_type<float>(p[4]);
            float eps = as_type<float>(p[5]);
            uint flags = p[6];
            uint group = tgid.x;
            uint bIdx = tgid.y;
            uint rowStride = (heads + 2u * kvHeads) * d;
            uint rowBase = bIdx * rowStride;

            bool isQ = group < heads;
            bool isK = !isQ && group < heads + kvHeads;
            uint head = isQ ? group : (isK ? (group - heads) : (group - heads - kvHeads));
            uint base = rowBase + (isQ ? (head * d)
                      : (isK ? (heads * d + head * d) : ((heads + kvHeads) * d + head * d)));
            device const float *bias = isQ ? qBias : (isK ? kBias : vBias);
            device const float *headGain = isQ ? qNorm : kNorm;
            bool hasBias = isQ ? ((flags & 1u) != 0u) : (isK ? ((flags & 4u) != 0u) : ((flags & 16u) != 0u));
            bool hasNorm = isQ ? ((flags & 2u) != 0u) : (isK ? ((flags & 8u) != 0u) : false);
            bool doRope = isQ || isK;

            float vals[8];
            float localMax = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint c = lane + k * 32u;
                if (c < d) {
                    float v = float(qkv[base + c]);
                    if (hasBias) v += bias[head * d + c];
                    vals[k] = v;
                    localMax = max(localMax, fabs(v));
                } else {
                    vals[k] = 0.0f;
                }
            }
            if (hasNorm) {
                float scale = max(simd_max(localMax), sqrt(eps));
                float localSum = 0.0f;
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) {
                        float s = vals[k] / scale;
                        localSum = fma(s, s, localSum);
                    }
                }
                float total = simd_sum(localSum);
                float factor = rsqrt(total / float(d) + eps / (scale * scale));
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) vals[k] = (vals[k] / scale) * factor * headGain[c];
                }
            }
            if (doRope) {
                threadgroup float shared[256];
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) shared[c] = vals[k];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint halfD = d >> 1u;
                float pos = float(positions[bIdx] + p[7]);
                float log2Step = -log2(theta) / float(halfD);
                for (uint i = lane; i < halfD; i += 32u) {
                    float angle = pos * exp2(float(i) * log2Step);
                    float cs = cos(angle), sn = sin(angle);
                    float a = shared[i], b = shared[i + halfD];
                    qkv[base + i] = half(clamp(a * cs - b * sn, -65504.0f, 65504.0f));
                    qkv[base + i + halfD] = half(clamp(b * cs + a * sn, -65504.0f, 65504.0f));
                }
            } else {
                for (uint k = 0u; k < 8u; ++k) {
                    uint c = lane + k * 32u;
                    if (c < d) qkv[base + c] = half(clamp(vals[k], -65504.0f, 65504.0f));
                }
            }
        }

        // Batched multi-sequence FP16 causal attention + fused KV append for CompactBatchSession.
        kernel void compact_batched_attention_append_f16(
            device const half *qkv [[buffer(0)]],
            device const uint *positions [[buffer(1)]],
            device half *kCache [[buffer(2)]],
            device half *vCache [[buffer(3)]],
            device half *y [[buffer(4)]],
            constant uint *p [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2], span = p[3];
            uint head = tgid.x;
            uint bIdx = tgid.y;
            uint kvGroup = heads / kvHeads;
            uint kvHead = head / kvGroup;
            uint kvWidth = kvHeads * d;
            uint qWidth = heads * d;
            uint rowStride = qWidth + 2u * kvWidth;
            device const half *qRow = qkv + bIdx * rowStride + head * d;
            device const half *kRow = qkv + bIdx * rowStride + qWidth + kvHead * d;
            device const half *vRow = qkv + bIdx * rowStride + qWidth + kvWidth + kvHead * d;
            device half *kSeq = kCache + bIdx * span * kvWidth;
            device half *vSeq = vCache + bIdx * span * kvWidth;
            device half *yRow = y + bIdx * qWidth + head * d;

            uint start = positions[bIdx] + p[5];
            uint end = start + 1u;
            uint first = end > span ? end - span : 0u;
            float scale = rsqrt(float(d));

            if ((d & 3u) == 0u && d <= 128u) {
                uint d4 = d >> 2u;
                float4 qv = lane < d4 ? float4(((device const half4 *)qRow)[lane]) * scale : float4(0.0f);
                float4 acc4 = float4(0.0f);
                float high = -INFINITY, sum = 0.0f;
                for (uint t = first; t < end; ++t) {
                    bool old = t < start;
                    uint offset = (t % span) * kvWidth + kvHead * d;
                    float partial = 0.0f;
                    if (lane < d4) {
                        half4 kh = ((device const half4 *)(old ? (device const half *)(kSeq + offset) : kRow))[lane];
                        partial = dot(qv, float4(kh));
                    }
                    float dotVal = simd_sum(partial);
                    float next = max(high, dotVal);
                    float a = exp(high - next), b = exp(dotVal - next);
                    if (lane < d4) {
                        half4 vh = ((device const half4 *)(old ? (device const half *)(vSeq + offset) : vRow))[lane];
                        acc4 = acc4 * a + float4(vh) * b;
                    }
                    sum = sum * a + b;
                    high = next;
                }
                if (lane < d4) {
                    ((device half4 *)yRow)[lane] = half4(clamp(acc4 / sum, -65504.0f, 65504.0f));
                    if ((head % kvGroup) == 0u) {
                        uint dest = (start % span) * kvWidth + kvHead * d;
                        ((device half4 *)(kSeq + dest))[lane] = ((device const half4 *)kRow)[lane];
                        ((device half4 *)(vSeq + dest))[lane] = ((device const half4 *)vRow)[lane];
                    }
                }
                return;
            }

            float acc[8] = {0.0f};
            float high = -INFINITY, sum = 0.0f;
            for (uint t = first; t < end; ++t) {
                bool old = t < start;
                uint offset = (t % span) * kvWidth + kvHead * d;
                float partial = 0.0f;
                for (uint c = lane; c < d; c += 32u) {
                    float key = float(old ? kSeq[offset + c] : kRow[c]);
                    partial = fma(float(qRow[c]) * scale, key, partial);
                }
                float dotVal = simd_sum(partial);
                float next = max(high, dotVal);
                float a = exp(high - next), b = exp(dotVal - next);
                for (uint c = lane; c < d; c += 32u) {
                    float val = float(old ? vSeq[offset + c] : vRow[c]);
                    acc[c >> 5u] = acc[c >> 5u] * a + val * b;
                }
                sum = sum * a + b;
                high = next;
            }
            for (uint c = lane; c < d; c += 32u) {
                yRow[c] = half(clamp(acc[c >> 5u] / sum, -65504.0f, 65504.0f));
                if ((head % kvGroup) == 0u) {
                    uint dest = (start % span) * kvWidth + kvHead * d;
                    kSeq[dest + c] = kRow[c];
                    vSeq[dest + c] = vRow[c];
                }
            }
        }

        // 4-row x 32-key shared-memory tiled causal FlashAttention for FP16 prefill
        // (4x fewer device K/V reads across prompt tokens).
        kernel void compact_flash_prefill_f16(
            device const half *q [[buffer(0)]],
            device const half *k [[buffer(1)]],
            device const half *v [[buffer(2)]],
            device const half *kCache [[buffer(3)]],
            device const half *vCache [[buffer(4)]],
            device half *y [[buffer(5)]],
            constant uint *p [[buffer(6)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2], span = p[3], start = p[4], rows = p[5];
            uint head = tgid.x;
            uint row0 = tgid.y * 4u;
            uint row = row0 + simd_id;
            uint n = kvHeads * d;
            uint kv = (head / (heads / kvHeads)) * d;
            uint d4 = d >> 2u;
            float scale = rsqrt(float(d));

            threadgroup half sK[32 * 64];
            threadgroup half sV[32 * 64];

            bool validRow = row < rows;
            uint qBase = (row * heads + head) * d;
            float4 qv = (validRow && lane < d4) ? float4(((device const half4 *)(q + qBase))[lane]) * scale : float4(0.0f);
            float4 acc4 = float4(0.0f);
            float high = -INFINITY, sum = 0.0f;

            uint myEnd = start + row + 1u;
            uint myFirst = myEnd > span ? myEnd - span : 0u;
            uint tileFirst = (start + row0 + 1u) > span ? (start + row0 + 1u - span) : 0u;
            uint lastRowInTile = min(rows - 1u, row0 + 3u);
            uint tileEnd = start + lastRowInTile + 1u;

            for (uint t0 = tileFirst; t0 < tileEnd; t0 += 32u) {
                uint cnt = min(32u, tileEnd - t0);
                uint total4 = cnt * d4;
                for (uint idx = tid; idx < total4; idx += 128u) {
                    uint tt = idx / d4;
                    uint c4 = idx % d4;
                    uint t = t0 + tt;
                    bool old = t < start;
                    uint localRow = old ? (t % span) : (t - start);
                    uint offset = localRow * n + kv;
                    ((threadgroup half4 *)(sK + tt * d))[c4] = ((device const half4 *)((old ? kCache : k) + offset))[c4];
                    ((threadgroup half4 *)(sV + tt * d))[c4] = ((device const half4 *)((old ? vCache : v) + offset))[c4];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (validRow) {
                    for (uint tt = 0u; tt < cnt; ++tt) {
                        uint t = t0 + tt;
                        if (t < myFirst || t >= myEnd) continue;
                        float partial = 0.0f;
                        if (lane < d4) {
                            half4 kh = ((threadgroup const half4 *)(sK + tt * d))[lane];
                            partial = dot(qv, float4(kh));
                        }
                        float dotVal = simd_sum(partial);
                        float next = max(high, dotVal);
                        float a = exp(high - next), b = exp(dotVal - next);
                        if (lane < d4) {
                            half4 vh = ((threadgroup const half4 *)(sV + tt * d))[lane];
                            acc4 = acc4 * a + float4(vh) * b;
                        }
                        sum = sum * a + b;
                        high = next;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (validRow && lane < d4) {
                float4 res = clamp(acc4 / sum, -65504.0f, 65504.0f);
                ((device half4 *)(y + qBase))[lane] = half4(res);
            }
        }

        // Vectorized FP16 causal attention with optional fused single-token KV append.
        kernel void compact_causal_attention_f16(
            device const half *q [[buffer(0)]],
            device const half *k [[buffer(1)]],
            device const half *v [[buffer(2)]],
            device half *kCache [[buffer(3)]],
            device half *vCache [[buffer(4)]],
            device const float *unusedKScales [[buffer(5)]],
            device const float *unusedVScales [[buffer(6)]],
            device half *y [[buffer(7)]],
            constant uint *p [[buffer(8)]],
            uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2], span = p[3], start = p[4], fuseAppend = p[7];
            uint n = kvHeads * d;
            uint head = group % heads;
            uint row = group / heads;
            uint kvGroup = heads / kvHeads;
            uint kv = (head / kvGroup) * d;
            uint base = group * d;

            float scale = rsqrt(float(d));
            uint end = start + row + 1u;
            uint first = end > span ? end - span : 0u;

            if ((d & 3u) == 0u && d <= 128u) {
                uint d4 = d >> 2u;
                float4 qv = lane < d4 ? float4(((device const half4 *)(q + base))[lane]) * scale : float4(0.0f);
                float4 acc4 = float4(0.0f);
                float high = -INFINITY, sum = 0.0f;
                for (uint t = first; t < end; ++t) {
                    bool old = t < start;
                    uint localRow = old ? (t % span) : (t - start);
                    uint offset = localRow * n + kv;
                    float partial = 0.0f;
                    if (lane < d4) {
                        half4 kh = ((device const half4 *)((old ? (device const half *)kCache : k) + offset))[lane];
                        partial = dot(qv, float4(kh));
                    }
                    float dotVal = simd_sum(partial);
                    float next = max(high, dotVal);
                    float a = exp(high - next), b = exp(dotVal - next);
                    if (lane < d4) {
                        half4 vh = ((device const half4 *)((old ? (device const half *)vCache : v) + offset))[lane];
                        acc4 = acc4 * a + float4(vh) * b;
                    }
                    sum = sum * a + b;
                    high = next;
                }
                if (lane < d4) {
                    float4 res = clamp(acc4 / sum, -65504.0f, 65504.0f);
                    ((device half4 *)(y + base))[lane] = half4(res);
                    if (fuseAppend != 0u && (head % kvGroup) == 0u) {
                        uint destOffset = (start % span) * n + kv;
                        ((device half4 *)(kCache + destOffset))[lane] = ((device const half4 *)(k + kv))[lane];
                        ((device half4 *)(vCache + destOffset))[lane] = ((device const half4 *)(v + kv))[lane];
                    }
                }
                return;
            }

            float acc[8] = {0.0f};
            float high = -INFINITY, sum = 0.0f;
            for (uint t = first; t < end; ++t) {
                bool old = t < start;
                uint localRow = old ? (t % span) : (t - start);
                uint offset = localRow * n + kv;
                float partial = 0.0f;
                for (uint c = lane; c < d; c += 32u) {
                    float key = float(old ? kCache[offset + c] : k[offset + c]);
                    partial = fma(float(q[base + c]) * scale, key, partial);
                }
                float dotVal = simd_sum(partial);
                float next = max(high, dotVal);
                float a = exp(high - next), b = exp(dotVal - next);
                for (uint c = lane; c < d; c += 32u) {
                    float val = float(old ? vCache[offset + c] : v[offset + c]);
                    acc[c >> 5u] = acc[c >> 5u] * a + val * b;
                }
                sum = sum * a + b;
                high = next;
            }
            for (uint c = lane; c < d; c += 32u) {
                y[base + c] = half(clamp(acc[c >> 5u] / sum, -65504.0f, 65504.0f));
                if (fuseAppend != 0u && (head % kvGroup) == 0u) {
                    uint destOffset = (start % span) * n + kv;
                    kCache[destOffset + c] = k[kv + c];
                    vCache[destOffset + c] = v[kv + c];
                }
            }
        }

        kernel void compact_causal_attention_i8(
            device const half *q [[buffer(0)]],
            device const half *k [[buffer(1)]],
            device const half *v [[buffer(2)]],
            device const char *kCache [[buffer(3)]],
            device const char *vCache [[buffer(4)]],
            device const float *kScales [[buffer(5)]],
            device const float *vScales [[buffer(6)]],
            device half *y [[buffer(7)]],
            constant uint *p [[buffer(8)]],
            uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2], span = p[3], start = p[4];
            uint n = kvHeads * d;
            uint head = group % heads;
            uint row = group / heads;
            uint kvHead = head / (heads / kvHeads);
            uint kv = kvHead * d;
            uint base = group * d;

            float acc[8] = {0.0f};
            float high = -INFINITY, sum = 0.0f, scale = rsqrt(float(d));
            uint end = start + row + 1u;
            uint first = end > span ? end - span : 0u;
            bool allCached = p[7] != 0u;
            if ((d & 3u) == 0u && d <= 128u) {
                uint d4 = d >> 2u;
                float4 qv = lane < d4 ? float4(((device const half4 *)(q + base))[lane]) * scale : float4(0.0f);
                float4 acc4 = float4(0.0f);
                float high = -INFINITY, sum = 0.0f;
                for (uint t = first; t < end; ++t) {
                    bool old = allCached || (t < start);
                    uint localRow = old ? (t % span) : (t - start);
                    uint offset = localRow * n + kv;
                    float ks = old ? kScales[localRow * kvHeads + kvHead] : 1.0f;
                    float vs = old ? vScales[localRow * kvHeads + kvHead] : 1.0f;
                    float partial = 0.0f;
                    if (lane < d4) {
                        float4 kv4 = old
                            ? (float4(((device const char4 *)(kCache + offset))[lane]) * ks)
                            : float4(((device const half4 *)(k + offset))[lane]);
                        partial = dot(qv, kv4);
                    }
                    float dotVal = simd_sum(partial);
                    float next = max(high, dotVal);
                    float a = exp(high - next), b = exp(dotVal - next);
                    if (lane < d4) {
                        float4 vv4 = old
                            ? (float4(((device const char4 *)(vCache + offset))[lane]) * vs)
                            : float4(((device const half4 *)(v + offset))[lane]);
                        acc4 = acc4 * a + vv4 * b;
                    }
                    sum = sum * a + b;
                    high = next;
                }
                if (lane < d4) {
                    ((device half4 *)(y + base))[lane] = half4(clamp(acc4 / sum, -65504.0f, 65504.0f));
                }
                return;
            }
            for (uint t = first; t < end; ++t) {
                bool old = allCached || (t < start);
                uint localRow = old ? (t % span) : (t - start);
                uint offset = localRow * n + kv;
                float ks = old ? kScales[localRow * kvHeads + kvHead] : 1.0f;
                float vs = old ? vScales[localRow * kvHeads + kvHead] : 1.0f;
                float partial = 0.0f;
                for (uint c = lane; c < d; c += 32u) {
                    float key = old ? float(kCache[offset + c]) * ks : float(k[offset + c]);
                    partial = fma(float(q[base + c]) * scale, key, partial);
                }
                float dotVal = simd_sum(partial);
                float next = max(high, dotVal);
                float a = exp(high - next), b = exp(dotVal - next);
                for (uint c = lane; c < d; c += 32u) {
                    float val = old ? float(vCache[offset + c]) * vs : float(v[offset + c]);
                    acc[c >> 5u] = acc[c >> 5u] * a + val * b;
                }
                sum = sum * a + b;
                high = next;
            }
            for (uint c = lane; c < d; c += 32u) {
                y[base + c] = half(clamp(acc[c >> 5u] / sum, -65504.0f, 65504.0f));
            }
        }

        // Vectorized Split-K FlashDecoding stage 1 (half4 fast path for d <= 128).
        kernel void compact_causal_attention_splitk_f16(
            device const half *q [[buffer(0)]],
            device const half *k [[buffer(1)]],
            device const half *v [[buffer(2)]],
            device const half *kCache [[buffer(3)]],
            device const half *vCache [[buffer(4)]],
            device const float *unusedKScales [[buffer(5)]],
            device const float *unusedVScales [[buffer(6)]],
            device float *partialOut [[buffer(7)]],
            device float *partialStats [[buffer(8)]],
            constant uint *p [[buffer(9)]],
            uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2], span = p[3], start = p[4], splits = p[6];
            uint n = kvHeads * d;
            uint head = group / splits;
            uint split = group % splits;
            uint kv = (head / (heads / kvHeads)) * d;
            uint qBase = head * d;

            uint end = start + 1u;
            uint first = end > span ? end - span : 0u;
            uint total = end - first;
            uint chunk = (total + splits - 1u) / splits;
            uint tBegin = first + split * chunk;
            uint tEnd = min(end, tBegin + chunk);
            float scale = rsqrt(float(d));
            uint outBase = group * d;

            if ((d & 3u) == 0u && d <= 128u) {
                uint d4 = d >> 2u;
                float4 qv = lane < d4 ? float4(((device const half4 *)(q + qBase))[lane]) * scale : float4(0.0f);
                float4 acc4 = float4(0.0f);
                float high = -INFINITY, sum = 0.0f;
                for (uint t = tBegin; t < tEnd; ++t) {
                    bool old = t < start;
                    uint localRow = old ? (t % span) : 0u;
                    uint offset = localRow * n + kv;
                    float partial = 0.0f;
                    if (lane < d4) {
                        half4 kh = ((device const half4 *)(old ? (kCache + offset) : (k + kv)))[lane];
                        partial = dot(qv, float4(kh));
                    }
                    float dotVal = simd_sum(partial);
                    float next = max(high, dotVal);
                    float a = exp(high - next), b = exp(dotVal - next);
                    if (lane < d4) {
                        half4 vh = ((device const half4 *)(old ? (vCache + offset) : (v + kv)))[lane];
                        acc4 = acc4 * a + float4(vh) * b;
                    }
                    sum = sum * a + b;
                    high = next;
                }
                if (lane < d4) {
                    ((device float4 *)(partialOut + outBase))[lane] = acc4;
                }
                if (lane == 0u) {
                    partialStats[group * 2u] = high;
                    partialStats[group * 2u + 1u] = sum;
                }
                return;
            }

            float acc[8] = {0.0f};
            float high = -INFINITY, sum = 0.0f;
            for (uint t = tBegin; t < tEnd; ++t) {
                bool old = t < start;
                uint localRow = old ? (t % span) : 0u;
                uint offset = localRow * n + kv;
                float partial = 0.0f;
                for (uint c = lane; c < d; c += 32u) {
                    float key = float(old ? kCache[offset + c] : k[kv + c]);
                    partial = fma(float(q[qBase + c]) * scale, key, partial);
                }
                float dotVal = simd_sum(partial);
                float next = max(high, dotVal);
                float a = exp(high - next), b = exp(dotVal - next);
                for (uint c = lane; c < d; c += 32u) {
                    float val = float(old ? vCache[offset + c] : v[kv + c]);
                    acc[c >> 5u] = acc[c >> 5u] * a + val * b;
                }
                sum = sum * a + b;
                high = next;
            }
            for (uint c = lane; c < d; c += 32u) partialOut[outBase + c] = acc[c >> 5u];
            if (lane == 0u) {
                partialStats[group * 2u] = high;
                partialStats[group * 2u + 1u] = sum;
            }
        }

        kernel void compact_causal_attention_splitk_i8(
            device const half *q [[buffer(0)]],
            device const half *k [[buffer(1)]],
            device const half *v [[buffer(2)]],
            device const char *kCache [[buffer(3)]],
            device const char *vCache [[buffer(4)]],
            device const float *kScales [[buffer(5)]],
            device const float *vScales [[buffer(6)]],
            device float *partialOut [[buffer(7)]],
            device float *partialStats [[buffer(8)]],
            constant uint *p [[buffer(9)]],
            uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2], span = p[3], start = p[4], splits = p[6];
            uint n = kvHeads * d;
            uint head = group / splits;
            uint split = group % splits;
            uint kvHead = head / (heads / kvHeads);
            uint kv = kvHead * d;
            uint qBase = head * d;

            uint end = start + 1u;
            uint first = end > span ? end - span : 0u;
            uint total = end - first;
            uint chunk = (total + splits - 1u) / splits;
            uint tBegin = first + split * chunk;
            uint tEnd = min(end, tBegin + chunk);

            float acc[8] = {0.0f};
            float high = -INFINITY, sum = 0.0f, scale = rsqrt(float(d));
            for (uint t = tBegin; t < tEnd; ++t) {
                bool old = t < start;
                uint localRow = old ? (t % span) : 0u;
                uint offset = localRow * n + kv;
                float ks = old ? kScales[localRow * kvHeads + kvHead] : 1.0f;
                float vs = old ? vScales[localRow * kvHeads + kvHead] : 1.0f;
                float partial = 0.0f;
                for (uint c = lane; c < d; c += 32u) {
                    float key = old ? float(kCache[offset + c]) * ks : float(k[kv + c]);
                    partial = fma(float(q[qBase + c]) * scale, key, partial);
                }
                float dotVal = simd_sum(partial);
                float next = max(high, dotVal);
                float a = exp(high - next), b = exp(dotVal - next);
                for (uint c = lane; c < d; c += 32u) {
                    float val = old ? float(vCache[offset + c]) * vs : float(v[kv + c]);
                    acc[c >> 5u] = acc[c >> 5u] * a + val * b;
                }
                sum = sum * a + b;
                high = next;
            }
            uint outBase = group * d;
            for (uint c = lane; c < d; c += 32u) partialOut[outBase + c] = acc[c >> 5u];
            if (lane == 0u) {
                partialStats[group * 2u] = high;
                partialStats[group * 2u + 1u] = sum;
            }
        }

        kernel void compact_causal_attention_merge_f16(
            device const float *partialOut [[buffer(0)]],
            device const float *partialStats [[buffer(1)]],
            device half *y [[buffer(2)]],
            device const half *k [[buffer(3)]],
            device const half *v [[buffer(4)]],
            device half *kCache [[buffer(5)]],
            device half *vCache [[buffer(6)]],
            constant uint *p [[buffer(7)]],
            uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2], span = p[3], start = p[4], splits = p[6], fuseAppend = p[7];
            float acc[8] = {0.0f};
            float high = -INFINITY, sum = 0.0f;
            for (uint s = 0u; s < splits; ++s) {
                uint idx = head * splits + s;
                float sSum = partialStats[idx * 2u + 1u];
                if (sSum <= 0.0f) continue;
                float sMax = partialStats[idx * 2u];
                float next = max(high, sMax);
                float a = sum > 0.0f ? exp(high - next) : 0.0f;
                float b = exp(sMax - next);
                uint base = idx * d;
                for (uint c = lane; c < d; c += 32u) {
                    acc[c >> 5u] = acc[c >> 5u] * a + partialOut[base + c] * b;
                }
                sum = sum * a + sSum * b;
                high = next;
            }
            uint yBase = head * d;
            for (uint c = lane; c < d; c += 32u) {
                y[yBase + c] = half(clamp(acc[c >> 5u] / sum, -65504.0f, 65504.0f));
            }
            uint kvGroup = heads / kvHeads;
            if (fuseAppend != 0u && (head % kvGroup) == 0u) {
                uint kv = (head / kvGroup) * d;
                uint destOffset = (start % span) * (kvHeads * d) + kv;
                for (uint c = lane; c < d; c += 32u) {
                    kCache[destOffset + c] = k[kv + c];
                    vCache[destOffset + c] = v[kv + c];
                }
            }
        }

        // Fused residual add + RMSNorm: updates `residual` in-place and immediately
        // writes normalized activations to `normOut` in one dispatch.
        kernel void compact_bias_residual_rmsnorm_f16(
            device half *residual [[buffer(0)]],
            device const half *delta [[buffer(1)]],
            device const float *bias [[buffer(2)]],
            device const float *gain [[buffer(3)]],
            device half *normOut [[buffer(4)]],
            constant uint4 &p [[buffer(5)]],
            uint row [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint tgSize [[threads_per_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint width = p.y;
            float eps = as_type<float>(p.z);
            bool hasBias = (p.w & 0x80000000u) != 0u;
            uint numSG = p.w & 0x7FFFFFFFu;
            uint base = row * width;

            threadgroup float sharedMax[16];
            threadgroup float sharedSum[16];
            threadgroup float tgScale;
            threadgroup float tgFactor;
            float localMax = 0.0f;
            for (uint c = tid; c < width; c += tgSize) {
                float v = float(residual[base + c]) + float(delta[base + c]);
                if (hasBias) v += bias[c];
                half hv = half(clamp(v, -65504.0f, 65504.0f));
                residual[base + c] = hv;
                localMax = max(localMax, fabs(float(hv)));
            }
            float sgMax = simd_max(localMax);
            if (lane == 0u) sharedMax[simd_id] = sgMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float m = sharedMax[0];
                for (uint s = 1u; s < numSG; ++s) m = max(m, sharedMax[s]);
                tgScale = max(m, sqrt(eps));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float scale = tgScale;

            float localSum = 0.0f;
            for (uint c = tid; c < width; c += tgSize) {
                float v = float(residual[base + c]) / scale;
                localSum = fma(v, v, localSum);
            }
            float sgSum = simd_sum(localSum);
            if (lane == 0u) sharedSum[simd_id] = sgSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < numSG; ++s) total += sharedSum[s];
                tgFactor = rsqrt(total / float(width) + eps / (scale * scale));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float factor = tgFactor;

            for (uint c = tid; c < width; c += tgSize) {
                float out = (float(residual[base + c]) / scale) * factor * gain[c];
                normOut[base + c] = half(clamp(out, -65504.0f, 65504.0f));
            }
        }

        kernel void compact_bias_residual_f16(
            device half *residual [[buffer(0)]],
            device const half *delta [[buffer(1)]],
            device const float *bias [[buffer(2)]],
            constant uint4 &p [[buffer(3)]],
            uint i [[thread_position_in_grid]])
        {
            uint width = p.y;
            uint total = p.x * width;
            if (i >= total) return;
            float v = float(residual[i]) + float(delta[i]);
            if (p.z != 0u) v += bias[i % width];
            residual[i] = half(clamp(v, -65504.0f, 65504.0f));
        }

        kernel void compact_swiglu_f16(
            device const half *gate [[buffer(0)]],
            device const half *up [[buffer(1)]],
            device const float *gateBias [[buffer(2)]],
            device const float *upBias [[buffer(3)]],
            device half *out [[buffer(4)]],
            constant uint4 &p [[buffer(5)]],
            uint i [[thread_position_in_grid]])
        {
            uint width = p.y;
            uint total = p.x * width;
            if (i >= total) return;
            uint col = i % width;
            float g = float(gate[i]) + (p.z != 0u ? gateBias[col] : 0.0f);
            float u = float(up[i]) + (p.w != 0u ? upBias[col] : 0.0f);
            float e = exp(-fabs(g));
            float s = g >= 0.0f ? (g / (1.0f + e)) : (g * e / (1.0f + e));
            out[i] = half(clamp(s * u, -65504.0f, 65504.0f));
        }

        kernel void compact_swiglu_concat_f16(
            device const half *gateUp [[buffer(0)]],
            device const float *gateBias [[buffer(1)]],
            device const float *upBias [[buffer(2)]],
            device half *out [[buffer(3)]],
            constant uint4 &p [[buffer(4)]],
            uint i [[thread_position_in_grid]])
        {
            uint width = p.y;
            uint total = p.x * width;
            if (i >= total) return;
            uint row = i / width;
            uint col = i % width;
            uint base = row * (width * 2u);
            float g = float(gateUp[base + col]) + (p.z != 0u ? gateBias[col] : 0.0f);
            float u = float(gateUp[base + width + col]) + (p.w != 0u ? upBias[col] : 0.0f);
            float e = exp(-fabs(g));
            float s = g >= 0.0f ? (g / (1.0f + e)) : (g * e / (1.0f + e));
            out[i] = half(clamp(s * u, -65504.0f, 65504.0f));
        }
        """
}

/// Per-layer GPU-resident KV storage with on-demand doubling capacity,
/// `MemoryBudget` accounting, `O(1)` rollback, and ANE↔GPU state import/export.
final class CompactGPUKVLayer: @unchecked Sendable {
    let attention: Attention
    let limit: Int
    let window: Int?
    let precision: KVStoragePrecision
    private let metal: MetalExecutor
    private let budget: MemoryBudget

    private(set) var span: Int = 0
    private(set) var length: Int = 0
    private(set) var keysBuffer: any MTLBuffer
    private(set) var valuesBuffer: any MTLBuffer
    private(set) var keyScalesBuffer: (any MTLBuffer)?
    private(set) var valueScalesBuffer: (any MTLBuffer)?
    private var reservation: MemoryBudget.Reservation?

    var retainedMax: Int { min(limit, window ?? limit) }
    var reservedBytes: Int { reservation?.bytes ?? 0 }

    init(
        attention: Attention, limit: Int, window: Int?, precision: KVStoragePrecision,
        metal: MetalExecutor, budget: MemoryBudget, initialCapacity: Int = 64
    ) throws {
        try require(limit > 0 && (window ?? 1) > 0, "invalid GPU KV bounds")
        self.attention = attention
        self.limit = limit
        self.window = window
        // GPU KV stores native FP16 or per-token-per-head INT8.
        self.precision = precision == .int8 ? .int8 : .float16
        self.metal = metal
        self.budget = budget

        let maxRetained = min(limit, window ?? limit)
        let startSpan = min(maxRetained, max(16, initialCapacity))
        let alloc = try Self.allocateBuffers(
            span: startSpan, attention: attention, precision: self.precision,
            metal: metal, budget: budget)
        self.span = startSpan
        self.keysBuffer = alloc.keys
        self.valuesBuffer = alloc.values
        self.keyScalesBuffer = alloc.keyScales
        self.valueScalesBuffer = alloc.valueScales
        self.reservation = alloc.reservation
    }

    private static func allocateBuffers(
        span: Int, attention: Attention, precision: KVStoragePrecision,
        metal: MetalExecutor, budget: MemoryBudget
    ) throws -> (
        keys: any MTLBuffer, values: any MTLBuffer,
        keyScales: (any MTLBuffer)?, valueScales: (any MTLBuffer)?,
        reservation: MemoryBudget.Reservation
    ) {
        let kvBytes: Int
        let scaleBytes: Int
        if precision == .int8 {
            kvBytes = try product([span, attention.kvWidth])
            scaleBytes = try product([span, attention.kvHeads, 4])
        } else {
            kvBytes = try product([span, attention.kvWidth, 2])
            scaleBytes = 0
        }
        let kvTotal = try product([kvBytes, 2])
        let scaleTotal = scaleBytes > 0 ? try product([scaleBytes, 2]) : 0
        let totalBytes = kvTotal + scaleTotal
        guard kvBytes <= metal.device.maxBufferLength else {
            throw AdmissionFailure.insufficientMemory
        }
        let reservation = try budget.reserve(totalBytes)
        guard let keys = metal.device.makeBuffer(length: max(16, kvBytes), options: .storageModeShared),
            let values = metal.device.makeBuffer(length: max(16, kvBytes), options: .storageModeShared)
        else { throw AdmissionFailure.insufficientMemory }
        var kScales: (any MTLBuffer)? = nil
        var vScales: (any MTLBuffer)? = nil
        if scaleBytes > 0 {
            guard let ks = metal.device.makeBuffer(length: max(16, scaleBytes), options: .storageModeShared),
                let vs = metal.device.makeBuffer(length: max(16, scaleBytes), options: .storageModeShared)
            else { throw AdmissionFailure.insufficientMemory }
            kScales = ks
            vScales = vs
        }
        return (keys, values, kScales, vScales, reservation)
    }

    /// Ensures the GPU KV buffer can hold `targetLength` tokens without overwriting
    /// retained positions. For sliding windows, `span` caps at `retainedMax`.
    func ensureCapacity(for targetLength: Int) throws {
        try require(targetLength >= 0 && targetLength <= limit, "GPU KV length exceeds model context")
        let needed = min(retainedMax, targetLength)
        guard needed > span else { return }
        var nextSpan = max(span * 2, needed)
        nextSpan = min(retainedMax, nextSpan)
        let alloc = try Self.allocateBuffers(
            span: nextSpan, attention: attention, precision: precision, metal: metal, budget: budget)
        let liveRows = min(length, span)
        if liveRows > 0 {
            let elemSize = precision == .int8 ? 1 : 2
            let rowBytes = attention.kvWidth * elemSize
            let scaleRowBytes = attention.kvHeads * 4
            let oldest = length > span ? length - span : 0
            for t in oldest..<length {
                let srcRow = t % span
                let dstRow = t % nextSpan
                memcpy(
                    alloc.keys.contents().advanced(by: dstRow * rowBytes),
                    keysBuffer.contents().advanced(by: srcRow * rowBytes), rowBytes)
                memcpy(
                    alloc.values.contents().advanced(by: dstRow * rowBytes),
                    valuesBuffer.contents().advanced(by: srcRow * rowBytes), rowBytes)
                if let dstKS = alloc.keyScales, let srcKS = keyScalesBuffer,
                    let dstVS = alloc.valueScales, let srcVS = valueScalesBuffer
                {
                    memcpy(
                        dstKS.contents().advanced(by: dstRow * scaleRowBytes),
                        srcKS.contents().advanced(by: srcRow * scaleRowBytes), scaleRowBytes)
                    memcpy(
                        dstVS.contents().advanced(by: dstRow * scaleRowBytes),
                        srcVS.contents().advanced(by: srcRow * scaleRowBytes), scaleRowBytes)
                }
            }
        }
        keysBuffer = alloc.keys
        valuesBuffer = alloc.values
        keyScalesBuffer = alloc.keyScales
        valueScalesBuffer = alloc.valueScales
        reservation = alloc.reservation
        span = nextSpan
    }

    func commitLength(_ newLength: Int) {
        length = newLength
    }

    func reset() {
        length = 0
    }

    func canRollback(to targetPosition: Int) -> Bool {
        guard targetPosition >= 0 && targetPosition <= length else { return false }
        if window != nil && length > retainedMax && targetPosition < length {
            return false
        }
        return true
    }

    func rollback(to targetPosition: Int) throws {
        try require(canRollback(to: targetPosition), "cannot rollback GPU KV state to \(targetPosition)")
        length = targetPosition
    }

    /// Imports prefilled KV planes (`[rows * kvWidth]` FP32 each) from an ANE/Core AI
    /// prefill pass directly into GPU KV memory so decode continues on Metal 4 GPU.
    func importKV(keys: [Float], values: [Float], rows: Int) throws {
        let expected = try product([rows, attention.kvWidth])
        try require(
            rows >= 0 && rows <= limit && keys.count == expected && values.count == expected,
            "invalid KV handoff tensor shape")
        reset()
        guard rows > 0 else { return }
        try ensureCapacity(for: rows)
        let first = rows > span ? rows - span : 0
        let kvWidth = attention.kvWidth
        let kvHeads = attention.kvHeads
        let d = attention.width

        if precision == .int8 {
            let kDst = keysBuffer.contents().assumingMemoryBound(to: Int8.self)
            let vDst = valuesBuffer.contents().assumingMemoryBound(to: Int8.self)
            guard let kScales = keyScalesBuffer?.contents().assumingMemoryBound(to: Float.self),
                let vScales = valueScalesBuffer?.contents().assumingMemoryBound(to: Float.self)
            else { throw AdaptiveError("missing INT8 GPU KV scale buffer") }
            for t in first..<rows {
                let slot = t % span
                for h in 0..<kvHeads {
                    let srcBase = t * kvWidth + h * d
                    let dstBase = slot * kvWidth + h * d
                    var kMax: Float = 0
                    var vMax: Float = 0
                    for c in 0..<d {
                        kMax = max(kMax, abs(keys[srcBase + c]))
                        vMax = max(vMax, abs(values[srcBase + c]))
                    }
                    let ks = max(kMax / 127.0, 1e-8)
                    let vs = max(vMax / 127.0, 1e-8)
                    kScales[slot * kvHeads + h] = ks
                    vScales[slot * kvHeads + h] = vs
                    for c in 0..<d {
                        kDst[dstBase + c] = Int8(clamping: Int(lrintf(min(127, max(-127, keys[srcBase + c] / ks)))))
                        vDst[dstBase + c] = Int8(clamping: Int(lrintf(min(127, max(-127, values[srcBase + c] / vs)))))
                    }
                }
            }
        } else {
            let kDst = keysBuffer.contents().assumingMemoryBound(to: Float16.self)
            let vDst = valuesBuffer.contents().assumingMemoryBound(to: Float16.self)
            for t in first..<rows {
                let slot = t % span
                let srcBase = t * kvWidth
                let dstBase = slot * kvWidth
                for c in 0..<kvWidth {
                    kDst[dstBase + c] = Metal4MPPExecutor.clampHalf(keys[srcBase + c])
                    vDst[dstBase + c] = Metal4MPPExecutor.clampHalf(values[srcBase + c])
                }
            }
        }
        length = rows
    }

    /// Exports retained GPU KV rows (`[retainedRows * kvWidth]` FP32 each) for
    /// cross-device transfer or verification.
    func exportKV() throws -> (keys: [Float], values: [Float], rows: Int) {
        let retainedRows = min(length, span)
        let kvWidth = attention.kvWidth
        let count = try product([retainedRows, kvWidth])
        var outK = [Float](repeating: 0, count: count)
        var outV = [Float](repeating: 0, count: count)
        guard retainedRows > 0 else { return (outK, outV, 0) }
        let first = length - retainedRows
        let kvHeads = attention.kvHeads
        let d = attention.width

        if precision == .int8 {
            let kSrc = keysBuffer.contents().assumingMemoryBound(to: Int8.self)
            let vSrc = valuesBuffer.contents().assumingMemoryBound(to: Int8.self)
            guard let kScales = keyScalesBuffer?.contents().assumingMemoryBound(to: Float.self),
                let vScales = valueScalesBuffer?.contents().assumingMemoryBound(to: Float.self)
            else { throw AdaptiveError("missing INT8 GPU KV scale buffer") }
            for i in 0..<retainedRows {
                let slot = (first + i) % span
                for h in 0..<kvHeads {
                    let ks = kScales[slot * kvHeads + h]
                    let vs = vScales[slot * kvHeads + h]
                    let srcBase = slot * kvWidth + h * d
                    let dstBase = i * kvWidth + h * d
                    for c in 0..<d {
                        outK[dstBase + c] = Float(kSrc[srcBase + c]) * ks
                        outV[dstBase + c] = Float(vSrc[srcBase + c]) * vs
                    }
                }
            }
        } else {
            let kSrc = keysBuffer.contents().assumingMemoryBound(to: Float16.self)
            let vSrc = valuesBuffer.contents().assumingMemoryBound(to: Float16.self)
            for i in 0..<retainedRows {
                let slot = (first + i) % span
                let srcBase = slot * kvWidth
                let dstBase = i * kvWidth
                for c in 0..<kvWidth {
                    outK[dstBase + c] = Float(kSrc[srcBase + c])
                    outV[dstBase + c] = Float(vSrc[srcBase + c])
                }
            }
        }
        return (outK, outV, retainedRows)
    }
}
