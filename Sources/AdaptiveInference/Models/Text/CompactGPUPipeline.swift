import Foundation
import Metal

/// GPU-resident KV cache and fused Transformer execution kernels for
/// `CompactDenseDecoder`. Eliminates per-layer CPU↔GPU round-trip syncs by
/// keeping hidden states, RMSNorm, head-RMSNorm, RoPE, FP16/INT8 KV cache,
/// Split-K FlashDecoding attention, SwiGLU, residual additions, and `lm_head`
/// argmax completely resident inside a single `MTLCommandBuffer` per decode step
/// (or chunked under 120Hz ProMotion UI GPU contention).
final class CompactGPUKernels: Sendable {
    let rmsNorm: any MTLComputePipelineState
    let biasHeadNormRope: any MTLComputePipelineState
    let kvAppendF16: any MTLComputePipelineState
    let kvAppendI8: any MTLComputePipelineState
    let attentionF16: any MTLComputePipelineState
    let attentionI8: any MTLComputePipelineState
    let attentionSplitKF16: any MTLComputePipelineState
    let attentionSplitKI8: any MTLComputePipelineState
    let attentionMerge: any MTLComputePipelineState
    let biasResidual: any MTLComputePipelineState
    let swiGLU: any MTLComputePipelineState
    let dummyScalar: ResidentBufferLease

    static let splitKThreshold = 512
    static let splitKChunk = 128

    init(_ metal: MetalExecutor) throws {
        let cache = metal.binaryCache
        rmsNorm = try cache.pipeline(function: "compact_rmsnorm_f16", source: Self.source, mathMode: .safe)
        biasHeadNormRope = try cache.pipeline(
            function: "compact_bias_headnorm_rope_f16", source: Self.source, mathMode: .safe)
        kvAppendF16 = try cache.pipeline(function: "compact_kv_append_f16", source: Self.source, mathMode: .relaxed)
        kvAppendI8 = try cache.pipeline(function: "compact_kv_append_i8", source: Self.source, mathMode: .safe)
        attentionF16 = try cache.pipeline(function: "compact_causal_attention_f16", source: Self.source, mathMode: .safe)
        attentionI8 = try cache.pipeline(function: "compact_causal_attention_i8", source: Self.source, mathMode: .safe)
        attentionSplitKF16 = try cache.pipeline(
            function: "compact_causal_attention_splitk_f16", source: Self.source, mathMode: .safe)
        attentionSplitKI8 = try cache.pipeline(
            function: "compact_causal_attention_splitk_i8", source: Self.source, mathMode: .safe)
        attentionMerge = try cache.pipeline(
            function: "compact_causal_attention_merge_f16", source: Self.source, mathMode: .safe)
        biasResidual = try cache.pipeline(function: "compact_bias_residual_f16", source: Self.source, mathMode: .relaxed)
        swiGLU = try cache.pipeline(function: "compact_swiglu_f16", source: Self.source, mathMode: .safe)
        let dummy = try metal.copy([Float(0)])
        dummyScalar = metal.leaseResident(dummy)
        guard attentionF16.threadExecutionWidth == 32 && biasHeadNormRope.threadExecutionWidth == 32 else {
            throw AdmissionFailure.unavailable
        }
    }

    func encodeRMSNorm(
        on command: any MTLCommandBuffer,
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
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no GPU RMSNorm encoder")
        }
        defer { encoder.endEncoding() }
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

    func encodeBiasHeadNormRope(
        on command: any MTLCommandBuffer,
        buffer: any MTLBuffer,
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
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no GPU headNorm/RoPE encoder")
        }
        defer { encoder.endEncoding() }
        var flags: UInt32 = 0
        if bias != nil { flags |= 1 }
        if headGain != nil { flags |= 2 }
        if applyRope { flags |= 4 }
        var params: [UInt32] = [
            UInt32(rows), UInt32(heads), UInt32(headDim), UInt32(start),
            theta.bitPattern, epsilon.bitPattern, flags, 0,
        ]
        encoder.setComputePipelineState(biasHeadNormRope)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        encoder.setBuffer(bias ?? dummyScalar.buffer, offset: 0, index: 1)
        encoder.setBuffer(headGain ?? dummyScalar.buffer, offset: 0, index: 2)
        encoder.setBytes(&params, length: params.count * 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows * heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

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
        let span = layerKV.span
        try require(
            rows > 0 && start >= 0 && attention.width <= 256
                && span > 0 && rows <= span,
            "invalid GPU attention parameters")
        let visibleHistory = min(start + 1, span)
        let useSplitK = rows == 1 && visibleHistory >= Self.splitKThreshold
        let isInt8 = layerKV.precision == .int8

        if useSplitK {
            let splits = min(
                visibleHistory,
                min(32, max(2, (visibleHistory + Self.splitKChunk - 1) / Self.splitKChunk)))
            let partialOut = try metal.acquirePooledBuffer(bytes: try product([attention.heads, splits, attention.width, 4]))
            let partialStats = try metal.acquirePooledBuffer(bytes: try product([attention.heads, splits, 2, 4]))
            inFlight.append(partialOut)
            inFlight.append(partialStats)

            var params: [UInt32] = [
                UInt32(attention.heads), UInt32(attention.kvHeads), UInt32(attention.width),
                UInt32(span), UInt32(start), UInt32(rows), UInt32(splits), 0,
            ]
            do {
                guard let enc = command.makeComputeCommandEncoder() else {
                    throw AdaptiveError("no GPU Split-K attention encoder")
                }
                defer { enc.endEncoding() }
                enc.setComputePipelineState(isInt8 ? attentionSplitKI8 : attentionSplitKF16)
                enc.setBuffer(q, offset: 0, index: 0)
                enc.setBuffer(k, offset: 0, index: 1)
                enc.setBuffer(v, offset: 0, index: 2)
                enc.setBuffer(layerKV.keysBuffer, offset: 0, index: 3)
                enc.setBuffer(layerKV.valuesBuffer, offset: 0, index: 4)
                enc.setBuffer(layerKV.keyScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 5)
                enc.setBuffer(layerKV.valueScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 6)
                enc.setBuffer(partialOut.buffer, offset: 0, index: 7)
                enc.setBuffer(partialStats.buffer, offset: 0, index: 8)
                enc.setBytes(&params, length: params.count * 4, index: 9)
                enc.dispatchThreadgroups(
                    MTLSize(width: attention.heads * splits, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
            do {
                guard let enc = command.makeComputeCommandEncoder() else {
                    throw AdaptiveError("no GPU Split-K merge encoder")
                }
                defer { enc.endEncoding() }
                enc.setComputePipelineState(attentionMerge)
                enc.setBuffer(partialOut.buffer, offset: 0, index: 0)
                enc.setBuffer(partialStats.buffer, offset: 0, index: 1)
                enc.setBuffer(out, offset: 0, index: 2)
                enc.setBytes(&params, length: params.count * 4, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: attention.heads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
        } else {
            var params: [UInt32] = [
                UInt32(attention.heads), UInt32(attention.kvHeads), UInt32(attention.width),
                UInt32(span), UInt32(start), UInt32(rows), 0, 0,
            ]
            guard let enc = command.makeComputeCommandEncoder() else {
                throw AdaptiveError("no GPU attention encoder")
            }
            defer { enc.endEncoding() }
            enc.setComputePipelineState(isInt8 ? attentionI8 : attentionF16)
            enc.setBuffer(q, offset: 0, index: 0)
            enc.setBuffer(k, offset: 0, index: 1)
            enc.setBuffer(v, offset: 0, index: 2)
            enc.setBuffer(layerKV.keysBuffer, offset: 0, index: 3)
            enc.setBuffer(layerKV.valuesBuffer, offset: 0, index: 4)
            enc.setBuffer(layerKV.keyScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 5)
            enc.setBuffer(layerKV.valueScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 6)
            enc.setBuffer(out, offset: 0, index: 7)
            enc.setBytes(&params, length: params.count * 4, index: 8)
            enc.dispatchThreadgroups(
                MTLSize(width: rows * attention.heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }

        // Append newly computed K/V rows into device KV storage AFTER attention reads history.
        var appendParams: [UInt32] = [
            UInt32(attention.kvHeads), UInt32(attention.width), UInt32(span), UInt32(start), UInt32(rows), 0,
        ]
        guard let enc = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no GPU KV append encoder")
        }
        defer { enc.endEncoding() }
        if isInt8 {
            enc.setComputePipelineState(kvAppendI8)
            enc.setBuffer(k, offset: 0, index: 0)
            enc.setBuffer(v, offset: 0, index: 1)
            enc.setBuffer(layerKV.keysBuffer, offset: 0, index: 2)
            enc.setBuffer(layerKV.valuesBuffer, offset: 0, index: 3)
            enc.setBuffer(layerKV.keyScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 4)
            enc.setBuffer(layerKV.valueScalesBuffer ?? dummyScalar.buffer, offset: 0, index: 5)
            enc.setBytes(&appendParams, length: appendParams.count * 4, index: 6)
            enc.dispatchThreadgroups(
                MTLSize(width: rows * attention.kvHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            let count = rows * attention.kvWidth
            enc.setComputePipelineState(kvAppendF16)
            enc.setBuffer(k, offset: 0, index: 0)
            enc.setBuffer(v, offset: 0, index: 1)
            enc.setBuffer(layerKV.keysBuffer, offset: 0, index: 2)
            enc.setBuffer(layerKV.valuesBuffer, offset: 0, index: 3)
            enc.setBytes(&appendParams, length: appendParams.count * 4, index: 4)
            let tg = min(128, kvAppendF16.maxTotalThreadsPerThreadgroup)
            enc.dispatchThreads(
                MTLSize(width: count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        }
    }

    func encodeBiasResidual(
        on command: any MTLCommandBuffer,
        residual: any MTLBuffer,
        delta: any MTLBuffer,
        bias: (any MTLBuffer)?,
        rows: Int,
        width: Int
    ) throws {
        guard let enc = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no GPU residual encoder")
        }
        defer { enc.endEncoding() }
        var params = SIMD4<UInt32>(UInt32(rows), UInt32(width), bias == nil ? 0 : 1, 0)
        enc.setComputePipelineState(biasResidual)
        enc.setBuffer(residual, offset: 0, index: 0)
        enc.setBuffer(delta, offset: 0, index: 1)
        enc.setBuffer(bias ?? dummyScalar.buffer, offset: 0, index: 2)
        enc.setBytes(&params, length: 16, index: 3)
        let total = rows * width
        let tg = min(128, biasResidual.maxTotalThreadsPerThreadgroup)
        enc.dispatchThreads(
            MTLSize(width: total, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    func encodeSwiGLU(
        on command: any MTLCommandBuffer,
        gate: any MTLBuffer,
        up: any MTLBuffer,
        gateBias: (any MTLBuffer)?,
        upBias: (any MTLBuffer)?,
        output: any MTLBuffer,
        rows: Int,
        width: Int
    ) throws {
        guard let enc = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no GPU SwiGLU encoder")
        }
        defer { enc.endEncoding() }
        var params = SIMD4<UInt32>(
            UInt32(rows), UInt32(width), gateBias == nil ? 0 : 1, upBias == nil ? 0 : 1)
        enc.setComputePipelineState(swiGLU)
        enc.setBuffer(gate, offset: 0, index: 0)
        enc.setBuffer(up, offset: 0, index: 1)
        enc.setBuffer(gateBias ?? dummyScalar.buffer, offset: 0, index: 2)
        enc.setBuffer(upBias ?? dummyScalar.buffer, offset: 0, index: 3)
        enc.setBuffer(output, offset: 0, index: 4)
        enc.setBytes(&params, length: 16, index: 5)
        let total = rows * width
        let tg = min(128, swiGLU.maxTotalThreadsPerThreadgroup)
        enc.dispatchThreads(
            MTLSize(width: total, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    // MARK: - Fused MSL Kernels

    private static let source = """
        #include <metal_stdlib>
        using namespace metal;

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

            threadgroup float shared[16];
            float localMax = 0.0f;
            for (uint c = tid; c < width; c += tgSize) {
                localMax = max(localMax, fabs(float(x[base + c])));
            }
            float sgMax = simd_max(localMax);
            if (lane == 0u) shared[simd_id] = sgMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float m = shared[0];
                for (uint s = 1u; s < numSG; ++s) m = max(m, shared[s]);
                shared[0] = max(m, sqrt(eps));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float scale = shared[0];

            float localSum = 0.0f;
            for (uint c = tid; c < width; c += tgSize) {
                float v = float(x[base + c]) / scale;
                localSum = fma(v, v, localSum);
            }
            float sgSum = simd_sum(localSum);
            if (lane == 0u) shared[simd_id] = sgSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < numSG; ++s) total += shared[s];
                shared[0] = rsqrt(total / float(width) + eps / (scale * scale));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float factor = shared[0];

            for (uint c = tid; c < width; c += tgSize) {
                float out = (float(x[base + c]) / scale) * factor * gain[c];
                y[base + c] = half(clamp(out, -65504.0f, 65504.0f));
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
                for (uint i = lane; i < halfD; i += 32u) {
                    float angle = pos / pow(theta, float(i) / float(halfD));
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

        kernel void compact_causal_attention_f16(
            device const half *q [[buffer(0)]],
            device const half *k [[buffer(1)]],
            device const half *v [[buffer(2)]],
            device const half *kCache [[buffer(3)]],
            device const half *vCache [[buffer(4)]],
            device const float *unusedKScales [[buffer(5)]],
            device const float *unusedVScales [[buffer(6)]],
            device half *y [[buffer(7)]],
            constant uint *p [[buffer(8)]],
            uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint heads = p[0], kvHeads = p[1], d = p[2], span = p[3], start = p[4];
            uint n = kvHeads * d;
            uint head = group % heads;
            uint row = group / heads;
            uint kv = (head / (heads / kvHeads)) * d;
            uint base = group * d;

            float acc[8] = {0.0f};
            float high = -INFINITY, sum = 0.0f, scale = rsqrt(float(d));
            uint end = start + row + 1u;
            uint first = end > span ? end - span : 0u;
            for (uint t = first; t < end; ++t) {
                bool old = t < start;
                uint localRow = old ? (t % span) : (t - start);
                uint offset = localRow * n + kv;
                float partial = 0.0f;
                for (uint c = lane; c < d; c += 32u) {
                    float key = float(old ? kCache[offset + c] : k[offset + c]);
                    partial = fma(float(q[base + c]) * scale, key, partial);
                }
                float dot = simd_sum(partial);
                float next = max(high, dot);
                float a = exp(high - next), b = exp(dot - next);
                for (uint c = lane; c < d; c += 32u) {
                    float val = float(old ? vCache[offset + c] : v[offset + c]);
                    acc[c >> 5u] = acc[c >> 5u] * a + val * b;
                }
                sum = sum * a + b;
                high = next;
            }
            for (uint c = lane; c < d; c += 32u) {
                y[base + c] = half(clamp(acc[c >> 5u] / sum, -65504.0f, 65504.0f));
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
            for (uint t = first; t < end; ++t) {
                bool old = t < start;
                uint localRow = old ? (t % span) : (t - start);
                uint offset = localRow * n + kv;
                float ks = old ? kScales[localRow * kvHeads + kvHead] : 1.0f;
                float vs = old ? vScales[localRow * kvHeads + kvHead] : 1.0f;
                float partial = 0.0f;
                for (uint c = lane; c < d; c += 32u) {
                    float key = old ? float(kCache[offset + c]) * ks : float(k[offset + c]);
                    partial = fma(float(q[base + c]) * scale, key, partial);
                }
                float dot = simd_sum(partial);
                float next = max(high, dot);
                float a = exp(high - next), b = exp(dot - next);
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

            float acc[8] = {0.0f};
            float high = -INFINITY, sum = 0.0f, scale = rsqrt(float(d));
            for (uint t = tBegin; t < tEnd; ++t) {
                bool old = t < start;
                uint localRow = old ? (t % span) : 0u;
                uint offset = localRow * n + kv;
                float partial = 0.0f;
                for (uint c = lane; c < d; c += 32u) {
                    float key = float(old ? kCache[offset + c] : k[kv + c]);
                    partial = fma(float(q[qBase + c]) * scale, key, partial);
                }
                float dot = simd_sum(partial);
                float next = max(high, dot);
                float a = exp(high - next), b = exp(dot - next);
                for (uint c = lane; c < d; c += 32u) {
                    float val = float(old ? vCache[offset + c] : v[kv + c]);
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
                float dot = simd_sum(partial);
                float next = max(high, dot);
                float a = exp(high - next), b = exp(dot - next);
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
            constant uint *p [[buffer(3)]],
            uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint d = p[2], splits = p[6];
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
        // Copy live prefix (when growing, length <= old span because sliding layers allocate up to window).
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
            // Sliding window already evicted positions older than `length - retainedMax`.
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
