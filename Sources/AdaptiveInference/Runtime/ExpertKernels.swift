import Foundation

/// All scratch is per submission. Expert offsets are in Float32 elements
/// relative to a single immutable bank. No dispatch visits an unselected MLP.
enum ExpertKernel: String, CaseIterable, Sendable {
    case logits = "adaptive_moe_logits"
    case select = "adaptive_moe_select"
    case expand = "adaptive_moe_expand"
    case reduce = "adaptive_moe_reduce"
    case cluster = "adaptive_moe_cluster"
    case expandGrouped = "adaptive_moe_expand_grouped"
    case downGrouped = "adaptive_moe_down_grouped"
    case combine = "adaptive_moe_combine"
    case join = "adaptive_moe_join"

    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        struct Shape {
            uint rows, width, output, experts;
            uint k, hidden, channels, lanes;
            uint sg, pad0, pad1, pad2;
        };
        struct Expert {
            uint up, gate, down, hidden, activation;
        };
        struct DispatchArgs {
            uint x, y, z;
        };

        inline uint input_index(constant Shape &p, uint row, uint c) {
            return p.channels ? c * p.rows + row : row * p.width + c;
        }
        inline float checked(float value, device atomic_uint *invalid) {
            if (isfinite(value)) return value;
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            return 0.0f;
        }

        // Match the host's ordered dot product for discrete top-k choices.
        kernel void adaptive_moe_logits(
            constant Shape &p [[buffer(0)]], device atomic_uint *invalid [[buffer(1)]],
            device const float *x [[buffer(2)]], device const float *w [[buffer(3)]],
            device float *scores [[buffer(4)]], uint i [[thread_position_in_grid]]) {
            uint row = i / p.experts, offset = (i % p.experts) * p.width;
            float v = 0.0f;
            for (uint c = 0; c < p.width; ++c)
                v = fma(x[input_index(p, row, c)], w[offset + c], v);
            scores[i] = checked(v, invalid);
        }

        kernel void adaptive_moe_select(
            constant Shape &p [[buffer(0)]], device atomic_uint *invalid [[buffer(1)]],
            device float *scores [[buffer(2)]], device uint *ids [[buffer(3)]],
            device float *mass [[buffer(4)]], uint row [[thread_position_in_grid]]) {
            uint base = row * p.experts, start = row * p.k;
            float high = 0.0f, total = 0.0f;
            for (uint j = 0; j < p.k; ++j) {
                uint id = 0;
                float best = -INFINITY;
                for (uint e = 0; e < p.experts; ++e) {
                    float v = scores[base + e];
                    if (v > best) { id = e; best = v; }
                }
                scores[base + id] = -INFINITY;
                if (j == 0) high = best;
                float a = exp(best - high);
                total += a;
                ids[start + j] = id;
                mass[start + j] = a;
            }
            for (uint j = 0; j < p.k; ++j)
                mass[start + j] = checked(mass[start + j] / total, invalid);
        }

        inline float activate(float v, uint kind) {
            if (kind == 1) return max(v, 0.0f);
            if (kind == 2) return 0.5f * v * (1.0f + tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
            float e = exp(-abs(v));
            return v >= 0.0f ? v / (1.0f + e) : v * e / (1.0f + e);
        }

        // sg simdgroups per threadgroup, one output channel per simdgroup,
        // with alignment-guarded float4 vectorization for fair M4 bandwidth.
        kernel void adaptive_moe_expand(
            constant Shape &p [[buffer(0)]], device atomic_uint *invalid [[buffer(1)]],
            device const float *x [[buffer(2)]], device const float *w [[buffer(3)]],
            device const Expert *experts [[buffer(4)]], device const uint *ids [[buffer(5)]],
            device float *expanded [[buffer(6)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint i = tgid * p.sg + simd_id;
            uint total = p.rows * p.k * p.hidden;
            if (i >= total) return;
            uint slot = i / p.hidden, h = i % p.hidden, row = slot / p.k;
            Expert b = experts[ids[slot]];
            if (h >= b.hidden) return;
            bool hasGate = (b.gate != 0xffffffffu);
            uint upRow = b.up + h * p.width;
            uint gateRow = hasGate ? (b.gate + h * p.width) : 0u;
            float u = 0.0f, v = 0.0f;
            if (p.channels == 0u && (p.width & 3u) == 0u && (upRow & 3u) == 0u
                && (!hasGate || (gateRow & 3u) == 0u)) {
                uint vecK = p.width >> 2u;
                device const float4 *x4 = (device const float4 *)(x + row * p.width);
                device const float4 *u4 = (device const float4 *)(w + upRow);
                device const float4 *g4 = hasGate ? (device const float4 *)(w + gateRow) : u4;
                for (uint c = lane; c < vecK; c += p.lanes) {
                    float4 t = x4[c];
                    u += dot(t, u4[c]);
                    if (hasGate) v += dot(t, g4[c]);
                }
            } else {
                for (uint c = lane; c < p.width; c += p.lanes) {
                    float t = x[input_index(p, row, c)];
                    u = fma(t, w[upRow + c], u);
                    if (hasGate) v = fma(t, w[gateRow + c], v);
                }
            }
            u = simd_sum(u);
            v = hasGate ? simd_sum(v) : 0.0f;
            if (lane == 0u) {
                u = checked(u, invalid);
                v = hasGate ? checked(v, invalid) : 0.0f;
                float y = hasGate ? u * activate(v, b.activation) : activate(u, b.activation);
                expanded[i] = checked(y, invalid);
            }
        }

        // A single owner reduces all selected experts. No atomic scatters or
        // padded [tokens, experts, output] tensor are required.
        kernel void adaptive_moe_reduce(
            constant Shape &p [[buffer(0)]], device atomic_uint *invalid [[buffer(1)]],
            device const float *x [[buffer(2)]], device const float *w [[buffer(3)]],
            device const Expert *experts [[buffer(4)]], device const uint *ids [[buffer(5)]],
            device const float *mass [[buffer(6)]], device const float *expanded [[buffer(7)]],
            device float *y [[buffer(8)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint i = tgid * p.sg + simd_id;
            if (i >= p.rows * p.output) return;
            uint row = i / p.output, out = i % p.output;
            float value = 0.0f;
            for (uint j = 0u; j < p.k; ++j) {
                uint slot = row * p.k + j;
                Expert b = experts[ids[slot]];
                float v = 0.0f;
                if (b.hidden == 0u) {
                    uint wRow = b.up + out * p.width;
                    if (p.channels == 0u && (p.width & 3u) == 0u && (wRow & 3u) == 0u) {
                        uint vecK = p.width >> 2u;
                        device const float4 *x4 = (device const float4 *)(x + row * p.width);
                        device const float4 *w4 = (device const float4 *)(w + wRow);
                        for (uint c = lane; c < vecK; c += p.lanes) v += dot(x4[c], w4[c]);
                    } else {
                        for (uint c = lane; c < p.width; c += p.lanes)
                            v = fma(x[input_index(p, row, c)], w[wRow + c], v);
                    }
                } else {
                    uint wRow = b.down + out * b.hidden;
                    uint eBase = slot * p.hidden;
                    if ((b.hidden & 3u) == 0u && (p.hidden & 3u) == 0u && (wRow & 3u) == 0u) {
                        uint vecH = b.hidden >> 2u;
                        device const float4 *e4 = (device const float4 *)(expanded + eBase);
                        device const float4 *w4 = (device const float4 *)(w + wRow);
                        for (uint c = lane; c < vecH; c += p.lanes) v += dot(e4[c], w4[c]);
                    } else {
                        for (uint c = lane; c < b.hidden; c += p.lanes)
                            v = fma(expanded[eBase + c], w[wRow + c], v);
                    }
                }
                value += simd_sum(v) * mass[slot];
            }
            if (lane == 0u) y[i] = checked(value, invalid);
        }

        // The channel-major shared output is consumed as is. Only this
        // kernel writes the unpublished sparse result after both fences.
        kernel void adaptive_moe_join(
            constant Shape &p [[buffer(0)]], device atomic_uint *invalid [[buffer(1)]],
            device const float *dense [[buffer(2)]], device float *y [[buffer(3)]],
            uint i [[thread_position_in_grid]]) {
            uint j = p.channels ? (i % p.output) * p.rows + (i / p.output) : i;
            y[i] = checked(y[i] + dense[j], invalid);
        }

        // Single-threadgroup GPU counting sort + prefix scan + indirect dispatch
        // args for lossless expert-clustered execution. Zero CPU synchronization.
        kernel void adaptive_moe_cluster(
            constant Shape &p [[buffer(0)]],
            device const Expert *experts [[buffer(1)]],
            device const uint *ids [[buffer(2)]],
            device atomic_uint *expertCounts [[buffer(3)]],
            device uint *expertOffsets [[buffer(4)]],
            device atomic_uint *writeCursor [[buffer(5)]],
            device uint *sortedSlots [[buffer(6)]],
            device uint *activeExperts [[buffer(7)]],
            device ulong *activeMeta [[buffer(8)]],
            device DispatchArgs *indirectArgs [[buffer(9)]],
            uint tid [[thread_position_in_threadgroup]],
            uint tcount [[threads_per_threadgroup]]) {
            uint slots = p.rows * p.k;
            for (uint e = tid; e < p.experts; e += tcount) {
                atomic_store_explicit(&expertCounts[e], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device);

            for (uint s = tid; s < slots; s += tcount) {
                uint e = ids[s];
                atomic_fetch_add_explicit(&expertCounts[e], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device);

            if (tid == 0u) {
                uint prefix = 0u;
                uint unique = 0u;
                ulong uniqueElems = 0ul;
                for (uint e = 0u; e < p.experts; ++e) {
                    uint c = atomic_load_explicit(&expertCounts[e], memory_order_relaxed);
                    expertOffsets[e] = prefix;
                    atomic_store_explicit(&writeCursor[e], prefix, memory_order_relaxed);
                    if (c > 0u) {
                        activeExperts[unique] = e;
                        unique += 1u;
                        prefix += c;
                        Expert b = experts[e];
                        if (b.hidden == 0u) {
                            uniqueElems += ulong(p.output) * ulong(p.width);
                        } else if (b.gate == 0xffffffffu) {
                            uniqueElems += ulong(b.hidden) * ulong(p.width)
                                + ulong(p.output) * ulong(b.hidden);
                        } else {
                            uniqueElems += 2ul * ulong(b.hidden) * ulong(p.width)
                                + ulong(p.output) * ulong(b.hidden);
                        }
                    }
                }
                expertOffsets[p.experts] = prefix;
                activeMeta[0] = ulong(unique);
                activeMeta[1] = uniqueElems;
                indirectArgs[0] = DispatchArgs{ (p.hidden + p.sg - 1u) / p.sg, unique, 1u };
                indirectArgs[1] = DispatchArgs{ (p.output + p.sg - 1u) / p.sg, unique, 1u };
            }
            threadgroup_barrier(mem_flags::mem_device);

            for (uint s = tid; s < slots; s += tcount) {
                uint e = ids[s];
                uint pos = atomic_fetch_add_explicit(&writeCursor[e], 1u, memory_order_relaxed);
                sortedSlots[pos] = s;
            }
        }

        // Indirectly dispatched only for active experts (grid.y = uniqueExperts,
        // sg simdgroups/TG along hidden). Loads each float4 weight ONCE per tile
        // of up to 8 coactivated tokens sharing that expert.
        kernel void adaptive_moe_expand_grouped(
            constant Shape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const float *x [[buffer(2)]],
            device const float *w [[buffer(3)]],
            device const Expert *experts [[buffer(4)]],
            device const uint *expertOffsets [[buffer(5)]],
            device const uint *sortedSlots [[buffer(6)]],
            device const uint *activeExperts [[buffer(7)]],
            device float *expanded [[buffer(8)]],
            uint2 tgPos [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint h = tgPos.x * p.sg + simd_id;
            uint e = activeExperts[tgPos.y];
            Expert b = experts[e];
            if (h >= b.hidden) return;
            uint off = expertOffsets[e];
            uint m = expertOffsets[e + 1u] - off;
            bool hasGate = (b.gate != 0xffffffffu);
            uint upRow = b.up + h * p.width;
            uint gateRow = hasGate ? (b.gate + h * p.width) : 0u;
            bool useVec = (p.channels == 0u && (p.width & 3u) == 0u && (upRow & 3u) == 0u
                && (!hasGate || (gateRow & 3u) == 0u));

            for (uint base = 0u; base < m; base += 8u) {
                uint tileM = min(8u, m - base);
                uint s[8];
                uint r[8];
                float u[8];
                float v[8];
                for (uint t = 0u; t < tileM; ++t) {
                    s[t] = sortedSlots[off + base + t];
                    r[t] = s[t] / p.k;
                    u[t] = 0.0f;
                    v[t] = 0.0f;
                }
                if (useVec) {
                    uint vecK = p.width >> 2u;
                    device const float4 *u4 = (device const float4 *)(w + upRow);
                    device const float4 *g4 = hasGate ? (device const float4 *)(w + gateRow) : u4;
                    device const float4 *x4 = (device const float4 *)x;
                    for (uint c = lane; c < vecK; c += p.lanes) {
                        float4 wu = u4[c];
                        float4 wg = hasGate ? g4[c] : float4(0.0f);
                        for (uint t = 0u; t < tileM; ++t) {
                            float4 xt = x4[r[t] * vecK + c];
                            u[t] += dot(xt, wu);
                            if (hasGate) v[t] += dot(xt, wg);
                        }
                    }
                } else {
                    for (uint c = lane; c < p.width; c += p.lanes) {
                        float wu = w[upRow + c];
                        float wg = hasGate ? w[gateRow + c] : 0.0f;
                        for (uint t = 0u; t < tileM; ++t) {
                            float xt = x[input_index(p, r[t], c)];
                            u[t] = fma(xt, wu, u[t]);
                            if (hasGate) v[t] = fma(xt, wg, v[t]);
                        }
                    }
                }
                for (uint t = 0u; t < tileM; ++t) {
                    float su = simd_sum(u[t]);
                    float sv = hasGate ? simd_sum(v[t]) : 0.0f;
                    if (lane == 0u) {
                        su = checked(su, invalid);
                        sv = hasGate ? checked(sv, invalid) : 0.0f;
                        float outVal = hasGate ? su * activate(sv, b.activation) : activate(su, b.activation);
                        expanded[s[t] * p.hidden + h] = checked(outVal, invalid);
                    }
                }
            }
        }

        // Indirectly dispatched only for active experts (grid.y = uniqueExperts,
        // sg simdgroups/TG along output). Writes per-slot output so deterministic
        // slot-order combination happens without atomics.
        kernel void adaptive_moe_down_grouped(
            constant Shape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const float *x [[buffer(2)]],
            device const float *w [[buffer(3)]],
            device const Expert *experts [[buffer(4)]],
            device const uint *expertOffsets [[buffer(5)]],
            device const uint *sortedSlots [[buffer(6)]],
            device const uint *activeExperts [[buffer(7)]],
            device const float *expanded [[buffer(8)]],
            device float *slotOut [[buffer(9)]],
            uint2 tgPos [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint out = tgPos.x * p.sg + simd_id;
            if (out >= p.output) return;
            uint e = activeExperts[tgPos.y];
            Expert b = experts[e];
            uint off = expertOffsets[e];
            uint m = expertOffsets[e + 1u] - off;
            bool isLinear = (b.hidden == 0u);
            uint wRow = isLinear ? (b.up + out * p.width) : (b.down + out * b.hidden);
            uint cols = isLinear ? p.width : b.hidden;
            bool useVec = isLinear
                ? (p.channels == 0u && (p.width & 3u) == 0u && (wRow & 3u) == 0u)
                : ((b.hidden & 3u) == 0u && (p.hidden & 3u) == 0u && (wRow & 3u) == 0u);

            for (uint base = 0u; base < m; base += 8u) {
                uint tileM = min(8u, m - base);
                uint s[8];
                uint r[8];
                float acc[8];
                for (uint t = 0u; t < tileM; ++t) {
                    s[t] = sortedSlots[off + base + t];
                    r[t] = s[t] / p.k;
                    acc[t] = 0.0f;
                }
                if (useVec) {
                    uint vecC = cols >> 2u;
                    device const float4 *w4 = (device const float4 *)(w + wRow);
                    device const float4 *act4 = isLinear ? (device const float4 *)x : (device const float4 *)expanded;
                    uint rowStride4 = isLinear ? (p.width >> 2u) : (p.hidden >> 2u);
                    for (uint c = lane; c < vecC; c += p.lanes) {
                        float4 wv = w4[c];
                        for (uint t = 0u; t < tileM; ++t) {
                            uint rIdx = isLinear ? r[t] : s[t];
                            acc[t] += dot(act4[rIdx * rowStride4 + c], wv);
                        }
                    }
                } else {
                    for (uint c = lane; c < cols; c += p.lanes) {
                        float wv = w[wRow + c];
                        for (uint t = 0u; t < tileM; ++t) {
                            float act = isLinear ? x[input_index(p, r[t], c)] : expanded[s[t] * p.hidden + c];
                            acc[t] = fma(act, wv, acc[t]);
                        }
                    }
                }
                for (uint t = 0u; t < tileM; ++t) {
                    float sv = simd_sum(acc[t]);
                    if (lane == 0u) {
                        slotOut[s[t] * p.output + out] = checked(sv, invalid);
                    }
                }
            }
        }

        // Deterministic slot-order weighted sum across top-k experts per row.
        kernel void adaptive_moe_combine(
            constant Shape &p [[buffer(0)]],
            device atomic_uint *invalid [[buffer(1)]],
            device const float *slotOut [[buffer(2)]],
            device const float *mass [[buffer(3)]],
            device float *y [[buffer(4)]],
            uint i [[thread_position_in_grid]]) {
            uint row = i / p.output;
            uint out = i % p.output;
            float value = 0.0f;
            uint slotBase = row * p.k;
            for (uint j = 0u; j < p.k; ++j) {
                uint slot = slotBase + j;
                value += slotOut[slot * p.output + out] * mass[slot];
            }
            y[i] = checked(value, invalid);
        }
        """
}
