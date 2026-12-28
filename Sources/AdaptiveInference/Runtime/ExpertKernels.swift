import Foundation

/// All scratch is per submission. Expert offsets are in Float32 elements
/// relative to a single immutable bank. No dispatch visits an unselected MLP.
enum ExpertKernel: String, CaseIterable, Sendable {
    case logits = "adaptive_moe_logits"
    case select = "adaptive_moe_select"
    case expand = "adaptive_moe_expand"
    case reduce = "adaptive_moe_reduce"
    case join = "adaptive_moe_join"

    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        struct Shape {
            uint rows, width, output, experts;
            uint k, hidden, channels, lanes;
        };
        struct Expert {
            uint up, gate, down, hidden, activation;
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

        // Exactly one SIMD group per active (row, slot, hidden channel).
        kernel void adaptive_moe_expand(
            constant Shape &p [[buffer(0)]], device atomic_uint *invalid [[buffer(1)]],
            device const float *x [[buffer(2)]], device const float *w [[buffer(3)]],
            device const Expert *experts [[buffer(4)]], device const uint *ids [[buffer(5)]],
            device float *expanded [[buffer(6)]],
            uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
            uint slot = i / p.hidden, h = i % p.hidden, row = slot / p.k;
            Expert b = experts[ids[slot]];
            if (h >= b.hidden) return;
            float u = 0.0f, v = 0.0f;
            for (uint c = lane; c < p.width; c += p.lanes) {
                float t = x[input_index(p, row, c)];
                u = fma(t, w[b.up + h * p.width + c], u);
                if (b.gate != 0xffffffffu) v = fma(t, w[b.gate + h * p.width + c], v);
            }
            u = simd_sum(u);
            v = simd_sum(v);
            if (lane == 0) {
                u = checked(u, invalid);
                v = checked(v, invalid);
                float y = b.gate == 0xffffffffu ? activate(u, b.activation) : u * activate(v, b.activation);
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
            uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
            uint row = i / p.output, out = i % p.output;
            float value = 0.0f;
            for (uint j = 0; j < p.k; ++j) {
                uint slot = row * p.k + j;
                Expert b = experts[ids[slot]];
                float v = 0.0f;
                if (b.hidden == 0) {
                    for (uint c = lane; c < p.width; c += p.lanes)
                        v = fma(x[input_index(p, row, c)], w[b.up + out * p.width + c], v);
                } else {
                    for (uint c = lane; c < b.hidden; c += p.lanes)
                        v = fma(expanded[slot * p.hidden + c], w[b.down + out * b.hidden + c], v);
                }
                value += simd_sum(v) * mass[slot];
            }
            if (lane == 0) y[i] = checked(value, invalid);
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
        """
}
