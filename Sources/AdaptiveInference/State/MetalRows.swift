import Foundation
import Metal
import MetalPerformanceShaders

/// Row operators that can share one immutable parameter allocation across
/// prompt tiles, tails, single tokens and concurrent sessions.
struct MetalRows: Sendable {
    private enum Kernel: String, CaseIterable {
        case lookup = "adaptive_gather_rows"
        case vector = "adaptive_projection_vector"
        case finite = "adaptive_projection_finite"
        case activation = "adaptive_row_activation"
        case norm = "adaptive_group_norm"
        case slice = "adaptive_row_slice"
        case join = "adaptive_join_channels"
        case reduction = "adaptive_row_reduction"

        var simd: Bool { self == .vector || self == .norm || self == .reduction }
    }
    struct Weight: Sendable {
        let storage: MetalAllocation
        var buffer: any MTLBuffer { storage.buffer }
        let rows, columns: Int
    }
    private let weights: [String: Weight]
    private let pipelines: [Kernel: any MTLComputePipelineState]
    /// Qualified production routes can disable per-matmul full-tensor finite sweeps.
    let strictFiniteCheck: Bool

    static func supports(_ kernel: TensorProgram.Step.Kernel) -> Bool {
        switch kernel {
        case .unary(.erf), .unary(.gelu): false
        case .gather, .projection, .bias, .normalize, .silu, .relu, .sigmoid, .identity, .slice,
            .leakyRelu, .mean, .softmax, .unary, .concatenate: true
        default: false
        }
    }

    init(_ metal: MetalExecutor, weights: [String: Weight], strictFiniteCheck: Bool = true) throws {
        let functions = try metal.sequencePipelines(Kernel.allCases, source: Self.source)
        for (kernel, pipeline) in functions where kernel.simd {
            guard pipeline.threadExecutionWidth == 32, pipeline.maxTotalThreadsPerThreadgroup >= 32 else {
                throw AdmissionFailure.unavailable
            }
        }
        self.weights = weights
        self.strictFiniteCheck = strictFiniteCheck
        pipelines = functions
    }

    func encode(
        _ batch: SequenceBatch, kernel: TensorProgram.Step.Kernel, inputs: [ResidentTensor]
    ) throws -> ResidentTensor {
        guard let x = inputs.first else { throw AdaptiveError("missing row input") }
        func parameter(_ name: String) throws -> Weight {
            guard let w = weights[name] else { throw AdaptiveError("missing resident parameter") }
            return w
        }
        func output(_ width: Int) throws -> ResidentTensor {
            try require(width > 0 && width <= Int(UInt32.max) / x.rows, "oversized resident tensor")
            return try ResidentTensor(rows: x.rows, columns: width, order: .rows, metal: batch.metal)
        }
        func dispatch(
            _ op: Kernel, _ count: Int, _ buffers: [any MTLBuffer], _ shape: [UInt32]
        ) throws {
            guard let pipeline = pipelines[op], let encoder = batch.command.makeComputeCommandEncoder() else {
                throw AdaptiveError("missing resident operator encoder")
            }
            encoder.setComputePipelineState(pipeline)
            for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
            encoder.setBuffer(batch.invalid, offset: 0, index: 6)
            shape.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 7) }
            let size = MTLSize(width: count, height: 1, depth: 1)
            if op.simd {
                encoder.dispatchThreadgroups(size, threadsPerThreadgroup: .init(width: 32, height: 1, depth: 1))
            } else {
                encoder.dispatchThreads(
                    size, threadsPerThreadgroup: .init(
                        width: min(128, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            }
            encoder.endEncoding()
        }
        switch kernel {
        case .identity: return x
        case .gather(let name):
            let table = try parameter(name)
            try require(x.columns == 1 && table.rows <= 1 << 24, "invalid Metal lookup table")
            let y = try output(table.columns)
            try dispatch(
                .lookup, y.rows * y.columns, [x.buffer, table.buffer, y.buffer],
                [UInt32(table.rows), UInt32(table.columns)])
            return y
        case .projection(let name):
            let w = try parameter(name)
            try require(w.columns == x.columns, "invalid projection geometry")
            let y = try output(w.rows)
            if x.rows == 1 {
                // Multi-row SIMD GEMV: 4 simdgroups/threadgroup share `x` in L1
                // and vectorize loads with float4.
                guard let pipeline = pipelines[.vector], let encoder = batch.command.makeComputeCommandEncoder() else {
                    throw AdaptiveError("missing vector projection encoder")
                }
                let lanes = pipeline.threadExecutionWidth
                let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / lanes))
                let shape = [UInt32(x.columns), UInt32(w.rows), UInt32(simdGroups)]
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(x.buffer, offset: 0, index: 0)
                encoder.setBuffer(w.buffer, offset: 0, index: 1)
                encoder.setBuffer(y.buffer, offset: 0, index: 2)
                encoder.setBuffer(batch.invalid, offset: 0, index: 6)
                shape.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 7) }
                encoder.dispatchThreadgroups(
                    MTLSize(width: (w.rows + simdGroups - 1) / simdGroups, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: lanes * simdGroups, height: 1, depth: 1))
                encoder.endEncoding()
            } else {
                // A compact row stride is legal for Float. Keep the weight
                // in [out, in] order for both MPS and the single-token kernel.
                func matrix(_ buffer: any MTLBuffer, _ rows: Int, _ columns: Int) -> MPSMatrix {
                    let descriptor = MPSMatrixDescriptor(
                        rows: rows, columns: columns, rowBytes: columns * 4, dataType: .float32)
                    return MPSMatrix(buffer: buffer, descriptor: descriptor)
                }
                let op = MPSMatrixMultiplication(
                    device: batch.metal.device, transposeLeft: false, transposeRight: true,
                    resultRows: x.rows, resultColumns: w.rows, interiorColumns: x.columns, alpha: 1, beta: 0)
                op.encode(
                    commandBuffer: batch.command, leftMatrix: matrix(x.buffer, x.rows, x.columns),
                    rightMatrix: matrix(w.buffer, w.rows, w.columns), resultMatrix: matrix(y.buffer, y.rows, y.columns))
                if strictFiniteCheck {
                    try dispatch(.finite, y.rows * y.columns, [y.buffer], [0])
                }
            }
            return y
        case .slice(let first, let count):
            let y = try output(count)
            try dispatch(
                .slice, x.rows * count, [x.buffer, y.buffer],
                [UInt32(x.columns), UInt32(first), UInt32(count)])
            return y
        case .concatenate:
            let width = inputs.reduce(0) { $0 + $1.columns }
            let y = try output(width)
            var start = 0
            for value in inputs {
                try dispatch(
                    .join, value.rows * value.columns, [value.buffer, y.buffer],
                    [UInt32(value.columns), UInt32(width), UInt32(start)])
                start += value.columns
            }
            return y
        case .mean, .softmax, .unary(.logSoftmax):
            let y = try output(kernel == .mean ? 1 : x.columns)
            let mode: UInt32 = kernel == .mean ? 0 : (kernel == .softmax ? 1 : 2)
            try dispatch(.reduction, x.rows, [x.buffer, y.buffer], [UInt32(x.columns), mode])
            return y
        case .normalize(let kind, let gain, let bias, let epsilon):
            let scale = try parameter(gain), offset = try bias.map { try parameter($0) }
            let y = try output(x.columns)
            try dispatch(
                .norm, x.rows * (x.columns / scale.columns),
                [x.buffer, scale.buffer, offset?.buffer ?? scale.buffer, y.buffer],
                [UInt32(scale.columns), kind == .layerNorm ? 1 : 0, offset == nil ? 0 : 1, epsilon.bitPattern])
            return y
        case .silu, .relu, .sigmoid, .bias, .leakyRelu, .unary:
            let operation: UInt32
            var bias = x.buffer
            var slope: Float = 0
            switch kernel {
            case .bias(let name):
                operation = 0
                bias = try parameter(name).buffer
            case .silu: operation = 1
            case .relu: operation = 2
            case .sigmoid: operation = 3
            case .leakyRelu(let alpha):
                operation = 4
                slope = alpha
            case .unary(.tanh): operation = 5
            case .unary(.geluTanh): operation = 6
            case .unary(.negate): operation = 7
            case .unary(.absolute): operation = 8
            case .unary(.exp): operation = 9
            case .unary(.log): operation = 10
            case .unary(.sqrt): operation = 11
            case .unary(.reciprocal): operation = 12
            default: throw AdaptiveError("unsupported resident activation")
            }
            let y = try output(x.columns)
            try dispatch(
                .activation, x.rows * x.columns, [x.buffer, bias, y.buffer],
                [UInt32(x.columns), operation, slope.bitPattern])
            return y
        default: throw AdaptiveError("unsupported resident row operator")
        }
    }

    private static let source = """
        #include <metal_stdlib>
        using namespace metal;

        inline void require_finite(float v, device atomic_uint *invalid) {
            if (!isfinite(v)) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        }

        kernel void adaptive_gather_rows(
            device const float *ids [[buffer(0)]], device const float *table [[buffer(1)]],
            device float *y [[buffer(2)]], device atomic_uint *invalid [[buffer(6)]],
            constant uint *p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
            uint width=p[1];
            float index=ids[i/width], count=float(p[0]);
            if (!isfinite(index) || index < -count || index >= count || index != trunc(index)) {
                atomic_store_explicit(invalid, 1u, memory_order_relaxed);
                y[i]=0.0f;
                return;
            }
            uint row=uint(index < 0.0f ? index+count : index);
            y[i]=table[row*width + i%width];
        }

        kernel void adaptive_projection_vector(
            device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
            device float *y [[buffer(2)]], device atomic_uint *invalid [[buffer(6)]],
            constant uint *p [[buffer(7)]], uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]]) {
            uint k = p[0], n = p[1], groupsPerTG = p[2];
            uint row = tgid * groupsPerTG + simd_id;
            if (row >= n) return;
            uint base = row * k;
            float sum = 0.0f;
            uint vecK = k & ~3u;
            for (uint j = lane * 4u; j < vecK; j += lanes * 4u) {
                float4 xv = float4(x[j], x[j + 1u], x[j + 2u], x[j + 3u]);
                float4 wv = float4(w[base + j], w[base + j + 1u], w[base + j + 2u], w[base + j + 3u]);
                sum += dot(xv, wv);
            }
            for (uint j = vecK + lane; j < k; j += lanes) {
                sum = fma(x[j], w[base + j], sum);
            }
            float result = simd_sum(sum);
            if (lane == 0u) {
                require_finite(result, invalid);
                y[row] = result;
            }
        }

        kernel void adaptive_projection_finite(
            device const float *y [[buffer(0)]], device atomic_uint *invalid [[buffer(6)]],
            uint i [[thread_position_in_grid]]) {
            require_finite(y[i], invalid);
        }

        kernel void adaptive_row_slice(
            device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
            constant uint *p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
            y[i] = x[(i/p[2])*p[0]+p[1]+i%p[2]];
        }

        kernel void adaptive_join_channels(
            device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
            constant uint *p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
            y[(i/p[0])*p[1]+p[2]+i%p[0]] = x[i];
        }

        kernel void adaptive_row_reduction(
            device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
            device atomic_uint *invalid [[buffer(6)]], constant uint *p [[buffer(7)]],
            uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
            uint width=p[0], base=row*width;
            float total=0.0f;
            if (p[1]==0) {
                for (uint j=lane; j<width; j+=32) total+=x[base+j]/float(width);
                float mean=simd_sum(total);
                if (lane==0) {
                    require_finite(mean,invalid);
                    y[row]=mean;
                }
                return;
            }
            float high=x[base];
            for (uint j=lane; j<width; j+=32) high=max(high,x[base+j]);
            high=simd_max(high);
            for (uint j=lane; j<width; j+=32) total+=exp(x[base+j]-high);
            total=simd_sum(total);
            float logTotal=p[1]==2?log(total):0.0f;
            for (uint j=lane; j<width; j+=32) {
                float v=x[base+j]-high;
                float answer=p[1]==2?v-logTotal:exp(v)/total;
                require_finite(answer,invalid);
                y[base+j]=answer;
            }
        }

        kernel void adaptive_row_activation(
            device const float *x [[buffer(0)]], device const float *b [[buffer(1)]],
            device float *y [[buffer(2)]], device atomic_uint *invalid [[buffer(6)]],
            constant uint *p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
            float v=x[i], result;
            switch (p[1]) {
                case 0: result=v+b[i%p[0]]; break;
                case 1:
                case 3: {
                    float e=exp(-fabs(v));
                    float probability=(v>=0.0f?1.0f:e)/(1.0f+e);
                    result=p[1]==1?v*probability:probability;
                    break;
                }
                case 2: result=max(v,0.0f); break;
                case 4: result=v>=0.0f?v:v*as_type<float>(p[2]); break;
                case 5: result=tanh(v); break;
                case 6: result=0.5f*v*(1.0f+tanh(0.7978845608f*(v+0.044715f*v*v*v))); break;
                case 7: result=-v; break;
                case 8: result=fabs(v); break;
                case 9: result=exp(v); break;
                case 10: result=log(v); break;
                case 11: result=sqrt(v); break;
                default: result=1.0f/v; break;
            }
            require_finite(result,invalid);
            y[i]=result;
        }

        kernel void adaptive_group_norm(
            device const float *x [[buffer(0)]], device const float *gain [[buffer(1)]],
            device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
            device atomic_uint *invalid [[buffer(6)]], constant uint *p [[buffer(7)]],
            uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
            uint width=p[0], base=row*width;
            float mean=0.0f;
            if (p[1]) {
                for (uint j=lane; j<width; j+=32) mean+=x[base+j];
                mean=simd_sum(mean)/float(width);
            }
            float sum=0.0f;
            for (uint j=lane; j<width; j+=32) {
                float v=x[base+j]-mean;
                sum+=v*v;
            }
            float variance=simd_sum(sum)/float(width);
            require_finite(variance,invalid);
            float inverse=rsqrt(variance+as_type<float>(p[3]));
            for (uint j=lane; j<width; j+=32) {
                float v=(x[base+j]-mean)*inverse*gain[j]+(p[2]?bias[j]:0.0f);
                require_finite(v,invalid);
                y[base+j]=v;
            }
        }
        """
}
