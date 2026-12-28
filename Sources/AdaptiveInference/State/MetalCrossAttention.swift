import Foundation
import Metal

/// Read an immutable [source, K | V] activation in either published order.
/// No score matrix, KV concatenation or per-query repacking of source rows.
struct MetalCrossAttention: Sendable {
    private enum Kernel: String { case read = "adaptive_read_memory" }
    static let component = "cross-attention/metal"
    let metal: MetalExecutor
    private let pipeline: any MTLComputePipelineState

    static func isReady(_ metal: MetalExecutor) -> Bool {
        metal.pipelines.withLock { $0[Kernel.read.rawValue] != nil }
    }

    init(_ metal: MetalExecutor) throws {
        self.metal = metal
        let kernels = try metal.sequencePipelines([Kernel.read], source: Self.source)
        guard let kernel = kernels[.read], kernel.threadExecutionWidth == 32,
            kernel.maxTotalThreadsPerThreadgroup >= 32 else { throw AdmissionFailure.unavailable }
        pipeline = kernel
    }

    func read(
        query: Matrix, memory: ResidentTensor, geometry g: Attention, residual: Bool,
        traffic: inout TensorResidency
    ) throws -> StageActivation {
        try Task.checkCancellation()
        guard memory.buffer.device === metal.device, g.width <= 256, query.columns == g.queryWidth,
            g.kvWidth == memory.columns / 2, memory.columns.isMultiple(of: 2),
            query.elements.count <= Int(UInt32.max), memory.bytes / 4 <= Int(UInt32.max)
        else { throw AdaptiveError("invalid Metal encoder memory") }
        return try autoreleasepool {
            let input = try ResidentTensor(query, metal: metal)
            let output = try ResidentTensor(rows: query.rows, columns: query.columns, order: .rows, metal: metal)
            let batch = try SequenceBatch(metal)
            guard let dispatch = batch.command.makeComputeCommandEncoder() else {
                throw AdaptiveError("missing cross-attention encoder")
            }
            dispatch.setComputePipelineState(pipeline)
            dispatch.setBuffer(input.buffer, offset: 0, index: 0)
            dispatch.setBuffer(memory.buffer, offset: 0, index: 1)
            dispatch.setBuffer(output.buffer, offset: 0, index: 2)
            dispatch.setBuffer(batch.invalid, offset: 0, index: 3)
            let shape: [UInt32] = [
                UInt32(g.heads), UInt32(g.kvHeads), UInt32(g.width), UInt32(memory.rows),
                memory.order == .channels ? 1 : 0, residual ? 1 : 0,
            ]
            shape.withUnsafeBytes { dispatch.setBytes($0.baseAddress!, length: $0.count, index: 4) }
            dispatch.dispatchThreadgroups(
                .init(width: query.rows * g.heads, height: 1, depth: 1),
                threadsPerThreadgroup: .init(width: 32, height: 1, depth: 1))
            dispatch.endEncoding()
            try batch.finish()
            traffic.sequenceSubmissions += 1
            traffic.uploadedBytes += input.bytes
            return .device(ResidentResult(value: output, copied: false), .metal)
        }
    }

    // One SIMD group per (query, head). The running maximum stabilizes
    // softmax over the entire source. Check intermediates before publication.
    private static let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void adaptive_read_memory(
            device const float *query [[buffer(0)]], device const float *memory [[buffer(1)]],
            device float *result [[buffer(2)]], device atomic_uint *invalid [[buffer(3)]],
            constant uint *p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint heads=p[0], kHeads=p[1], width=p[2], keys=p[3], span=kHeads*width;
            uint channel=((group%heads)/(heads/kHeads))*width, base=group*width;
            uint stride=p[4] ? keys : 1;
            float acc[8]={0.0f}, high=-INFINITY, sum=0.0f, scale=rsqrt(float(width));
            for (uint t=0; t<keys; ++t) {
                uint k0=p[4] ? channel*keys+t : t*(2*span)+channel;
                float partial=0.0f;
                for (uint d=lane; d<width; d+=32)
                    partial+=(query[base+d]*scale)*memory[k0+d*stride];
                float score=simd_sum(partial);
                if (lane==0 && !isfinite(score)) atomic_store_explicit(invalid,1u,memory_order_relaxed);
                float next=max(high,score), a=exp(high-next), b=exp(score-next);
                for (uint d=lane; d<width; d+=32) {
                    float value=memory[k0+(span+d)*stride];
                    acc[d/32]=acc[d/32]*a+value*b;
                }
                high=next;
                sum=sum*a+b;
            }
            for (uint d=lane; d<width; d+=32) {
                float y=acc[d/32]/sum+(p[5] ? query[base+d] : 0.0f);
                if (!isfinite(y)) atomic_store_explicit(invalid,1u,memory_order_relaxed);
                result[base+d]=y;
            }
        }
        """
}
