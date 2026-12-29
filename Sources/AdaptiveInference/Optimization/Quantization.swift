import Foundation
import Metal

/// Persistent GPU-resident quantized weights backed by RAII `ResidentBufferLease`,
/// automatically releasing residency set entries on deallocation to prevent leaks.
public final class ResidentPackedWeights: @unchecked Sendable {
    public let rows, columns, bits, groupSize: Int
    private let bytesLease: ResidentBufferLease
    private let scalesLease: ResidentBufferLease
    var bytesBuffer: any MTLBuffer { bytesLease.buffer }
    var scalesBuffer: any MTLBuffer { scalesLease.buffer }
    private let executor: MetalExecutor

    public init(_ packed: PackedWeights, on executor: MetalExecutor) throws {
        self.rows = packed.rows
        self.columns = packed.columns
        self.bits = packed.bits
        self.groupSize = packed.groupSize
        self.executor = executor
        self.bytesLease = executor.leaseResident(try executor.copy(packed.bytes))
        self.scalesLease = executor.leaseResident(try executor.copy(packed.scales))
    }

    public func project(_ input: Matrix) throws -> Matrix {
        try autoreleasepool { try submit(input) }
    }

    public func projectHalf(_ input: HalfMatrix) async throws -> HalfMatrix {
        try await executor.mpp().projectQuantized(input, weights: self)
    }

    private func submit(_ input: Matrix) throws -> Matrix {
        try require(input.columns == columns, "packed projection dimensions")
        let count = try product([input.rows, rows])
        try require(max(count, rows * columns, input.elements.count) <= Int(UInt32.max), "Metal index overflow")
        let pipeline = try executor.compute("packed_linear_simd", source: PackedWeights.shader)
        let xPool = try executor.acquirePooledBuffer(bytes: try product([input.elements.count, 4]))
        _ = input.elements.withUnsafeBytes { memcpy(xPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let yPool = try executor.acquirePooledBuffer(bytes: try product([count, 4]))
        let command = try executor.commandBuffer()
        guard let enc = command.makeComputeCommandEncoder() else { throw AdaptiveError("no compute encoder") }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(xPool.buffer, offset: 0, index: 0)
        enc.setBuffer(bytesBuffer, offset: 0, index: 1)
        enc.setBuffer(scalesBuffer, offset: 0, index: 2)
        enc.setBuffer(yPool.buffer, offset: 0, index: 3)
        let lanes = pipeline.threadExecutionWidth
        let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, lanes)))
        var shape = SIMD4<UInt32>(
            UInt32(columns), UInt32(rows), UInt32(groupSize), UInt32(bits) | (UInt32(simdGroups) << 8))
        enc.setBytes(&shape, length: 16, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (rows + simdGroups - 1) / simdGroups, height: input.rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: lanes * simdGroups, height: 1, depth: 1))
        enc.endEncoding()
        xPool.markInFlight(on: command)
        yPool.markInFlight(on: command)
        try executor.finish(command)
        let data = UnsafeBufferPointer(start: yPool.buffer.contents().assumingMemoryBound(to: Float.self), count: count)
        return try withExtendedLifetime((xPool, yPool)) { try Matrix(rows: input.rows, columns: rows, Array(data)) }
    }
}

/// Symmetric group quantization. 4-bit values use two's complement, low nibble first.
/// The GPU kernel unpacks each value inside a SIMD-group reduction without a dense weight copy.
public struct PackedWeights: Sendable {
    public let rows, columns, bits, groupSize: Int
    public let bytes: [UInt8]
    public let scales: [Float]

    public init(_ weight: Matrix, bits: Int, groupSize: Int) throws {
        try require(
            (bits == 4 || bits == 8) && groupSize > 0 && groupSize <= weight.columns, "unsupported quantization"
        )
        let maximum = (1 << (bits - 1)) - 1
        var scales = [Float]()
        var bytes = [UInt8]()
        for row in 0..<weight.rows {
            for group in stride(from: 0, to: weight.columns, by: groupSize) {
                let lower = row * weight.columns + group
                let upper = lower + min(weight.columns - group, groupSize)
                let values = weight.elements[lower..<upper]
                let scale = values.reduce(Float(0)) { max($0, abs($1)) } / Float(maximum)
                scales.append(scale)
                for (i, x) in zip(lower..<upper, values) {
                    let q = UInt8(truncatingIfNeeded: scale > 0 ? Int((x / scale).rounded()) : 0)
                    if bits == 8 {
                        bytes.append(q)
                    } else if i.isMultiple(of: 2) {
                        bytes.append(q & 15)
                    } else {
                        bytes[i / 2] |= q << 4
                    }
                }
            }
        }
        self.rows = weight.rows
        self.columns = weight.columns
        self.scales = scales
        self.bytes = bytes
        self.bits = bits
        self.groupSize = groupSize
    }

    public func prepareResident(on executor: MetalExecutor) throws -> ResidentPackedWeights {
        try ResidentPackedWeights(self, on: executor)
    }

    public func unpack() throws -> Matrix {
        let groups = (columns - 1) / groupSize + 1
        var values = [Float]()
        for i in 0..<(rows * columns) {
            let signed: Int8
            if bits == 8 {
                signed = .init(bitPattern: bytes[i])
            } else {
                let pair = Int8(bitPattern: bytes[i / 2])
                signed = i.isMultiple(of: 2) ? (pair << 4) >> 4 : pair >> 4
            }
            values.append(Float(signed) * scales[(i / columns) * groups + (i % columns) / groupSize])
        }
        return try Matrix(rows: rows, columns: columns, values)
    }

    public func project(_ input: Matrix, on executor: MetalExecutor) throws -> Matrix {
        try prepareResident(on: executor).project(input)
    }

    static let shader = """
        #include <metal_stdlib>
        using namespace metal;

        // Multi-row SIMD-group quantized linear projection: 4 simdgroups per
        // threadgroup share the input row in L1 while each simdgroup reduces
        // one output channel using simd_sum.
        kernel void packed_linear_simd(
            device const float* x [[buffer(0)]],
            device const uchar* q [[buffer(1)]],
            device const float* scale [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant uint4& spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            uint k = spec.x, n = spec.y, group = spec.z;
            uint bits = spec.w & 0xFFu;
            uint sg = max(1u, spec.w >> 8u);
            uint col = tgid.x * sg + simd_id;
            uint row = tgid.y;
            if (col >= n) return;
            uint groups = (k - 1u) / group + 1u;
            uint xBase = row * k;
            uint wBase = col * k;
            uint sBase = col * groups;
            float sum = 0.0f;
            if (bits == 8u) {
                for (uint j = lane; j < k; j += lanes) {
                    int value = int(as_type<char>(q[wBase + j]));
                    sum = fma(x[xBase + j] * float(value), scale[sBase + j / group], sum);
                }
            } else {
                for (uint j = lane; j < k; j += lanes) {
                    uint index = wBase + j;
                    uint nibble = (uint(q[index >> 1u]) >> (4u * (index & 1u))) & 15u;
                    int value = nibble > 7u ? int(nibble) - 16 : int(nibble);
                    sum = fma(x[xBase + j] * float(value), scale[sBase + j / group], sum);
                }
            }
            sum = simd_sum(sum);
            if (lane == 0u) y[row * n + col] = sum;
        }
        """
}

extension MetalExecutor {
    /// Only statically embedded kernels call this helper. Model packages cannot provide source.
    func compute(_ function: String, source: String) throws -> any MTLComputePipelineState {
        try pipelines.withLock { cache in
            if let existing = cache[function] { return existing }
            let pipeline = try binaryCache.pipeline(function: function, source: source, mathMode: .safe)
            cache[function] = pipeline
            return pipeline
        }
    }
}
