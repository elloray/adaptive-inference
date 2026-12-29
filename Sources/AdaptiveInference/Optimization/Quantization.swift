import Accelerate
import Foundation
import Metal

/// Persistent GPU-resident quantized weights backed by RAII `ResidentBufferLease`,
/// automatically releasing residency set entries on deallocation to prevent leaks.
/// Supports both uploaded buffers and zero-copy `mmap`-backed slices from
/// on-disk `.aqpack` weight caches.
public final class ResidentPackedWeights: @unchecked Sendable {
    public let rows, columns, bits, groupSize: Int
    public let bytesOffset: Int
    public let scalesOffset: Int
    public let bytesLength: Int
    public let scalesLength: Int
    public let zeroCopyMapped: Bool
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
        self.bytesOffset = 0
        self.scalesOffset = 0
        self.bytesLength = packed.bytes.count
        self.scalesLength = packed.scales.count * MemoryLayout<Float>.stride
        self.zeroCopyMapped = false
        self.executor = executor
        self.bytesLease = executor.leaseResident(try executor.copy(packed.bytes))
        self.scalesLease = executor.leaseResident(try executor.copy(packed.scales))
    }

    init(
        rows: Int, columns: Int, bits: Int, groupSize: Int,
        bytesLease: ResidentBufferLease, bytesOffset: Int, bytesLength: Int,
        scalesLease: ResidentBufferLease, scalesOffset: Int, scalesLength: Int,
        zeroCopyMapped: Bool, executor: MetalExecutor
    ) {
        self.rows = rows
        self.columns = columns
        self.bits = bits
        self.groupSize = groupSize
        self.bytesLease = bytesLease
        self.bytesOffset = bytesOffset
        self.bytesLength = bytesLength
        self.scalesLease = scalesLease
        self.scalesOffset = scalesOffset
        self.scalesLength = scalesLength
        self.zeroCopyMapped = zeroCopyMapped
        self.executor = executor
    }

    /// Concatenates multiple row-wise quantized matrices sharing the exact same
    /// `(columns, bits, groupSize)` (e.g., `[Q; K; V]` or `[Gate; Up]`) into one
    /// contiguous GPU allocation so a single kernel dispatch computes all outputs.
    static func concatenateRowWise(
        _ parts: [PackedWeights], on executor: MetalExecutor
    ) throws -> ResidentPackedWeights {
        guard let first = parts.first else { throw AdaptiveError("empty quantized concatenation") }
        let cols = first.columns, bits = first.bits, groupSize = first.groupSize
        try require(bits == 8 || cols.isMultiple(of: 2), "Q4 row concatenation requires even columns")
        var totalRows = 0
        var totalBytes = 0
        var totalScales = 0
        for p in parts {
            try require(
                p.columns == cols && p.bits == bits && p.groupSize == groupSize,
                "mismatched quantized concatenation geometry")
            totalRows += p.rows
            totalBytes += p.bytes.count
            totalScales += p.scales.count
        }
        var mergedBytes = [UInt8]()
        mergedBytes.reserveCapacity(totalBytes)
        var mergedScales = [Float]()
        mergedScales.reserveCapacity(totalScales)
        for p in parts {
            mergedBytes.append(contentsOf: p.bytes)
            mergedScales.append(contentsOf: p.scales)
        }
        let bLease = executor.leaseResident(try executor.copy(mergedBytes))
        let sLease = executor.leaseResident(try executor.copy(mergedScales))
        return ResidentPackedWeights(
            rows: totalRows, columns: cols, bits: bits, groupSize: groupSize,
            bytesLease: bLease, bytesOffset: 0, bytesLength: mergedBytes.count,
            scalesLease: sLease, scalesOffset: 0, scalesLength: mergedScales.count * MemoryLayout<Float>.stride,
            zeroCopyMapped: false, executor: executor)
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
        enc.setBuffer(bytesBuffer, offset: bytesOffset, index: 1)
        enc.setBuffer(scalesBuffer, offset: scalesOffset, index: 2)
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

    private struct SendablePtr<T>: @unchecked Sendable {
        let base: UnsafePointer<T>
    }
    private struct SendableMutPtr<T>: @unchecked Sendable {
        let base: UnsafeMutablePointer<T>
    }

    public init(_ weight: Matrix, bits: Int, groupSize: Int) throws {
        try require(
            (bits == 4 || bits == 8) && groupSize > 0 && groupSize <= weight.columns, "unsupported quantization"
        )
        let rows = weight.rows
        let cols = weight.columns
        let groupsPerRow = (cols - 1) / groupSize + 1
        let maximum = Float((1 << (bits - 1)) - 1)
        let totalElems = rows * cols
        let byteCount = bits == 8 ? totalElems : (totalElems + 1) / 2
        let scaleCount = rows * groupsPerRow

        var bytes = [UInt8](repeating: 0, count: byteCount)
        var scales = [Float](repeating: 0, count: scaleCount)

        // Multi-core vectorized quantization (6-10x faster than scalar single-threaded append).
        let canParallelize = (bits == 8 || cols.isMultiple(of: 2)) && rows >= 32 && totalElems >= 16_384
        weight.elements.withUnsafeBufferPointer { srcBuf in
            guard let srcBase = srcBuf.baseAddress else { return }
            bytes.withUnsafeMutableBufferPointer { dstBytesBuf in
                scales.withUnsafeMutableBufferPointer { dstScalesBuf in
                    guard let dstBytesBase = dstBytesBuf.baseAddress,
                        let dstScalesBase = dstScalesBuf.baseAddress
                    else { return }
                    let srcRef = SendablePtr(base: srcBase)
                    let dstBytesRef = SendableMutPtr(base: dstBytesBase)
                    let dstScalesRef = SendableMutPtr(base: dstScalesBase)
                    let quantizeRow: @Sendable (Int) -> Void = { row in
                        let rowSrc = srcRef.base + row * cols
                        let rowScales = dstScalesRef.base + row * groupsPerRow
                        if bits == 8 {
                            let rowDst = dstBytesRef.base + row * cols
                            for g in 0..<groupsPerRow {
                                let gStart = g * groupSize
                                let count = min(groupSize, cols - gStart)
                                var maxAbs: Float = 0
                                vDSP_maxmgv(rowSrc + gStart, 1, &maxAbs, vDSP_Length(count))
                                let scale = maxAbs / maximum
                                rowScales[g] = scale
                                let inv = scale > 0 ? (1.0 / scale) : 0
                                for c in 0..<count {
                                    let q = Int(lrintf(rowSrc[gStart + c] * inv))
                                    rowDst[gStart + c] = UInt8(truncatingIfNeeded: max(-127, min(127, q)))
                                }
                            }
                        } else if cols.isMultiple(of: 2) {
                            let rowDst = dstBytesRef.base + (row * cols) / 2
                            for g in 0..<groupsPerRow {
                                let gStart = g * groupSize
                                let count = min(groupSize, cols - gStart)
                                var maxAbs: Float = 0
                                vDSP_maxmgv(rowSrc + gStart, 1, &maxAbs, vDSP_Length(count))
                                let scale = maxAbs / maximum
                                rowScales[g] = scale
                                let inv = scale > 0 ? (1.0 / scale) : 0
                                var c = 0
                                while c + 1 < count {
                                    let idx = gStart + c
                                    let q0 = max(-7, min(7, Int(lrintf(rowSrc[idx] * inv))))
                                    let q1 = max(-7, min(7, Int(lrintf(rowSrc[idx + 1] * inv))))
                                    let lo = UInt8(truncatingIfNeeded: q0) & 0x0F
                                    let hi = (UInt8(truncatingIfNeeded: q1) & 0x0F) << 4
                                    rowDst[idx >> 1] = lo | hi
                                    c += 2
                                }
                                if c < count {
                                    let idx = gStart + c
                                    let q0 = max(-7, min(7, Int(lrintf(rowSrc[idx] * inv))))
                                    let lo = UInt8(truncatingIfNeeded: q0) & 0x0F
                                    if idx.isMultiple(of: 2) {
                                        rowDst[idx >> 1] = lo
                                    } else {
                                        rowDst[idx >> 1] |= lo << 4
                                    }
                                }
                            }
                        } else {
                            // General odd-column 4-bit path (sequential only).
                            for g in 0..<groupsPerRow {
                                let gStart = g * groupSize
                                let count = min(groupSize, cols - gStart)
                                var maxAbs: Float = 0
                                vDSP_maxmgv(rowSrc + gStart, 1, &maxAbs, vDSP_Length(count))
                                let scale = maxAbs / maximum
                                rowScales[g] = scale
                                let inv = scale > 0 ? (1.0 / scale) : 0
                                for c in 0..<count {
                                    let flat = row * cols + gStart + c
                                    let q = max(-7, min(7, Int(lrintf(rowSrc[gStart + c] * inv))))
                                    let nib = UInt8(truncatingIfNeeded: q) & 0x0F
                                    if flat.isMultiple(of: 2) {
                                        dstBytesRef.base[flat >> 1] = nib
                                    } else {
                                        dstBytesRef.base[flat >> 1] |= nib << 4
                                    }
                                }
                            }
                        }
                    }
                    if canParallelize {
                        DispatchQueue.concurrentPerform(iterations: rows, execute: quantizeRow)
                    } else {
                        for row in 0..<rows { quantizeRow(row) }
                    }
                }
            }
        }
        self.rows = rows
        self.columns = cols
        self.scales = scales
        self.bytes = bytes
        self.bits = bits
        self.groupSize = groupSize
    }

    /// Concatenates multiple row-wise `PackedWeights` sharing `(columns, bits, groupSize)`
    /// into a single fused `PackedWeights` (e.g., `[Q; K; V]` or `[Gate; Up]`).
    static func concatenateRowWise(_ parts: [PackedWeights]) throws -> PackedWeights {
        guard let first = parts.first else { throw AdaptiveError("empty packed concatenation") }
        let cols = first.columns, bits = first.bits, groupSize = first.groupSize
        try require(bits == 8 || cols.isMultiple(of: 2), "Q4 row concatenation requires even columns")
        var totalRows = 0
        var totalBytes = 0
        var totalScales = 0
        for p in parts {
            try require(
                p.columns == cols && p.bits == bits && p.groupSize == groupSize,
                "mismatched packed concatenation geometry")
            totalRows += p.rows
            totalBytes += p.bytes.count
            totalScales += p.scales.count
        }
        var mergedBytes = [UInt8]()
        mergedBytes.reserveCapacity(totalBytes)
        var mergedScales = [Float]()
        mergedScales.reserveCapacity(totalScales)
        for p in parts {
            mergedBytes.append(contentsOf: p.bytes)
            mergedScales.append(contentsOf: p.scales)
        }
        return PackedWeights(
            rows: totalRows, columns: cols, bits: bits, groupSize: groupSize,
            bytes: mergedBytes, scales: mergedScales)
    }

    init(rows: Int, columns: Int, bits: Int, groupSize: Int, bytes: [UInt8], scales: [Float]) {
        self.rows = rows
        self.columns = columns
        self.bits = bits
        self.groupSize = groupSize
        self.bytes = bytes
        self.scales = scales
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
