import Foundation
import Metal

/// Symmetric group quantization. 4-bit values use two's complement, low nibble first.
/// The GPU kernel unpacks each value inside the dot product, without a dense weight copy.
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
        try autoreleasepool { try submit(input, on: executor) }
    }

    private func submit(_ input: Matrix, on executor: MetalExecutor) throws -> Matrix {
        try require(input.columns == columns, "packed projection dimensions")
        let count = try product([input.rows, rows])
        try require(max(count, rows * columns, input.elements.count) <= Int(UInt32.max), "Metal index overflow")
        let pipeline = try executor.compute("packed_linear", source: Self.shader)
        let x = try executor.copy(input.elements), q = try executor.copy(bytes), s = try executor.copy(scales)
        let y = try executor.buffer(count * 4)
        let command = try executor.commandBuffer()
        guard let enc = command.makeComputeCommandEncoder() else { throw AdaptiveError("no compute encoder") }
        enc.setComputePipelineState(pipeline)
        for (i, b) in [x, q, s, y].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        var shape = SIMD4<UInt32>(UInt32(columns), UInt32(rows), UInt32(groupSize), UInt32(bits))
        enc.setBytes(&shape, length: 16, index: 4)
        enc.dispatchThreads(
            .init(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: .init(
                width: min(128, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        enc.endEncoding()
        try executor.finish(command)
        let data = UnsafeBufferPointer(start: y.contents().assumingMemoryBound(to: Float.self), count: count)
        return try withExtendedLifetime(y) { try Matrix(rows: input.rows, columns: rows, Array(data)) }
    }

    private static let shader = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void packed_linear(device const float* x [[buffer(0)]], device const uchar* q [[buffer(1)]],
            device const float* scale [[buffer(2)]], device float* y [[buffer(3)]],
            constant uint4& spec [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
            uint k = spec.x, n = spec.y, group = spec.z, bits = spec.w;
            uint row = tid / n, col = tid % n, groups = (k-1)/group+1;
            float sum = 0;
            for (uint j = 0; j < k; ++j) {
                uint index = col*k+j;
                int value;
                if (bits == 8) { value = int(as_type<char>(q[index])); }
                else {
                    uint nibble = (uint(q[index/2]) >> (4*(index&1))) & 15;
                    value = nibble > 7 ? int(nibble)-16 : int(nibble);
                }
                sum += x[row*k+j] * float(value) * scale[col*groups+j/group];
            }
            y[tid] = sum;
        }
        """
}

extension MetalExecutor {
    /// Only statically embedded kernels call this helper. Model packages cannot provide source.
    func compute(_ function: String, source: String) throws -> any MTLComputePipelineState {
        try pipelines.withLock { cache in
            if let existing = cache[function] { return existing }
            let library = try device.makeLibrary(source: source, options: nil)
            guard let fn = library.makeFunction(name: function) else {
                throw AdaptiveError("missing Metal function")
            }
            let pipeline = try device.makeComputePipelineState(function: fn)
            cache[function] = pipeline
            return pipeline
        }
    }
}
