import CoreML
import Foundation
import Metal

/// Logical bytes observed by Adaptive at public buffer boundaries. These
/// counters say nothing about physical copies or Core ML's choice of hardware.
public struct TensorResidency: Sendable, Equatable, Codable {
    public internal(set) var uploadedBytes = 0
    public internal(set) var readbackBytes = 0
    public internal(set) var deviceLayoutBytes = 0
    public internal(set) var sharedHandoffs = 0
    public internal(set) var crossBackendBytes = 0
    public internal(set) var fallbackCopyBytes = 0
    /// Command buffers committed by the explicit Metal sequence kernels.
    /// Excludes all opaque framework submissions.
    public internal(set) var sequenceSubmissions = 0

    mutating func record(_ other: Self) {
        uploadedBytes += other.uploadedBytes
        readbackBytes += other.readbackBytes
        deviceLayoutBytes += other.deviceLayoutBytes
        sharedHandoffs += other.sharedHandoffs
        crossBackendBytes += other.crossBackendBytes
        fallbackCopyBytes += other.fallbackCopyBytes
        sequenceSubmissions += other.sequenceSubmissions
    }
}

/// A published tensor has exactly one completed writer. Never expose the
/// backing buffer to a public caller. The only mutable persistent buffers are
/// the separate, session-owned caches. Physical ordering is explicit.
struct ResidentTensor: Sendable {
    enum Order: Sendable {
        case rows       // [S,C] Metal and MPSGraph
        case channels   // [1,C,1,S] Core ML
    }
    let rows, columns: Int
    let order: Order
    let buffer: any MTLBuffer
    var bytes: Int { rows * columns * MemoryLayout<Float>.stride }

    init(_ x: Matrix, metal: MetalExecutor) throws {
        rows = x.rows
        columns = x.columns
        order = .rows
        buffer = try metal.copy(x.elements)
    }

    init(rows: Int, columns: Int, order: Order, metal: MetalExecutor) throws {
        self.rows = rows
        self.columns = columns
        self.order = order
        buffer = try metal.buffer(product([rows, columns, MemoryLayout<Float>.stride]))
    }

    private init(alias x: ResidentTensor, order: Order) {
        rows = x.rows
        columns = x.columns
        buffer = x.buffer
        self.order = order
    }

    func host() throws -> Matrix {
        let values = withExtendedLifetime(buffer) {
            Array(UnsafeBufferPointer(
                start: buffer.contents().assumingMemoryBound(to: Float.self), count: rows * columns))
        }
        if order == .channels && rows > 1 && columns > 1 {
            return try Matrix(rows: columns, columns: rows, values).transpose()
        }
        return try Matrix(rows: rows, columns: columns, values)
    }

    func lastRow() throws -> Matrix {
        let values = withExtendedLifetime(buffer) {
            let words = buffer.contents().assumingMemoryBound(to: Float.self)
            return (0..<columns).map { channel in
                words[order == .rows ? (rows - 1) * columns + channel : channel * rows + rows - 1]
            }
        }
        return try Matrix(rows: 1, columns: columns, values)
    }

    /// The deallocator captures the allocation, not the ephemeral Swift view.
    func features() throws -> MLMultiArray {
        try require(order == .channels, "invalid Core ML tensor layout")
        let shape = [1, columns, 1, rows].map { NSNumber(value: $0) }
        let strides = [rows * columns, rows, rows, 1].map { NSNumber(value: $0) }
        return try MLMultiArray(
            dataPointer: buffer.contents(), shape: shape, dataType: .float32, strides: strides,
            deallocator: { [buffer] _ in withExtendedLifetime(buffer) {} })
    }

    func reordered(_ target: Order, metal: MetalExecutor) throws -> Self {
        guard target != order else { return self }
        if rows == 1 || columns == 1 { return Self(alias: self, order: target) }
        try require(rows * columns <= Int(UInt32.max), "layout conversion too large")
        let y = try Self(rows: rows, columns: columns, order: target, metal: metal)
        let pipeline = try metal.compute("adaptive_transpose", source: Self.transpose)
        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no transpose encoder")
        }
        let w = order == .rows ? columns : rows, h = order == .rows ? rows : columns
        var size = SIMD2<UInt32>(UInt32(w), UInt32(h))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        encoder.setBuffer(y.buffer, offset: 0, index: 1)
        encoder.setBytes(&size, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 2)
        let side = pipeline.maxTotalThreadsPerThreadgroup >= 256 ? 16 : 8
        encoder.dispatchThreads(
            MTLSize(width: w, height: h, depth: 1),
            threadsPerThreadgroup: MTLSize(width: side, height: side, depth: 1))
        encoder.endEncoding()
        try metal.finish(command)
        return y
    }

    private static let transpose = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void adaptive_transpose(device const float *x [[buffer(0)]],
                                       device float *y [[buffer(1)]],
                                       constant uint2 &size [[buffer(2)]],
                                       uint2 p [[thread_position_in_grid]]) {
            if (p.x < size.x && p.y < size.y) {
                y[p.x * size.y + p.y] = x[p.y * size.x + p.x];
            }
        }
        """
}

struct ResidentResult: Sendable {
    let value: ResidentTensor
    let copied: Bool
}

/// One invocation owns these views. A fork reuses an existing view and the
/// last consumer releases all orders. No activation enters the model cache.
struct ActivationStore: Sendable {
    private var matrices: [String: Matrix]
    private var rows = [String: ResidentTensor]()
    private var channels = [String: ResidentTensor]()
    private var producers = [String: ResidentTensor.Order]()
    private(set) var traffic = TensorResidency()

    init(_ input: Matrix) { matrices = ["input": input] }

    mutating func host(_ id: String) throws -> Matrix {
        if let m = matrices[id] { return m }
        guard let x = rows[id] ?? channels[id] else { throw AdaptiveError("missing tensor value \(id)") }
        let m = try x.host()
        matrices[id] = m
        traffic.readbackBytes += x.bytes
        return m
    }

    mutating func lastRow(_ id: String) throws -> Matrix {
        if let m = matrices[id] { return try m.taking(m.rows - 1..<m.rows) }
        guard let x = rows[id] ?? channels[id] else { throw AdaptiveError("missing final tensor") }
        traffic.readbackBytes += x.columns * 4
        return try x.lastRow()
    }

    mutating func device(_ id: String, _ order: ResidentTensor.Order, metal: MetalExecutor) throws -> ResidentTensor {
        let x: ResidentTensor
        if let found = order == .rows ? rows[id] : channels[id] {
            x = found
        } else {
            let source: ResidentTensor
            if let existing = rows[id] ?? channels[id] {
                source = existing
            } else {
                source = try ResidentTensor(host(id), metal: metal)
                traffic.uploadedBytes += source.bytes
                rows[id] = source
            }
            x = try source.reordered(order, metal: metal)
            if x.order != source.order && x.rows > 1 && x.columns > 1 { traffic.deviceLayoutBytes += x.bytes }
            if order == .rows { rows[id] = x } else { channels[id] = x }
        }
        if let owner = producers[id] {
            traffic.sharedHandoffs += 1
            if owner != order { traffic.crossBackendBytes += x.bytes }
        }
        return x
    }

    mutating func store(_ id: String, _ value: Matrix) { matrices[id] = value }

    mutating func store(_ id: String, _ value: ResidentTensor, copied: Bool = false) {
        if value.order == .rows { rows[id] = value } else { channels[id] = value }
        producers[id] = value.order
        if copied { traffic.fallbackCopyBytes += value.bytes }
    }

    /// The fallback APIs take and return host arrays directly. Account for
    /// these activations too, excluding parameters, padding and driver copies.
    mutating func recordHostBoundary(_ input: Matrix, outputElements: Int) {
        traffic.uploadedBytes += input.elements.count * MemoryLayout<Float>.stride
        traffic.readbackBytes += outputElements * MemoryLayout<Float>.stride
    }

    mutating func recordSubmission() { traffic.sequenceSubmissions += 1 }

    mutating func release(_ id: String) {
        matrices.removeValue(forKey: id)
        rows.removeValue(forKey: id)
        channels.removeValue(forKey: id)
        producers.removeValue(forKey: id)
    }

    mutating func dispatch(_ executable: RegionExecutable, region: TensorRegion, metal: MetalExecutor?) async throws {
        if let metal {
            let arg = try device(region.input, executable.order, metal: metal)
            let result = try await executable.run(arg, metal: metal)
            try require(
                result.value.rows == arg.rows && result.value.columns == region.outputWidth,
                "incorrect resident region result")
            store(region.output, result.value, copied: result.copied)
        } else {
            let arg = try host(region.input)
            let result = try await executable.run(arg)
            try require(result.rows == arg.rows && result.columns == region.outputWidth, "incorrect region result")
            recordHostBoundary(arg, outputElements: result.elements.count)
            store(region.output, result)
        }
    }
}
