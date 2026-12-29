import Accelerate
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
    /// Only crossings between the two executors, counted per consuming edge.
    /// Older reports did not distinguish an alias from a new allocation.
    public struct Handoffs: Sendable, Equatable, Codable {
        public internal(set) var directBytes = 0
        public internal(set) var reorderedBytes = 0
        public internal(set) var copiedBytes = 0
        public internal(set) var crossings = 0
    }
    public internal(set) var handoffs: Handoffs? = Handoffs()
    /// Packing into the first shared buffer or unpacking the final result.
    public internal(set) var hostLayoutBytes: Int? = 0

    /// Command buffers committed by the explicit Metal sequence kernels.
    /// Excludes all opaque framework submissions.
    public internal(set) var sequenceSubmissions = 0
    public internal(set) var experts: ExpertActivity?
    /// Present only on a completed, independently scheduled encoder/decoder pair.
    public internal(set) var encoderDecoder: EncoderDecoderActivity?

    mutating func recordExperts(_ activity: ExpertActivity) {
        if experts == nil { experts = ExpertActivity() }
        experts?.record(activity)
    }

    mutating func record(_ other: Self) {
        uploadedBytes += other.uploadedBytes
        readbackBytes += other.readbackBytes
        deviceLayoutBytes += other.deviceLayoutBytes
        sharedHandoffs += other.sharedHandoffs
        crossBackendBytes += other.crossBackendBytes
        fallbackCopyBytes += other.fallbackCopyBytes
        sequenceSubmissions += other.sequenceSubmissions
        if let more = other.experts { recordExperts(more) }
        if let more = other.handoffs {
            handoffs?.directBytes += more.directBytes
            handoffs?.reorderedBytes += more.reorderedBytes
            handoffs?.copiedBytes += more.copiedBytes
            handoffs?.crossings += more.crossings
        } else { handoffs = nil }
        if let bytes = other.hostLayoutBytes { hostLayoutBytes? += bytes }
        else { hostLayoutBytes = nil }
    }
}

/// A published tensor has exactly one completed writer. Never expose the
/// backing buffer to a public caller. The only mutable persistent buffers are
/// the separate, session-owned caches. Physical ordering is explicit.
struct ResidentTensor: Sendable {
    enum Order: Sendable {
        case rows       // [S,C] Metal and MPSGraph
        case channels   // [1,C,1,S] Core ML, [C,S] MPSGraph
    }
    let rows, columns: Int
    let order: Order
    private let allocation: MetalAllocation
    var buffer: any MTLBuffer { allocation.buffer }
    var bytes: Int { rows * columns * MemoryLayout<Float>.stride }

    var needsHostTranspose: Bool { order == .channels && rows > 1 && columns > 1 }

    init(_ x: Matrix, order: Order = .rows, metal: MetalExecutor) throws {
        rows = x.rows
        columns = x.columns
        self.order = order
        if order == .channels && x.rows > 1 && x.columns > 1 {
            let storage = try metal.buffer(product([x.rows, x.columns, MemoryLayout<Float>.stride]))
            let dst = storage.contents().bindMemory(to: Float.self, capacity: x.elements.count)
            vDSP_mtrans(x.elements, 1, dst, 1, vDSP_Length(x.columns), vDSP_Length(x.rows))
            allocation = MetalAllocation(storage)
        } else {
            allocation = try MetalAllocation(metal.copy(x.elements))
        }
    }

    init(rows: Int, columns: Int, order: Order, metal: MetalExecutor) throws {
        self.rows = rows
        self.columns = columns
        self.order = order
        allocation = try MetalAllocation(metal.buffer(product([rows, columns, MemoryLayout<Float>.stride])))
    }

    private init(alias x: ResidentTensor, order: Order) {
        rows = x.rows
        columns = x.columns
        allocation = x.allocation
        self.order = order
    }

    func host() throws -> Matrix {
        let values = withExtendedLifetime(buffer) {
            let src = buffer.contents().assumingMemoryBound(to: Float.self)
            if needsHostTranspose {
                var out = [Float](repeating: 0, count: rows * columns)
                vDSP_mtrans(src, 1, &out, 1, vDSP_Length(rows), vDSP_Length(columns))
                return out
            }
            return Array(UnsafeBufferPointer(start: src, count: rows * columns))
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

    /// Zero-pads rows from `rows` up to `targetRows` for canonical `ShapeBucket`
    /// execution without recompiling ANE/GPU specializations on every prompt tail.
    func paddedRows(to targetRows: Int, metal: MetalExecutor) throws -> ResidentTensor {
        try require(targetRows >= rows, "cannot pad to fewer rows")
        guard targetRows > rows else { return self }
        let padded = try ResidentTensor(rows: targetRows, columns: columns, order: order, metal: metal)
        let stride = MemoryLayout<Float>.stride
        withExtendedLifetime((buffer, padded.buffer)) {
            let src = buffer.contents()
            let dst = padded.buffer.contents()
            memset(dst, 0, padded.bytes)
            switch order {
            case .rows:
                memcpy(dst, src, rows * columns * stride)
            case .channels:
                let copyBytes = rows * stride
                for c in 0..<columns {
                    memcpy(
                        dst.advanced(by: c * targetRows * stride),
                        src.advanced(by: c * rows * stride),
                        copyBytes)
                }
            }
        }
        return padded
    }

    /// Slices the first `validRows` rows back out of a bucket-padded region output.
    func slicedRows(to validRows: Int, metal: MetalExecutor) throws -> ResidentTensor {
        try require(validRows > 0 && validRows <= rows, "invalid row slice")
        guard validRows < rows else { return self }
        let sliced = try ResidentTensor(rows: validRows, columns: columns, order: order, metal: metal)
        let stride = MemoryLayout<Float>.stride
        withExtendedLifetime((buffer, sliced.buffer)) {
            let src = buffer.contents()
            let dst = sliced.buffer.contents()
            switch order {
            case .rows:
                memcpy(dst, src, validRows * columns * stride)
            case .channels:
                let copyBytes = validRows * stride
                for c in 0..<columns {
                    memcpy(
                        dst.advanced(by: c * validRows * stride),
                        src.advanced(by: c * rows * stride),
                        copyBytes)
                }
            }
        }
        return sliced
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
        // Shared-memory 16x16 tiled transpose with +1 padding eliminates
        // uncoalesced global memory writes and threadgroup bank conflicts.
        let tile = 16
        encoder.dispatchThreadgroups(
            MTLSize(width: (w + tile - 1) / tile, height: (h + tile - 1) / tile, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tile, height: tile, depth: 1))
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
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint2 lid [[thread_position_in_threadgroup]]) {
            threadgroup float tile[16][17];
            uint inX = tg.x * 16u + lid.x;
            uint inY = tg.y * 16u + lid.y;
            if (inX < size.x && inY < size.y) {
                tile[lid.y][lid.x] = x[inY * size.x + inX];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint outX = tg.y * 16u + lid.x;
            uint outY = tg.x * 16u + lid.y;
            if (outX < size.y && outY < size.x) {
                y[outY * size.y + outX] = tile[lid.x][lid.y];
            }
        }
        """
}

struct ResidentResult: Sendable {
    let value: ResidentTensor
    let copied: Bool
}

/// Only a completed value may escape a stage. Keep the original backing
/// and producer together so a consumer can account for an alias, a declined
/// output backing or a layout conversion without charging the writer twice.
enum StageActivation: Sendable {
    case host(Matrix)
    case device(ResidentResult, Backend)

    var rows: Int {
        switch self {
        case .host(let x): x.rows
        case .device(let x, _): x.value.rows
        }
    }

    var columns: Int {
        switch self {
        case .host(let x): x.columns
        case .device(let x, _): x.value.columns
        }
    }

    var backend: Backend {
        switch self {
        case .host: .accelerate
        case .device(_, let producer): producer
        }
    }

    func materialize(_ traffic: inout TensorResidency) throws -> Matrix {
        switch self {
        case .host(let x): return x
        case .device(let x, _):
            traffic.readbackBytes += x.value.bytes
            if x.value.needsHostTranspose { traffic.hostLayoutBytes? += x.value.bytes }
            return try x.value.host()
        }
    }
}

/// One invocation owns these views. A fork reuses an existing view and the
/// last consumer releases all orders. No activation enters the model cache.
struct ActivationStore: Sendable {
    private var matrices: [String: Matrix]
    private var rows = [String: ResidentTensor]()
    private var channels = [String: ResidentTensor]()
    private struct Producer: Sendable {
        let backend: Backend
        // The views keep the allocation alive until release(_:) clears both.
        let buffer: ObjectIdentifier
        let copied: Bool
    }
    private var producers = [String: Producer]()
    private(set) var traffic = TensorResidency()
    private var observingInput = false
    private(set) var entrance: StageEntrance?

    init(_ input: Matrix) { matrices = ["input": input] }

    init(activation: StageActivation, observingInput: Bool = false) {
        self.observingInput = observingInput
        switch activation {
        case .host(let x): matrices = ["input": x]
        case .device(let x, let backend):
            matrices = [:]
            if x.value.order == .rows { rows["input"] = x.value } else { channels["input"] = x.value }
            producers["input"] = Producer(backend: backend, buffer: ObjectIdentifier(x.value.buffer), copied: x.copied)
        }
    }

    func completed(_ id: String) throws -> StageActivation {
        if let source = producers[id] {
            // A fan-out may have cached a converted view for a different
            // reader. Preserve the producer's actual layout and copy status.
            for view in [rows[id], channels[id]] {
                if let x = view, ObjectIdentifier(x.buffer) == source.buffer {
                    return .device(ResidentResult(value: x, copied: source.copied), source.backend)
                }
            }
            throw AdaptiveError("missing producer view for stage output")
        }
        guard let x = matrices[id] else { throw AdaptiveError("missing stage output") }
        return .host(x)
    }

    mutating func host(_ id: String) throws -> Matrix {
        let observe = observingInput && id == "input"
        if let m = matrices[id] {
            if observe {
                observingInput = false
                entrance = StageEntrance(.host, on: .accelerate, ms: 0)
            }
            return m
        }
        let start = observe ? ContinuousClock.now : nil
        guard let x = rows[id] ?? channels[id] else { throw AdaptiveError("missing tensor value \(id)") }
        let m = try x.host()
        matrices[id] = m
        traffic.readbackBytes += x.bytes
        if x.needsHostTranspose { traffic.hostLayoutBytes? += x.bytes }
        if let start {
            observingInput = false
            entrance = StageEntrance(.readback, on: .accelerate, ms: milliseconds(.now - start))
        }
        return m
    }

    mutating func lastRow(_ id: String) throws -> Matrix {
        if let m = matrices[id] { return try m.taking(m.rows - 1..<m.rows) }
        guard let x = rows[id] ?? channels[id] else { throw AdaptiveError("missing final tensor") }
        traffic.readbackBytes += x.columns * 4
        return try x.lastRow()
    }

    mutating func device(
        _ id: String, _ order: ResidentTensor.Order, metal: MetalExecutor, consumer: Backend
    ) throws -> ResidentTensor {
        let start = observingInput && id == "input" ? ContinuousClock.now : nil
        if start != nil { observingInput = false }
        let x: ResidentTensor
        if let found = order == .rows ? rows[id] : channels[id] {
            x = found
        } else {
            if let source = rows[id] ?? channels[id] {
                x = try source.reordered(order, metal: metal)
                if x.buffer !== source.buffer { traffic.deviceLayoutBytes += x.bytes }
            } else {
                x = try ResidentTensor(host(id), order: order, metal: metal)
                traffic.uploadedBytes += x.bytes
                if x.needsHostTranspose { traffic.hostLayoutBytes? += x.bytes }
            }
            if order == .rows { rows[id] = x } else { channels[id] = x }
        }
        if let owner = producers[id] {
            traffic.sharedHandoffs += 1
            if owner.backend != consumer {
                traffic.crossBackendBytes += x.bytes
                traffic.handoffs?.crossings += 1
                // Classify the original producer, even on a cached second read.
                if owner.copied { traffic.handoffs?.copiedBytes += x.bytes }
                else if owner.buffer != ObjectIdentifier(x.buffer) { traffic.handoffs?.reorderedBytes += x.bytes }
                else { traffic.handoffs?.directBytes += x.bytes }
            }
        }
        if let start {
            let mode: EncoderDecoderActivity.Handoff
            if let source = producers[id] {
                mode = source.copied ? .fallbackCopy : (source.buffer == ObjectIdentifier(x.buffer) ? .shared : .reordered)
            } else { mode = .upload }
            entrance = StageEntrance(mode, on: consumer, ms: milliseconds(.now - start))
        }
        return x
    }

    mutating func store(_ id: String, _ value: Matrix) {
        release(id)
        matrices[id] = value
    }

    mutating func store(_ id: String, _ value: ResidentTensor, copied: Bool = false, producer: Backend) {
        release(id)
        if value.order == .rows { rows[id] = value } else { channels[id] = value }
        producers[id] = Producer(backend: producer, buffer: ObjectIdentifier(value.buffer), copied: copied)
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

    mutating func dispatch(
        _ expert: ExpertExecution, input: String, output: String, metal: MetalExecutor,
        checking weights: [String: Matrix]? = nil
    ) async throws {
        let x = try device(input, expert.layer.order, metal: metal, consumer: .metal)
        if let shared = expert.shared {
            let view = try device(input, shared.order, metal: metal, consumer: shared.backend)
            try require(view.buffer === x.buffer, "expert inputs must alias")
        }
        let result = try await expert.run(x, metal: metal, checking: weights)
        let activity = result.activity
        traffic.recordExperts(activity)
        traffic.fallbackCopyBytes += activity.copiedJoinBytes
        if expert.shared != nil { traffic.sharedHandoffs += 1 }
        if expert.layer.split {
            traffic.crossBackendBytes += result.value.bytes
            traffic.handoffs?.crossings += 1
            traffic.handoffs?.directBytes += activity.directJoinBytes
            traffic.handoffs?.copiedBytes += activity.copiedJoinBytes
        }
        store(output, result.value, producer: .metal)
    }

    mutating func dispatch(_ executable: RegionExecutable, region: TensorRegion, metal: MetalExecutor?) async throws {
        if let metal {
            let arg = try device(region.input, executable.order, metal: metal, consumer: executable.backend)
            let bucketRows = executable.compiledRows
            if bucketRows > arg.rows && region.isRowIndependent {
                let padded = try arg.paddedRows(to: bucketRows, metal: metal)
                let result = try await executable.run(padded, metal: metal)
                try require(
                    result.value.rows == bucketRows && result.value.columns == region.outputWidth,
                    "incorrect bucketed resident region result")
                let sliced = try result.value.slicedRows(to: arg.rows, metal: metal)
                store(region.output, sliced, copied: result.copied, producer: executable.backend)
            } else {
                let result = try await executable.run(arg, metal: metal)
                try require(
                    result.value.rows == arg.rows && result.value.columns == region.outputWidth,
                    "incorrect resident region result")
                store(region.output, result.value, copied: result.copied, producer: executable.backend)
            }
        } else {
            let arg = try host(region.input)
            let bucketRows = executable.compiledRows
            if bucketRows > arg.rows && region.isRowIndependent {
                var elements = arg.elements
                elements.append(contentsOf: repeatElement(Float(0), count: (bucketRows - arg.rows) * arg.columns))
                let padded = try Matrix(rows: bucketRows, columns: arg.columns, elements)
                let raw = try await executable.run(padded)
                try require(raw.rows == bucketRows && raw.columns == region.outputWidth, "incorrect bucketed region result")
                let result = try raw.taking(0..<arg.rows)
                recordHostBoundary(arg, outputElements: result.elements.count)
                store(region.output, result)
            } else {
                let result = try await executable.run(arg)
                try require(result.rows == arg.rows && result.columns == region.outputWidth, "incorrect region result")
                recordHostBoundary(arg, outputElements: result.elements.count)
                store(region.output, result)
            }
        }
    }
}
