import Foundation
import Metal

/// A portable state format with a single owner. This is intentionally separate
/// from opaque, interleaved model state for which no transfer contract exists.
public actor PortableKV {
    public enum Layout: UInt32, Sendable {
        case tokenMajor, channelsFirst, headMajor
    }
    public struct Transfer: Sendable {
        public let logicalBytes: Int
        public let elapsedMS: Double
        public let position: Int
    }
    private enum Storage {
        case host([Float])
        case metal(MetalExecutor, any MTLBuffer)
    }

    private let g: Attention
    private let layout: Layout
    private let capacity, bytes: Int
    private let budget: MemoryBudget
    private var storage: Storage
    public private(set) var position = 0
    public private(set) var valid = true

    public init(attention: Attention, capacity: Int, layout: Layout, budget: MemoryBudget) throws {
        let size = try product([2, capacity, attention.kvWidth, 4])
        try require(size <= Int(UInt32.max) && attention.queryWidth <= Int(UInt32.max), "KV index limit")
        try budget.acquire(size)
        self.bytes = size
        self.budget = budget
        self.capacity = capacity
        self.layout = layout
        g = attention
        storage = .host([Float](repeating: 0, count: size / 4))
    }
    deinit { budget.release(bytes) }

    private func offset(_ plane: Int, _ t: Int, _ c: Int) -> Int {
        let base = plane * capacity * g.kvWidth
        switch layout {
        case .tokenMajor: return base + t * g.kvWidth + c
        case .channelsFirst: return base + c * capacity + t
        case .headMajor: return base + ((c / g.width) * capacity + t) * g.width + c % g.width
        }
    }

    public func reset() {
        position = 0
        valid = true
    }

    public func prefill(key: Matrix, value: Matrix) throws {
        try require(
            key.rows == value.rows && key.columns == g.kvWidth && value.columns == g.kvWidth
                && key.rows <= capacity, "invalid prompt")
        if case .metal = storage { _ = try move(to: .cpu) }
        var values = [Float](repeating: 0, count: bytes / 4)
        for t in 0..<key.rows {
            for c in 0..<g.kvWidth {
                values[offset(0, t, c)] = key.elements[t * g.kvWidth + c]
                values[offset(1, t, c)] = value.elements[t * g.kvWidth + c]
            }
        }
        storage = .host(values)
        position = key.rows
        valid = true
    }

    /// The source remains authoritative until the blit has completed and the
    /// destination is fully initialized. Reserve staging and destination first.
    @discardableResult
    public func move(to device: ProjectionDevice) throws -> Transfer {
        let start = ContinuousClock.now
        switch (storage, device) {
        case (.host, .cpu), (.metal, .gpu):
            return Transfer(logicalBytes: 0, elapsedMS: milliseconds(.now - start), position: position)
        default: break
        }
        try budget.acquire(2 * bytes)
        defer { budget.release(2 * bytes) }
        // Keep only the destination alive when the transfer budget is released.
        try autoreleasepool { try migrate(to: device) }
        return Transfer(logicalBytes: bytes, elapsedMS: milliseconds(.now - start), position: position)
    }

    private func migrate(to device: ProjectionDevice) throws {
        func blit(_ src: any MTLBuffer, _ dest: any MTLBuffer, _ gpu: MetalExecutor) throws {
            let buffer = try gpu.commandBuffer()
            guard let enc = buffer.makeBlitCommandEncoder() else { throw AdaptiveError("no blit encoder") }
            enc.copy(from: src, sourceOffset: 0, to: dest, destinationOffset: 0, size: bytes)
            enc.endEncoding()
            try gpu.finish(buffer)
        }
        switch (storage, device) {
        case (.host(let values), .gpu(let gpu)):
            let staging = try gpu.copy(values)
            guard let memory = gpu.device.makeBuffer(length: bytes, options: .storageModePrivate) else {
                throw AdmissionFailure.insufficientMemory
            }
            try blit(staging, memory, gpu)
            storage = .metal(gpu, memory)
        case (.metal(let gpu, let memory), .cpu):
            let staging = try gpu.buffer(bytes)
            try blit(memory, staging, gpu)
            storage = .host(
                Array(
                    UnsafeBufferPointer(
                        start: staging.contents().assumingMemoryBound(to: Float.self), count: bytes / 4)))
        default: throw AdaptiveError("inconsistent migration")
        }
    }

    public func decode(query: Matrix, key: Matrix, value: Matrix) throws -> Matrix {
        try require(
            valid && position > 0 && position < capacity && query.rows == 1 && key.rows == 1 && value.rows == 1
                && query.columns == g.queryWidth && key.columns == g.kvWidth && value.columns == g.kvWidth,
            "invalid decode or missing prompt")
        let result: Matrix
        switch storage {
        case .host(var history):
            var output = [Float](repeating: 0, count: g.queryWidth)
            for head in 0..<g.heads {
                let b = head * g.width, c = head / (g.heads / g.kvHeads) * g.width
                var all = SoftmaxPartial(width: g.width)
                var values = [Float](repeating: 0, count: g.width)
                for t in 0...position {
                    var dot: Float = 0
                    for i in 0..<g.width {
                        let k = t == position ? key.elements[c + i] : history[offset(0, t, c + i)]
                        values[i] = t == position ? value.elements[c + i] : history[offset(1, t, c + i)]
                        dot += query.elements[b + i] * k
                    }
                    all.add(dot / sqrtf(Float(g.width)), value: values, at: 0)
                }
                for i in 0..<g.width { output[b + i] = all.weighted[i] / all.sum }
            }
            result = try Matrix(rows: 1, columns: g.queryWidth, output)
            for i in 0..<g.kvWidth {
                history[offset(0, position, i)] = key.elements[i]
                history[offset(1, position, i)] = value.elements[i]
            }
            storage = .host(history)
        case .metal(let gpu, let hist):
            do {
                result = try autoreleasepool { try submit(gpu, hist, query, key, value) }
            } catch {
                valid = false
                throw error
            }
        }
        position += 1
        return result
    }

    private func submit(_ gpu: MetalExecutor, _ history: any MTLBuffer, _ q: Matrix, _ k: Matrix, _ v: Matrix)
        throws -> Matrix
    {
        let x = try gpu.copy(q.elements)
        let current = try gpu.copy(k.elements + v.elements)
        let y = try gpu.buffer(g.queryWidth * 4)
        let dimensions = try gpu.copy([
            UInt32(g.heads), UInt32(g.kvHeads), UInt32(g.width),
            UInt32(capacity), UInt32(position), layout.rawValue,
        ])
        let command = try gpu.commandBuffer()
        // Separate encoders enforce a read-before-update boundary. The query
        // sees the current K/V exactly once, including at the last slot.
        for (fn, count) in [("attend_prefix", g.queryWidth), ("commit_slot", g.kvWidth)] {
            let pipeline = try gpu.compute(fn, source: Self.source)
            guard let enc = command.makeComputeCommandEncoder() else { throw AdaptiveError("no KV encoder") }
            enc.setComputePipelineState(pipeline)
            for (i, b) in [x, history, current, y, dimensions].enumerated() {
                enc.setBuffer(b, offset: 0, index: i)
            }
            enc.dispatchThreads(
                .init(width: count, height: 1, depth: 1),
                threadsPerThreadgroup: .init(
                    width: min(128, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            enc.endEncoding()
        }
        try gpu.finish(command)
        let raw = UnsafeBufferPointer(
            start: y.contents().assumingMemoryBound(to: Float.self), count: g.queryWidth)
        return try withExtendedLifetime(y) { try Matrix(rows: 1, columns: g.queryWidth, Array(raw)) }
    }

    private static let source = """
        #include <metal_stdlib>
        using namespace metal;
        inline uint addr(uint t, uint c, constant uint* p) {
            if (p[5] == 0) return t*p[1]*p[2]+c;
            if (p[5] == 1) return c*p[3]+t;
            return ((c/p[2])*p[3]+t)*p[2]+c%p[2];
        }
        kernel void attend_prefix(device const float* q [[buffer(0)]],device const float* hist [[buffer(1)]],
            device const float* now [[buffer(2)]],device float* out [[buffer(3)]],
            constant uint* p [[buffer(4)]],uint tid [[thread_position_in_grid]]) {
            uint d=p[2], n=p[1]*d, h=tid/d, c=(h/(p[0]/p[1]))*d;
            float maximum=-INFINITY, sum=0, total=0;
            for(uint t=0;t<=p[4];++t) {
                float dot=0;
                for(uint j=0;j<d;++j)
                    dot+=q[h*d+j]*(t==p[4]?now[c+j]:hist[addr(t,c+j,p)]);
                dot/=sqrt(float(d));
                float next=max(maximum,dot);
                float a=exp(maximum-next), b=exp(dot-next);
                float v=t==p[4]?now[n+c+tid%d]:hist[n*p[3]+addr(t,c+tid%d,p)];
                total=total*a+b*v;
                sum=sum*a+b;
                maximum=next;
            }
            out[tid]=total/sum;
        }
        kernel void commit_slot(device float* hist [[buffer(1)]],device const float* now [[buffer(2)]],
            constant uint* p [[buffer(4)]],uint tid [[thread_position_in_grid]]) {
            uint offset=addr(p[4],tid,p), n=p[1]*p[2];
            hist[offset]=now[tid];
            hist[n*p[3]+offset]=now[n+tid];
        }
        """
}
