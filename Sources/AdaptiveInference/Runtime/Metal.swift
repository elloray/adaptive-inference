import Foundation
import Metal
import MetalPerformanceShaders
import Synchronization

/// Retain a Metal allocation across executor hops. The SDK buffer exposes
/// mutable bytes. We publish immutable parameters and completed activations,
/// or keep a single writer in a session until its command buffer completes.
/// This internal handle supplies no implicit synchronization.
struct MetalAllocation: @unchecked Sendable {
    let buffer: any MTLBuffer
    init(_ buffer: any MTLBuffer) { self.buffer = buffer }
}

/// GPU executor with Metal 4 / MPP acceleration, MTLHeap buffer pooling,
/// MTLResidencySet bulk residency, iOS foreground/background lifecycle gating,
/// and GPU queue-contention telemetry.
public final class MetalExecutor: Sendable {
    let device: any MTLDevice
    let queue: any MTLCommandQueue
    let pipelines = Mutex([String: any MTLComputePipelineState]())
    let bufferPool: MetalBufferPool
    let residency: ResidencyManager
    let binaryCache: MetalBinaryCache
    /// When true (default on Apple10/Apple11 GPU Neural Accelerators: iPhone 18 Pro+
    /// A20 Pro and M5+ iPad Pro), medium/large `project` calls dispatch directly to
    /// Metal 4 `mpp::tensor_ops::matmul2d` instead of MPS row-padded copies.
    public let preferMPPForProjections: Bool
    private let mppState = Mutex<Metal4MPPExecutor?>(nil)
    private let compactKernelsState = Mutex<CompactGPUKernels?>(nil)

    public init(preferMPP: Bool? = nil) throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw AdaptiveError("Metal command queue unavailable")
        }
        self.device = device
        self.queue = queue
        self.bufferPool = MetalBufferPool(device: device)
        self.residency = ResidencyManager(device: device, queue: queue)
        self.binaryCache = MetalBinaryCache(device: device)
        self.preferMPPForProjections = preferMPP ?? SiliconCapabilities.current(device: device).hasGPUNeuralAccelerators
    }

    public func mpp() throws -> Metal4MPPExecutor {
        if let existing = mppState.withLock({ $0 }) { return existing }
        let created = try Metal4MPPExecutor(self)
        return mppState.withLock { slot in
            if let existing = slot { return existing }
            slot = created
            return created
        }
    }

    func compactKernels() throws -> CompactGPUKernels {
        if let existing = compactKernelsState.withLock({ $0 }) { return existing }
        let created = try CompactGPUKernels(self)
        return compactKernelsState.withLock { slot in
            if let existing = slot { return existing }
            slot = created
            return created
        }
    }

    func commandBuffer() throws -> any MTLCommandBuffer {
        guard ExecutionLifecycle.shared.permitsGPUExecution else {
            throw AdmissionFailure.unavailable
        }
        guard let command = queue.makeCommandBuffer() else { throw AdaptiveError("no command buffer") }
        return command
    }

    func acquirePooledBuffer(bytes: Int) throws -> PooledMetalBuffer {
        try bufferPool.acquire(bytes: bytes)
    }

    func leaseResident(_ buffer: any MTLBuffer) -> ResidentBufferLease {
        residency.lease(buffer)
    }

    func registerResident(_ allocation: any MTLAllocation) {
        residency.add(allocation)
    }

    func buffer(_ bytes: Int) throws -> any MTLBuffer {
        guard bytes > 0, bytes <= device.maxBufferLength,
            let area = device.makeBuffer(length: bytes, options: .storageModeShared)
        else {
            throw AdaptiveError("Metal allocation unavailable")
        }
        return area
    }

    func copy<T>(_ values: [T]) throws -> any MTLBuffer where T: BitwiseCopyable {
        let result = try buffer(product([values.count, MemoryLayout<T>.stride]))
        _ = values.withUnsafeBytes { memcpy(result.contents(), $0.baseAddress!, $0.count) }
        return result
    }

    func finish(_ command: any MTLCommandBuffer) throws {
        try ExecutionLifecycle.shared.beginGPUWork()
        defer { ExecutionLifecycle.shared.endGPUWork() }
        command.commit()
        command.waitUntilCompleted()
        GPUContentionMonitor.shared.record(commandBuffer: command)
        guard command.status == .completed else {
            throw AdaptiveError(
                "Metal command failed: \(command.error?.localizedDescription ?? "no diagnostic")")
        }
    }

    /// Non-blocking completion bridging `MTLCommandBuffer.addCompletedHandler`
    /// to Swift concurrency so mobile CPU threads are never blocked waiting on GPU.
    func finishAsync(_ command: any MTLCommandBuffer) async throws {
        try ExecutionLifecycle.shared.beginGPUWork()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            command.addCompletedHandler { completed in
                ExecutionLifecycle.shared.endGPUWork()
                GPUContentionMonitor.shared.record(commandBuffer: completed)
                if completed.status == .completed {
                    continuation.resume()
                } else {
                    continuation.resume(
                        throwing: AdaptiveError(
                            "Metal command failed: \(completed.error?.localizedDescription ?? "no diagnostic")"))
                }
            }
            command.commit()
        }
    }

    // MPS may retain command resources until the surrounding Objective-C
    // pool drains. A single Swift task can submit thousands of projections.
    // Wait for completion and copy out the value before draining each one.
    func project(_ x: Matrix, weights: Matrix) throws -> Matrix {
        if preferMPPForProjections && x.rows >= 32 && weights.rows >= 32 && x.columns >= 32,
            let mpp = try? self.mpp(), mpp.supportsMPPMatMul
        {
            return try autoreleasepool { try mpp.matmulFP32Sync(x, weights: weights) }
        }
        return try autoreleasepool { try multiply(x, weights: weights) }
    }

    private func multiply(_ x: Matrix, weights: Matrix) throws -> Matrix {
        func make(_ rows: Int, _ columns: Int, values: [Float]? = nil) throws -> (MPSMatrix, PooledMetalBuffer) {
            let stride = MPSMatrixDescriptor.rowBytes(forColumns: columns, dataType: .float32)
            let descriptor = MPSMatrixDescriptor(
                rows: rows, columns: columns, rowBytes: stride, dataType: .float32)
            let pooled = try acquirePooledBuffer(bytes: product([rows, stride]))
            if let values {
                values.withUnsafeBytes { raw in
                    for row in 0..<rows {
                        memcpy(
                            pooled.buffer.contents() + row * stride,
                            raw.baseAddress! + row * columns * 4, columns * 4)
                    }
                }
            }
            return (MPSMatrix(buffer: pooled.buffer, descriptor: descriptor), pooled)
        }
        let (input, inputPool) = try make(x.rows, x.columns, values: x.elements)
        let (weight, weightPool) = try make(weights.rows, weights.columns, values: weights.elements)
        let (output, outputPool) = try make(x.rows, weights.rows)
        let kernel = MPSMatrixMultiplication(
            device: device, transposeLeft: false, transposeRight: true,
            resultRows: x.rows, resultColumns: weights.rows, interiorColumns: x.columns, alpha: 1, beta: 0)
        let command = try commandBuffer()
        kernel.encode(commandBuffer: command, leftMatrix: input, rightMatrix: weight, resultMatrix: output)
        for pool in [inputPool, weightPool, outputPool] { pool.markInFlight(on: command) }
        try finish(command)
        var values = [Float](repeating: 0, count: x.rows * weights.rows)
        values.withUnsafeMutableBytes { raw in
            for row in 0..<x.rows {
                memcpy(
                    raw.baseAddress! + row * weights.rows * 4, output.data.contents() + row * output.rowBytes,
                    weights.rows * 4)
            }
        }
        return try withExtendedLifetime((inputPool, weightPool, outputPool)) {
            try Matrix(rows: x.rows, columns: weights.rows, values)
        }
    }
}
