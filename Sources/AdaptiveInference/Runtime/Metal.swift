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

/// Synchronous CPU-facing boundary. MPS descriptors and commands belong to the
/// individual call. Only immutable pipelines and a thread-safe queue are shared.
public final class MetalExecutor: Sendable {
    let device: any MTLDevice
    let queue: any MTLCommandQueue
    let pipelines = Mutex([String: any MTLComputePipelineState]())

    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw AdaptiveError("Metal command queue unavailable")
        }
        self.device = device
        self.queue = queue
    }

    func commandBuffer() throws -> any MTLCommandBuffer {
        guard let command = queue.makeCommandBuffer() else { throw AdaptiveError("no command buffer") }
        return command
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
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw AdaptiveError(
                "Metal command failed: \(command.error?.localizedDescription ?? "no diagnostic")")
        }
    }

    // MPS may retain command resources until the surrounding Objective-C
    // pool drains. A single Swift task can submit thousands of projections.
    // Wait for completion and copy out the value before draining each one.
    func project(_ x: Matrix, weights: Matrix) throws -> Matrix {
        try autoreleasepool { try multiply(x, weights: weights) }
    }

    private func multiply(_ x: Matrix, weights: Matrix) throws -> Matrix {
        func make(_ rows: Int, _ columns: Int, values: [Float]? = nil) throws -> MPSMatrix {
            let stride = MPSMatrixDescriptor.rowBytes(fromColumns: columns, dataType: .float32)
            let descriptor = MPSMatrixDescriptor(
                rows: rows, columns: columns, rowBytes: stride, dataType: .float32)
            let memory = try buffer(product([rows, stride]))
            if let values {
                values.withUnsafeBytes { raw in
                    for row in 0..<rows {
                        memcpy(
                            memory.contents() + row * stride, raw.baseAddress! + row * columns * 4, columns * 4)
                    }
                }
            }
            return MPSMatrix(buffer: memory, descriptor: descriptor)
        }
        let input = try make(x.rows, x.columns, values: x.elements)
        let weight = try make(weights.rows, weights.columns, values: weights.elements)
        let output = try make(x.rows, weights.rows)
        let kernel = MPSMatrixMultiplication(
            device: device, transposeLeft: false, transposeRight: true,
            resultRows: x.rows, resultColumns: weights.rows, interiorColumns: x.columns, alpha: 1, beta: 0)
        let command = try commandBuffer()
        kernel.encode(commandBuffer: command, leftMatrix: input, rightMatrix: weight, resultMatrix: output)
        try finish(command)
        var values = [Float](repeating: 0, count: x.rows * weights.rows)
        values.withUnsafeMutableBytes { raw in
            for row in 0..<x.rows {
                memcpy(
                    raw.baseAddress! + row * weights.rows * 4, output.data.contents() + row * output.rowBytes,
                    weights.rows * 4)
            }
        }
        return try Matrix(rows: x.rows, columns: weights.rows, values)
    }
}
