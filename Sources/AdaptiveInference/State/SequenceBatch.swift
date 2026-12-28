import Foundation
import Metal

/// A request-local list of ordered encoders. Publication waits on command
/// completion. Queued work and error flags are never shared across sessions.
struct SequenceBatch {
    let metal: MetalExecutor
    let command: any MTLCommandBuffer
    let invalid: any MTLBuffer

    init(_ metal: MetalExecutor) throws {
        self.metal = metal
        command = try metal.commandBuffer()
        invalid = try metal.copy([UInt32(0)])
    }

    func finish() throws {
        do {
            try metal.finish(command)
        } catch {
            let source = (command.error ?? error) as NSError
            throw RegionExecutionFailure(domain: source.domain, code: source.code)
        }
        try require(invalid.contents().load(as: UInt32.self) == 0, "non-finite Metal sequence value")
    }
}

/// Only the owning stream can obtain or publish these unfinished buffers.
/// No pending command is shared between calls or sent into an opaque region.
struct SequenceCommands {
    static let maxEncoders = 32
    let limit: Int
    private var batch: SequenceBatch?
    private var bytes = 0
    private var count = 0

    init(limit: Int) { self.limit = limit }

    mutating func next(_ metal: MetalExecutor) throws -> SequenceBatch {
        if let batch { return batch }
        let work = try SequenceBatch(metal)
        batch = work
        return work
    }

    mutating func encoded(bytes size: Int, store: inout ActivationStore) throws {
        bytes += size
        count += 1
        if count >= Self.maxEncoders || bytes >= limit { try finish(&store) }
    }

    mutating func finish(_ store: inout ActivationStore) throws {
        guard let batch else { return }
        try batch.finish()
        store.recordSubmission()
        self.batch = nil
        bytes = 0
        count = 0
    }
}

extension MetalExecutor {
    func sequencePipelines<Kernel: RawRepresentable & Hashable & Sendable>(
        _ operations: [Kernel], source: String
    ) throws -> [Kernel: any MTLComputePipelineState] where Kernel.RawValue == String {
        try pipelines.withLock { cache in
            var result = [Kernel: any MTLComputePipelineState]()
            var library: (any MTLLibrary)?
            for op in operations {
                let name = op.rawValue
                if let found = cache[name] {
                    result[op] = found
                    continue
                }
                if library == nil {
                    let options = MTLCompileOptions()
                    options.mathMode = .safe
                    options.mathFloatingPointFunctions = .precise
                    library = try device.makeLibrary(source: source, options: options)
                }
                guard let fn = library?.makeFunction(name: name) else { throw AdmissionFailure.unavailable }
                let pipeline = try device.makeComputePipelineState(function: fn)
                cache[name] = pipeline
                result[op] = pipeline
            }
            return result
        }
    }
}
