import Foundation
import Metal

/// Per-invocation diagnostics. All times are elapsed wall time. The
/// transfer includes preparing the one-time edge, including packing or
/// a first layout conversion. The decoder owns any later fan-out costs.
public struct EncoderDecoderActivity: Sendable, Codable, Equatable {
    public enum Handoff: String, Sendable, Codable {
        case host, shared, upload, readback, reordered, fallbackCopy
    }

    public let encoder, decoder: String
    public let producer, consumer, stateOwner: Backend
    public let handoff: Handoff
    public let sourceRows, prefillRows, sourceBytes, retainedBytes: Int
    public internal(set) var stateBytes: Int
    public let encoderMS, handoffMS, prefillMS: Double
    public internal(set) var decodeMS = 0.0
    public internal(set) var steps = 0
}

struct StageEntrance: Sendable {
    let mode: EncoderDecoderActivity.Handoff
    let consumer: Backend
    let ms: Double

    init(_ mode: EncoderDecoderActivity.Handoff, on consumer: Backend, ms: Double) {
        self.mode = mode
        self.consumer = consumer
        self.ms = ms
    }
}

/// A completed memory bank belongs to exactly one request. The decoder
/// writes its own state elsewhere. No entry in a compilation cache owns K/V.
struct EncoderMemory: Sendable {
    private enum Storage: Sendable {
        case host(CrossAttentionMemory)
        case gpu(ResidentTensor, MetalCrossAttention)
    }

    private let storage: Storage
    private let reservation: MemoryBudget.Reservation
    private let geometry: Attention
    private let residual: Bool
    let entrance: StageEntrance

    init(
        _ source: StageActivation, geometry: Attention, residual: Bool,
        kernel: MetalCrossAttention?, reservation: MemoryBudget.Reservation,
        traffic: inout TensorResidency
    ) throws {
        self.reservation = reservation
        self.geometry = geometry
        self.residual = residual
        let expected = try product([source.rows, geometry.kvWidth, 2, 4])
        guard reservation.bytes == expected, source.columns / 2 == geometry.kvWidth,
            source.columns.isMultiple(of: 2) else { throw AdaptiveError("wrong encoder memory reservation") }
        var values = ActivationStore(activation: source, observingInput: true)
        if let kernel {
            // The read kernel understands either ordering. Accept the
            // producer's view directly, including a Core ML channel view.
            let order: ResidentTensor.Order
            if case .device(let published, _) = source {
                guard published.value.buffer.device === kernel.metal.device else {
                    throw AdaptiveError("encoder memory belongs to another device")
                }
                order = published.value.order
            } else { order = .rows }
            let kv = try values.device("input", order, metal: kernel.metal, consumer: .metal)
            storage = .gpu(kv, kernel)
        } else {
            storage = .host(try CrossAttentionMemory(packed: values.host("input"), attention: geometry))
        }
        traffic.record(values.traffic)
        guard let entry = values.entrance else { throw AdaptiveError("missing encoder memory edge") }
        entrance = entry
    }

    func read(_ query: Matrix, traffic: inout TensorResidency) throws -> StageActivation {
        switch storage {
        case .host(let memory):
            let context = try memory.evaluate(query, strategy: .init(heads: .individual, tile: 32))
            return .host(try residual ? context.combine(query, +) : context)
        case .gpu(let kv, let kernel):
            return try kernel.read(
                query: query, memory: kv, geometry: geometry, residual: residual, traffic: &traffic)
        }
    }
}

extension Matrix {
    func followed(by suffix: Matrix?) throws -> Matrix {
        guard let suffix else { return self }
        try require(columns == suffix.columns && suffix.rows <= Int.max - rows, "incompatible appended features")
        return try Matrix(rows: rows + suffix.rows, columns: columns, elements + suffix.elements)
    }
}
