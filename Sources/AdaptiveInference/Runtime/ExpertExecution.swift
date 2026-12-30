import Foundation
import Metal

/// Observed wall intervals and logical buffers only. The shared interval
/// may overlap a submitted GPU command. Do not sum it with GPU time.
public struct ExpertActivity: Codable, Equatable, Sendable {
    public internal(set) var layers = 0, parallelLayers = 0, commands = 0
    public internal(set) var sharedInputBytes = 0, directJoinBytes = 0, copiedJoinBytes = 0
    public internal(set) var selections = 0
    public internal(set) var uniqueExperts = 0
    public internal(set) var logicalRoutedWeightBytes = 0
    public internal(set) var wallMS = 0.0, sharedMS = 0.0, waitMS = 0.0, separateJoinMS = 0.0

    mutating func record(_ other: Self) {
        layers += other.layers
        parallelLayers += other.parallelLayers
        commands += other.commands
        sharedInputBytes += other.sharedInputBytes
        directJoinBytes += other.directJoinBytes
        copiedJoinBytes += other.copiedJoinBytes
        selections += other.selections
        uniqueExperts += other.uniqueExperts
        logicalRoutedWeightBytes += other.logicalRoutedWeightBytes
        wallMS += other.wallMS
        sharedMS += other.sharedMS
        waitMS += other.waitMS
        separateJoinMS += other.separateJoinMS
    }
}

enum ExpertCheckFailure: String, Error, Sendable {
    case routing = "generated top-k selection disagreed with the reference router"
    case layer = "per-row expert result disagreed with the reference"
    case output = "complete output disagreed with host"
}

struct ExpertExecution: Sendable {
    let layer: ExpertPlan.Layer
    let routed: MetalExperts
    let shared: RegionExecutable?
    let rows: Int

    struct Result: Sendable {
        let value: ResidentTensor
        let activity: ExpertActivity
    }

    /// The caller has already fenced the producer. Both consumers see the
    /// same immutable allocation, and neither can write the other's output.
    func run(
        _ input: ResidentTensor, metal: MetalExecutor, checking weights: [String: Matrix]? = nil
    ) async throws -> Result {
        do {
            try Task.checkCancellation()
            try require(
                (shared == nil || input.rows == rows) && input.order == layer.order
                    && shared?.backend == layer.shared?.target.backend,
                "invalid expert specialization")
            let start = ContinuousClock.now
            var activity = ExpertActivity()
            activity.layers = 1
            activity.selections = rows * layer.definition.topK
            let work: MetalExperts.Work
            let dense: ResidentResult?
            if layer.split {
                guard let shared else { throw AdaptiveError("missing shared expert region") }
                activity.parallelLayers = 1
                activity.sharedInputBytes = input.bytes
                work = try routed.encode(input, dense: nil, metal: metal)
                try Task.checkCancellation()
                // Submit *before* entering the Core ML actor. Waiting for
                // Metal here would turn the two independent arms into a chain.
                work.command.commit()
                let launched = ContinuousClock.now
                do {
                    dense = try await shared.run(input, metal: metal)
                } catch {
                    // Even on cancellation the GPU must finish before the
                    // caller can release or reuse an input or scratch buffer.
                    try? work.wait()
                    throw error
                }
                let returned = ContinuousClock.now
                activity.sharedMS = milliseconds(returned - launched)
                try work.wait()
                let joined = ContinuousClock.now
                activity.waitMS = milliseconds(joined - returned)
                try Task.checkCancellation()
                guard let dense else { throw AdaptiveError("missing shared expert output") }
                try routed.join(dense.value, into: work, metal: metal)
                activity.commands = 2
                activity.separateJoinMS = milliseconds(.now - joined)
                if !dense.copied { activity.directJoinBytes = dense.value.bytes }
            } else {
                dense = try await shared?.run(input, metal: metal)
                if dense != nil { activity.sharedMS = milliseconds(.now - start) }
                try Task.checkCancellation()
                work = try routed.encode(input, dense: dense?.value, metal: metal)
                let launched = ContinuousClock.now
                work.command.commit()
                try work.wait()
                activity.commands = 1
                activity.waitMS = milliseconds(.now - launched)
            }
            if let dense, dense.copied { activity.copiedJoinBytes = dense.value.bytes }
            let stats = work.telemetry()
            activity.uniqueExperts = stats.uniqueExperts
            activity.logicalRoutedWeightBytes = stats.logicalRoutedWeightBytes
            activity.wallMS = milliseconds(.now - start)
            try Task.checkCancellation()
            if let weights {
                // Generated qualification only. No router selections or
                // intermediate activations are exported to the scheduler.
                let x = try input.host()
                let layer = self.layer.definition
                guard let router = weights[layer.router] else { throw AdaptiveError("missing router") }
                try work.verify(layer.selections(x, router: router))
                let expected = try layer.evaluate(x, weights: weights)
                guard try work.result.host().worstRowError(to: expected) < 0.005 else {
                    throw ExpertCheckFailure.layer
                }
            }
            return Result(value: work.result, activity: activity)
        } catch is CancellationError {
            throw CancellationError()
        } catch let failure as ExpertCheckFailure {
            throw failure
        } catch let failure as RegionExecutionFailure {
            throw failure
        } catch {
            let source = error as NSError
            throw RegionExecutionFailure(domain: source.domain, code: source.code)
        }
    }
}

/// One packed bank per immutable program and Metal device. Shared regions
/// are keyed by layer, lowering and row specialization in the region cache.
struct ExpertCache: Sendable {
    private struct Bank: Sendable {
        let layers: [String: MetalExperts]
        let setupMS: Double
    }
    private let banks: PreparationPool<String, Bank>

    init() throws { banks = try PreparationPool(capacity: 1) }

    func ready() async -> Bool { await banks.ready(ExpertPlan.bankKey) }

    func prepare(
        _ plan: ExpertPlan, rows: Int, regions: RegionCache, metal: MetalExecutor, weights: [String: Matrix],
        includeBankSetup: Bool = true
    ) async throws -> (layers: [String: ExpertExecution], setupMS: Double) {
        let bank = try await banks.withValue(ExpertPlan.bankKey) {
            let start = ContinuousClock.now
            var result = [String: MetalExperts]()
            for layer in plan.layers {
                try Task.checkCancellation()
                result[layer.name] = try MetalExperts(layer: layer, weights: weights, metal: metal)
            }
            return Bank(layers: result, setupMS: milliseconds(.now - start))
        } use: { value, _ in value }
        let dense = try await regions.prepare(plan.shared, rows: rows, metal: metal)
        var executables = [String: ExpertExecution]()
        var iterator = dense.blocks.makeIterator()
        for layer in plan.layers {
            guard let routed = bank.layers[layer.name] else { throw AdmissionFailure.unavailable }
            let shared = layer.shared == nil ? nil : iterator.next()
            guard shared?.backend == layer.shared?.target.backend else { throw AdmissionFailure.unavailable }
            executables[layer.name] = ExpertExecution(layer: layer, routed: routed, shared: shared, rows: rows)
        }
        return (executables, (includeBankSetup ? bank.setupMS : 0) + dense.setupMS)
    }
}
