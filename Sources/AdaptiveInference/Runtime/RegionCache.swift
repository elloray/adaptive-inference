import CoreML
import Foundation

/// A pure Swift client of the public, in-memory Core ML loader. The compute
/// unit setting permits CPU fallback and does not attest physical placement.
actor ANERegion {
    private let model: MLModel
    nonisolated let rows: Int
    private let inputWidth, outputWidth: Int

    private init(model: sending MLModel, region: TensorRegion, rows: Int) {
        self.model = model
        self.rows = rows
        self.inputWidth = region.inputWidth
        self.outputWidth = region.outputWidth
    }

    static func prepare(_ region: TensorRegion, rows: Int, fused: Bool, tiled: Bool) async throws -> ANERegion {
        let asset = try MLModelAsset(
            specification: ANEGraph.encode(region, rows: rows, fused: fused, tiled: tiled))
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let model = try await MLModel.load(asset: asset, configuration: configuration)
        return ANERegion(model: model, region: region, rows: rows)
    }

    func run(_ input: ResidentTensor, metal: MetalExecutor) throws -> ResidentResult {
        try Task.checkCancellation()
        try require(
            input.order == .channels && input.rows == rows && input.columns == inputWidth,
            "Core ML region input mismatch")
        return try autoreleasepool {
            let x = try input.features()
            let result = try ResidentTensor(rows: rows, columns: outputWidth, order: .channels, metal: metal)
            let backing = try result.features()
            let features = try MLDictionaryFeatureProvider(dictionary: ["x": x])
            let options = MLPredictionOptions()
            options.outputBackings = ["y": backing]
            let output = try model.prediction(from: features, options: options)
            guard let y = output.featureValue(for: "y")?.multiArrayValue,
                y.dataType == .float32, y.shape.map(\.intValue) == [1, outputWidth, 1, rows]
            else { throw AdaptiveError("Core ML region output mismatch") }
            let strides = y.strides.map(\.intValue)
            let direct = y === backing && strides.count == 4 && (rows == 1 || strides[3] == 1)
                && (outputWidth == 1 || strides[1] == rows)
            guard !direct else { return ResidentResult(value: result, copied: false) }
            // Read logical elements first. The runtime may ignore the backing
            // or return a view with noncanonical strides over the same bytes.
            let values = Array(MLShapedArray<Float>(y).scalars)
            try require(values.count == rows * outputWidth, "incorrect Core ML output storage")
            _ = values.withUnsafeBytes { memcpy(result.buffer.contents(), $0.baseAddress!, $0.count) }
            return ResidentResult(value: result, copied: true)
        }
    }

    func run(_ input: Matrix) throws -> Matrix {
        try require(input.rows == rows && input.columns == inputWidth, "Core ML region input mismatch")
        let channels = try input.transpose()
        let x = MLShapedArray<Float>(scalars: channels.elements, shape: [1, inputWidth, 1, rows])
        let features = try MLDictionaryFeatureProvider(dictionary: ["x": MLMultiArray(x)])
        let output = try model.prediction(from: features)
        guard let y = output.featureValue(for: "y")?.multiArrayValue,
            y.dataType == .float32, y.shape.map(\.intValue) == [1, outputWidth, 1, rows]
        else { throw AdaptiveError("Core ML region output mismatch") }
        // Read logical elements, including when Core ML supplies padded strides.
        return try Matrix(rows: outputWidth, columns: rows, MLShapedArray<Float>(y).scalars).transpose()
    }
}

/// Unlike admission errors this indicates dispatch has already started.
/// It can disqualify one specialization, but cannot trigger a request replay.
struct RegionExecutionFailure: Error, Sendable {
    let domain: String
    let code: Int
}

enum RegionExecutable: Sendable {
    case gpu(GPURegion)
    case ane(ANERegion)

    var backend: Backend {
        switch self {
        case .gpu: .metal
        case .ane: .coreMLNeuralEngine
        }
    }

    var order: ResidentTensor.Order {
        switch self {
        case .gpu(let block): block.order
        case .ane: .channels
        }
    }

    var compiledRows: Int {
        switch self {
        case .gpu(let block): block.rows
        case .ane(let block): block.rows
        }
    }

    func run(_ input: ResidentTensor, metal: MetalExecutor) async throws -> ResidentResult {
        try Task.checkCancellation()
        do {
            switch self {
            case .gpu(let block): return try await block.run(input)
            case .ane(let block): return try await block.run(input, metal: metal)
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let source = error as NSError
            throw RegionExecutionFailure(domain: source.domain, code: source.code)
        }
    }

    func run(_ input: Matrix) async throws -> Matrix {
        try Task.checkCancellation()
        do {
            switch self {
            case .gpu(let block): return try await block.run(input)
            case .ane(let block): return try await block.run(input)
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let source = error as NSError
            throw RegionExecutionFailure(domain: source.domain, code: source.code)
        }
    }
}

/// Scoped to one immutable program and device. Intervals can therefore share
/// an executable across paths, never across weights, rewrites or shapes.
struct RegionCache: Sendable {
    private struct Key: Hashable {
        let block: String
        let rows, bytes: Int
    }
    private struct Entry: Sendable {
        let blocks: [RegionExecutable]
        let setupMS: Double
    }
    private final class EvictionToken: @unchecked Sendable {
        let id: UUID
        init(_ id: UUID) { self.id = id }
        deinit { ExecutionLifecycle.shared.unregisterMemoryWarningHandler(id) }
    }
    private let pool: PreparationPool<Key, Entry>
    private let grouped: Bool
    let halfPrecisionGPU: Bool
    private let limit: Int
    private let capacity: Int
    private let evictionToken: EvictionToken?
    private static let defaultLimit = 192 << 20
    private static let defaultCapacity = 16

    /// On iOS 27 (iPhone 18 Pro+ / iPadOS 27), compiled MPSGraph GPU regions
    /// default to FP16 constants & intermediates to halve unified-memory traffic.
    static var defaultHalfPrecisionGPU: Bool {
        #if os(iOS)
        return true
        #else
        return false
        #endif
    }

    /// A visible forward path should fit together. A partial residency
    /// cannot recover a one-time setup cost over repeated requests.
    static func canRetain(_ path: GeneratedPath, limit: Int = defaultLimit, capacity: Int = defaultCapacity) -> Bool {
        path.blocks.count <= capacity && path.blocks.reduce(0) { $0 + $1.weightBytes } <= limit
    }

    static func canRetainGroup(
        _ path: GeneratedPath, shapes: Int, limit: Int = defaultLimit, capacity: Int = defaultCapacity
    ) -> Bool {
        shapes > 0 && shapes <= capacity && path.blocks.reduce(0) { $0 + $1.weightBytes } <= limit / shapes
    }

    /// A forward pass may share arbitrary intervals. Streaming reuses whole
    /// sets of blocks for a shape, so an LRU eviction cannot leave a partial
    /// decoder that recompiles earlier layers while evicting later ones.
    init(
        grouped: Bool = false, limit: Int? = nil, capacity: Int? = nil,
        halfPrecisionGPU: Bool = RegionCache.defaultHalfPrecisionGPU
    ) throws {
        self.grouped = grouped
        self.halfPrecisionGPU = halfPrecisionGPU
        let budgets = SiliconCapabilities.current().recommendedBudgets(availableBytes: Resources.current().available)
        let resolvedLimit = limit ?? min(Self.defaultLimit, budgets.regionCacheBytes)
        let resolvedCapacity = capacity ?? budgets.regionCacheCapacity
        self.limit = resolvedLimit
        self.capacity = resolvedCapacity
        let pool = try PreparationPool<Key, Entry>(
            capacity: resolvedCapacity, budget: resolvedLimit, cost: { $0.bytes })
        self.pool = pool
        let id = ExecutionLifecycle.shared.registerMemoryWarningHandler {
            Task(priority: .utility) { _ = await pool.evictUnpinned() }
        }
        evictionToken = EvictionToken(id)
    }

    func evictUnpinned() async -> Int {
        await pool.evictUnpinned()
    }

    func resident(rows: Int) async -> Set<String> {
        let costs = await pool.preparationMS
        return Set(costs.keys.compactMap { $0.rows == rows ? $0.block : nil })
    }

    func prepare(_ path: GeneratedPath, rows: Int, metal: MetalExecutor?) async throws -> (
        blocks: [RegionExecutable], setupMS: Double
    ) {
        guard !path.blocks.isEmpty else { return ([], 0) }
        var result = [RegionExecutable]()
        var setup = 0.0
        let groups = grouped ? [path.blocks] : path.blocks.map { [$0] }
        for blocks in groups {
            try Task.checkCancellation()
            let id = grouped ? path.id : blocks[0].id
            let key = Key(block: id, rows: rows, bytes: blocks.reduce(0) { $0 + $1.weightBytes })
            // Large paths can be retained by their live request, but cannot
            // crowd all other models out of this logical parameter budget.
            let entry: Entry
            let useFP16 = halfPrecisionGPU
            if key.bytes > limit {
                entry = try await Self.build(blocks, rows: rows, metal: metal, halfPrecisionGPU: useFP16)
            } else {
                entry = try await pool.withValue(key) {
                    try await Self.build(blocks, rows: rows, metal: metal, halfPrecisionGPU: useFP16)
                } use: { value, _ in value }
            }
            result.append(contentsOf: entry.blocks)
            setup += entry.setupMS
        }
        return (result, setup)
    }

    private static func build(
        _ blocks: [GeneratedBlock], rows: Int, metal: MetalExecutor?, halfPrecisionGPU: Bool
    ) async throws -> Entry {
        let start = ContinuousClock.now
        var result = [RegionExecutable]()
        for block in blocks {
            try Task.checkCancellation()
            switch block.target {
            case .gpu:
                guard let metal else { throw AdmissionFailure.unavailable }
                result.append(.gpu(
                    try GPURegion(
                        block.region, rows: rows, metal: metal, order: block.order,
                        halfPrecision: halfPrecisionGPU)))
            case .ane, .fusedANE, .tileANE, .fusedTileANE:
                result.append(.ane(
                    try await ANERegion.prepare(
                        block.region, rows: rows, fused: block.target.fused, tiled: block.target.tiled)))
            }
        }
        return Entry(blocks: result, setupMS: milliseconds(.now - start))
    }
}
