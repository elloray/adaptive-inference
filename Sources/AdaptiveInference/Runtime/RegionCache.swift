import CoreML
import Foundation

/// A pure Swift client of the public, in-memory Core ML loader. The compute
/// unit setting permits CPU fallback and does not attest physical placement.
actor ANERegion {
    private let model: MLModel
    private let rows, inputWidth, outputWidth: Int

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
        let rows: Int
    }
    private struct Entry: Sendable {
        let block: RegionExecutable
        let setupMS: Double
    }
    private let pool: PreparationPool<Key, Entry>

    init(largestBlockBytes: Int) throws {
        // Count logical parameter copies. Neither framework reports the
        // physical footprint of compiled state or driver-private buffers.
        let capacity = min(16, (192 << 20) / max(1, largestBlockBytes))
        pool = try PreparationPool(capacity: capacity)
    }

    func resident(rows: Int) async -> Set<String> {
        let costs = await pool.preparationMS
        return Set(costs.keys.compactMap { $0.rows == rows ? $0.block : nil })
    }

    func prepare(_ path: GeneratedPath, rows: Int, metal: MetalExecutor?) async throws -> (
        blocks: [RegionExecutable], setupMS: Double
    ) {
        var result = [RegionExecutable]()
        var setup = 0.0
        for block in path.blocks {
            try Task.checkCancellation()
            let key = Key(block: block.id, rows: rows)
            let entry = try await pool.withValue(key) {
                let start = ContinuousClock.now
                let executable: RegionExecutable
                switch block.target {
                case .gpu:
                    guard let metal else { throw AdmissionFailure.unavailable }
                    executable = .gpu(try GPURegion(block.region, rows: rows, metal: metal))
                case .ane, .fusedANE, .tileANE, .fusedTileANE:
                    executable = .ane(
                        try await ANERegion.prepare(
                            block.region, rows: rows, fused: block.target.fused, tiled: block.target.tiled))
                }
                return Entry(block: executable, setupMS: milliseconds(.now - start))
            } use: { value, _ in value }
            result.append(entry.block)
            setup += entry.setupMS
        }
        return (result, setup)
    }
}
