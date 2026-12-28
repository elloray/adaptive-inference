import Foundation
import Metal

public struct ProbeReading: Codable, Sendable {
    public let name: String
    public let setupMS, firstMS, warmMS, maximumError: Double?
    public let failure: String?
    public var qualified: Bool { failure == nil && (maximumError ?? .infinity) < 0.005 }
}

/// Short, synchronized capability probes. These readings cannot install an
/// inference plan. Only complete workload measurements feed the scheduler.
public struct Profile: Codable, Sendable {
    public let hardware: HardwareProfile
    public let resources: Resources
    public let readings: [ProbeReading]
    public let graph: String?
    public let schema: Int

    public struct Transform: Sendable {
        public let asset: Artifact
        public let entry: String
        public let input, reference: [Float]
        public init(asset: Artifact, entry: String, input: [Float], reference: [Float]) {
            self.asset = asset
            self.entry = entry
            self.input = input
            self.reference = reference
        }
    }

    private typealias Run = @Sendable () async throws -> [Float]

    private static func probe(
        _ name: String, reference: [Float], iterations: Int,
        prepare: () async throws -> Run
    ) async throws -> ProbeReading {
        do {
            let start = ContinuousClock.now
            let call = try await prepare()
            let prepared = ContinuousClock.now
            var worst = 0.0, firstMS = 0.0
            var times = [Double]()
            for i in 0...iterations {
                try Task.checkCancellation()
                let tick = ContinuousClock.now
                let result = try await call()
                let duration = milliseconds(.now - tick)
                if i == 0 { firstMS = duration } else { times.append(duration) }
                let actual = try Matrix(rows: 1, columns: result.count, result)
                let expected = try Matrix(rows: 1, columns: reference.count, reference)
                worst = max(worst, try actual.relativeError(to: expected))
            }
            return ProbeReading(
                name: name, setupMS: milliseconds(prepared - start), firstMS: firstMS,
                warmMS: median(times), maximumError: worst, failure: worst < 0.005 ? nil : "numerical gate")
        } catch is CancellationError { throw CancellationError() } catch {
            return ProbeReading(
                name: name, setupMS: nil, firstMS: nil, warmMS: nil, maximumError: nil,
                failure: String(describing: type(of: error)))
        }
    }

    public static func measure(transform: Transform? = nil, iterations: Int = 12) async throws -> Self {
        try require((1...10000).contains(iterations), "invalid probe count")
        let hardware = HardwareProfile.current()
        var probes = [ProbeReading]()
        let size = 96
        let x = try Matrix(rows: size, columns: size, (0..<size * size).map { sinf(Float($0)) })
        let identity = try Matrix(
            rows: size, columns: size,
            (0..<size * size).map {
                $0 / size == $0 % size ? 1 : 0
            })
        probes.append(
            try await probe("host-copy", reference: x.elements, iterations: iterations) {
                { x.elements.withUnsafeBufferPointer { Array($0) } }
            })
        probes.append(
            try await probe("accelerate", reference: x.elements, iterations: iterations) {
                { try ProjectionDevice.cpu.project(x, weights: identity).elements }
            })
        probes.append(
            try await probe("mps", reference: x.elements, iterations: iterations) {
                let device = try MetalExecutor()
                return { try ProjectionDevice.gpu(device).project(x, weights: identity).elements }
            })
        if let transform {
            for unit in Preference.allCases {
                probes.append(
                    try await probe(
                        "coreai/" + unit.rawValue, reference: transform.reference, iterations: iterations
                    ) {
                        let runner = try await BoundFunction(
                            asset: transform.asset, entry: transform.entry, preference: unit)
                        return { try await runner.run(transform.input, storage: .managed).values }
                    })
            }
        }
        return Profile(
            hardware: hardware, resources: .current(), readings: probes, graph: transform?.asset.digest,
            schema: 1)
    }

    private struct Saved: Codable {
        let data: Profile
        let checksum: String
    }

    public func save(at file: URL) throws {
        try Evidence.save(Saved(data: self, checksum: Evidence.digest(Evidence.data(self))), at: file)
    }

    public static func load(from file: URL, graph: String? = nil) throws -> Self {
        let box = try Evidence.read(Saved.self, at: file)
        let checksum = try Evidence.digest(Evidence.data(box.data))
        try require(
            box.checksum == checksum && box.data.schema == 1 && box.data.graph == graph
                && box.data.hardware == .current(), "incompatible profile")
        return box.data
    }
}
