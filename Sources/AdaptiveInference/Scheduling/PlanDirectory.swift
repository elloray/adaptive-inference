import Foundation

/// A store of measured plans, separate from model artifacts and Core AI's own cache.
public struct PlanDirectory: Sendable {
    public let root: URL

    public init(
        _ root: URL = URL.cachesDirectory.appending(
            path: "AdaptiveInference/plans", directoryHint: .isDirectory)
    ) {
        self.root = root
    }

    public func path(for identity: PlanIdentity) throws -> URL {
        let hash = try Evidence.digest(Evidence.data(identity))
        return root.appending(path: hash + ".json")
    }

    @discardableResult
    public func install(_ plan: Calibration) throws -> URL {
        try require(plan.identity.hardware == HardwareProfile.current(), "incompatible host")
        let path = try path(for: plan.identity)
        try plan.save(at: path)
        return path
    }

    /// An explicitly selected file must match. A missing or corrupt automatic
    /// entry leaves the scheduler in its safe, uncalibrated state.
    public func load(for identity: PlanIdentity, explicit file: URL? = nil) throws -> Calibration? {
        if let file { return try Calibration.load(from: file, identity: identity) }
        let path = try path(for: identity)
        return try? Calibration.load(from: path, identity: identity)
    }
}

public extension Calibration {
    /// Decode measurement input as data, then validate the candidate set and all
    /// rounds. A model package never supplies implementations for its route IDs.
    static func importMeasurements(_ url: URL) throws -> Self {
        let plan = try Evidence.read(Self.self, at: url)
        try plan.validate()
        return plan
    }
    var qualified: Set<String> {
        Set(matched.values.flatMap { $0.keys })
    }
}
