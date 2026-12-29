import Foundation

/// A store of measured plans, separate from model artifacts and Core AI's own cache.
public struct PlanDirectory: Sendable {
    public let root: URL

    public static var defaultRoot: URL {
        #if os(iOS)
        URL.applicationSupportDirectory.appending(
            path: "AdaptiveInference/plans", directoryHint: .isDirectory)
        #else
        URL.cachesDirectory.appending(
            path: "AdaptiveInference/plans", directoryHint: .isDirectory)
        #endif
    }

    public init(_ root: URL = PlanDirectory.defaultRoot) {
        self.root = root
    }

    public func path(for identity: PlanIdentity) throws -> URL {
        let hash = try Evidence.digest(Evidence.data(identity))
        return root.appending(path: hash + ".json")
    }

    /// Power-independent path keyed on static silicon identity so mobile devices
    /// reuse plans across AC/Battery and Low Power Mode transitions.
    public func staticPath(for identity: PlanIdentity) throws -> URL {
        struct StaticKey: Encodable {
            let model: String
            let revision: String
            let hardware: StaticHardwareIdentity
            let routes: [Route]
        }
        let key = StaticKey(
            model: identity.model, revision: identity.revision,
            hardware: identity.hardware.staticIdentity, routes: identity.routes)
        let hash = try Evidence.digest(Evidence.data(key))
        return root.appending(path: "static-" + hash + ".json")
    }

    @discardableResult
    public func install(_ plan: Calibration) throws -> URL {
        try require(plan.identity.hardware == HardwareProfile.current(), "incompatible host")
        let path = try path(for: plan.identity)
        try plan.save(at: path)
        markExcludedFromBackup(path)
        return path
    }

    /// Install both exact and static-hardware-indexed copies on mobile so plans
    /// remain discoverable when battery state or Low Power Mode changes.
    @discardableResult
    public func installPortable(_ plan: Calibration) throws -> URL {
        try require(
            plan.identity.hardware.matchesStaticHardware(HardwareProfile.current()),
            "incompatible static host")
        let target = try staticPath(for: plan.identity)
        try plan.save(at: target)
        markExcludedFromBackup(target)
        if plan.identity.hardware == HardwareProfile.current() {
            let exact = try path(for: plan.identity)
            try? plan.save(at: exact)
            markExcludedFromBackup(exact)
        }
        return target
    }

    /// An explicitly selected file must match. A missing or corrupt automatic
    /// entry leaves the scheduler in its safe, uncalibrated state.
    public func load(
        for identity: PlanIdentity, explicit file: URL? = nil, allowPowerDecoupled: Bool = false
    ) throws -> Calibration? {
        if let file { return try Calibration.load(from: file, identity: identity) }
        let exact = try path(for: identity)
        if let hit = try? Calibration.load(from: exact, identity: identity) { return hit }
        guard allowPowerDecoupled else { return nil }
        let portable = try staticPath(for: identity)
        return try? Calibration.loadCompatible(from: portable, identity: identity)
    }

    private func markExcludedFromBackup(_ url: URL) {
        var mutable = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? mutable.setResourceValues(values)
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
