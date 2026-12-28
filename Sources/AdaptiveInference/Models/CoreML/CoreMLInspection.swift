import CoreML
import Foundation

/// Aggregate only the information the system exposes. A device preference
/// is not a trace. The weight is relative, may be absent, and has no units.
public struct CoreMLInventory: Encodable, Sendable {
    public private(set) var operations = [String: Int]()
    public private(set) var opaqueSections = 0
    public private(set) var preferred = [String: Int]()
    public private(set) var supported = [String: Int]()
    public private(set) var weightedOperations = 0
    public private(set) var relativeWeightByPreference = [String: Double]()

    private static func label(_ device: MLComputeDevice) -> String {
        switch device {
        case .cpu: return "cpu"
        case .gpu: return "gpu"
        case .neuralEngine: return "ane"
        @unknown default: return "other"
        }
    }

    private mutating func record(
        _ name: String, _ usage: MLComputePlan.DeviceUsage?, _ cost: MLComputePlan.Cost? = nil
    ) {
        operations[name, default: 0] += 1
        guard let usage else { return }
        let device = Self.label(usage.preferred)
        preferred[device, default: 0] += 1
        for item in Set(usage.supported.map(Self.label)) {
            supported[item, default: 0] += 1
        }
        if let weight = cost?.weight, weight.isFinite, weight >= 0 {
            weightedOperations += 1
            relativeWeightByPreference[device, default: 0] += weight
        }
    }

    init(_ structure: MLModelStructure?, plan: MLComputePlan? = nil) {
        guard let structure else { opaqueSections = 1; return }
        var pending = [structure]
        while let current = pending.popLast() {
            switch current {
            case .neuralNetwork(let network):
                for layer in network.layers {
                    record(layer.type, plan?.deviceUsage(for: layer))
                }
            case .program(let program):
                var blocks = program.functions.values.map(\.block)
                while let block = blocks.popLast() {
                    for op in block.operations {
                        record(op.operatorName, plan?.deviceUsage(for: op), plan?.estimatedCost(of: op))
                        blocks.append(contentsOf: op.blocks)
                    }
                }
            case .pipeline(let pipeline): pending.append(contentsOf: pipeline.subModels)
            case .unsupported: opaqueSections += 1
            @unknown default: opaqueSections += 1
            }
        }
    }

    var permitsMutableANE: Bool {
        guard opaqueSections == 0, !operations.isEmpty else { return false }
        return !operations.keys.contains { name in
            name.lowercased().filter(\.isLetter).contains("sliceupdate")
        }
    }
}

struct CoreMLImport: Sendable {
    let source: CoreMLSource
    let interface: CoreMLInterface
    let inventory: CoreMLInventory
    let baseline: Preference
    let identity: PlanIdentity

    init(at root: URL, options: LoadOptions) async throws {
        let source = try await CoreMLSource.open(root, options: options)
        let asset = try source.asset()
        let description = try await asset.modelDescription
        let interface = try CoreMLInterface(description)
        let structure = try? await MLModelStructure.load(asset: source.asset())
        try Task.checkCancellation()
        let inventory = CoreMLInventory(structure)
        let hardware = HardwareProfile.current()
        var units = hardware.preferences
        // Never ask the framework to specialize an opaque state writer or a
        // dynamic slice update on ANE, even through the default .all mask.
        let restrict = !interface.states.isEmpty && !inventory.permitsMutableANE
        if restrict { units.subtract([.system, .ane]) }
        let routes = units.sorted { $0.rawValue < $1.rawValue }.map { unit in
            Route(unit.rawValue, stages: [.init(interface.entry, on: .coreML(unit))])
        }
        self.source = source
        self.interface = interface
        self.inventory = inventory
        baseline = restrict ? .cpu : .system
        identity = try PlanIdentity(model: source.digest, revision: "coreml-1", routes: routes, hardware: hardware)
    }
}

public struct CoreMLInspection: Encodable, Sendable {
    public let kind = "coreML"
    public let digest: String
    public let interface: CoreMLInterface
    public let candidates: [Route]
    public let baseline: Preference
    public let structure: CoreMLInventory
    /// Optional system estimate for the baseline mask, obtained on demand.
    public let baselineEstimate: CoreMLInventory?
}

public extension Adaptive {
    static func inspectCoreML(model: URL, options: LoadOptions = .init()) async throws -> CoreMLInspection {
        let root = model.standardizedFileURL.resolvingSymlinksInPath()
        let info = try await CoreMLImport(at: root, options: options)
        let plan = try? await MLComputePlan.load(
            asset: info.source.asset(), configuration: info.baseline.coreMLConfiguration)
        try Task.checkCancellation()
        try info.source.verify()
        return CoreMLInspection(
            digest: info.identity.model, interface: info.interface, candidates: info.identity.routes,
            baseline: info.baseline, structure: info.inventory,
            baselineEstimate: plan.map { CoreMLInventory($0.modelStructure, plan: $0) })
    }
}
