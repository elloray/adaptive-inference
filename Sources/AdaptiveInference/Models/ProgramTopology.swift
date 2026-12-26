import CoreAI
import Foundation

/// A model author opts into composition by defining a shared tensor namespace
/// for certain pure functions. The asset supplies no schedule or device names.
struct ProgramTopology: Sendable {
    struct Declaration: Decodable {
        let version: Int
        let entry: String
        let parts: [String]
    }

    let identity: PlanIdentity
    let entry: String?
    let paths: [Route]

    static func metadata(_ key: String, at url: URL) throws -> String? {
        let metadata = try AIModelAsset(contentsOf: url).metadata
        guard metadata.creatorDefinedMetadata[key] != nil else { return nil }
        // An invalid value is different from absent metadata. A malformed
        // sample bundle must not authorize use of the caller's own input.
        let value: String? = metadata[key]
        return value ?? ""
    }

    init(_ asset: Artifact) throws {
        let hardware = HardwareProfile.current()
        var routes = Preference.allCases.map { unit in
            Route(unit.rawValue, stages: [.init("graph", on: .coreAI(unit))])
        }
        let extra: [Route]
        if let source = try Self.metadata("adaptive.composition", at: asset.url) {
            try require(source.utf8.count <= 16_384, "oversized composition")
            let declaration = try JSONDecoder().decode(Declaration.self, from: Data(source.utf8))
            let chains = try Self.discover(declaration, in: asset.summary.entries)
            extra = try Self.placements(chains, on: hardware.preferences)
            entry = declaration.entry
        } else {
            extra = []
            entry = nil
        }
        paths = extra
        routes += extra
        identity = try PlanIdentity(
            model: asset.digest, revision: entry == nil ? "program-1" : "composable-1",
            routes: routes, hardware: hardware)
    }

    /// Find short, acyclic chains by exact named interfaces. Never infer
    /// mathematical equivalence from similar shapes or coincident function names.
    static func discover(
        _ model: Declaration, in entries: [ProgramSummary.Entry]
    ) throws -> [[String]] {
        try require(
            model.version == 1 && (2...16).contains(model.parts.count)
                && !model.parts.contains(model.entry) && Set(model.parts).count == model.parts.count,
            "invalid composition declaration")
        func find(_ name: String) throws -> ProgramSummary.Entry {
            guard !name.isEmpty, let item = entries.first(where: { $0.name == name }),
                item.states.isEmpty, !item.inputs.isEmpty, !item.outputs.isEmpty,
                !item.inputs.contains(""), !item.outputs.contains(""),
                Set(item.inputs).count == item.inputs.count, Set(item.outputs).count == item.outputs.count
            else { throw AdaptiveError("expected named stateless composition entry") }
            return item
        }
        let whole = try find(model.entry)
        let nodes = try model.parts.sorted().map(find)
        let output = Set(whole.outputs)
        var ready = [(ports: Set(whole.inputs), chain: [String](), used: Set(whole.inputs))]
        var found = [[String]]()
        var cursor = 0
        while cursor < ready.count && found.count < 4 {
            let item = ready[cursor]
            cursor += 1
            guard item.chain.count < 8 else { continue }
            for node in nodes where Set(node.inputs) == item.ports {
                let ports = Set(node.outputs)
                guard ports.isDisjoint(with: item.used) else { continue }
                let chain = item.chain + [node.name]
                if ports == output {
                    if chain.count >= 2 { found.append(chain) }
                    if found.count == 4 { break }
                } else if ready.count < 256 {
                    ready.append((ports, chain, item.used.union(ports)))
                }
            }
        }
        try require(!found.isEmpty, "no complete named path to the declared outputs")
        return found
    }

    static func placements(_ chains: [[String]], on preferences: Set<Preference>) throws -> [Route] {
        let units = Preference.allCases.filter { $0 != .system && preferences.contains($0) }
        guard !units.isEmpty, !chains.isEmpty else { return [] }
        var result = [Route]()
        for (index, chain) in chains.enumerated() {
            let menus = Array(repeating: units, count: chain.count)
            for path in try GraphFamily.placements(menus, limit: 16 / chains.count) {
                let id = "chain-\(index + 1)/" + path.map(\.rawValue).joined(separator: "/")
                let stages = zip(chain, path).map { Route.Stage($0, on: .coreAI($1)) }
                result.append(Route(id, stages: stages))
            }
        }
        return result
    }
}
