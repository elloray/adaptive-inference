import CoreAI
import Foundation

/// A model author opts into composition by defining a shared tensor namespace
/// for certain pure functions. The asset supplies no schedule or device names.
struct ProgramTopology: Sendable {
    private static let maxStages = 8
    private static let maxChains = 4

    struct Declaration: Decodable {
        let version: Int
        let entry: String
        let parts: [String]
    }

    let identity: PlanIdentity
    let baseline: Preference
    let sequence: SequenceSession.Contract?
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
        sequence = try asset.declaredSequence()
        let guarded = asset.summary.hasMutableSliceUpdate
        baseline = guarded ? .cpu : .system
        let preferences = Preference.allCases.filter { !guarded || $0 == .cpu || $0 == .gpu }
        var routes = preferences.map { unit in
            Route(unit.rawValue, stages: [.init("graph", on: .coreAI(unit))])
        }
        let extra: [Route]
        if let source = try Self.metadata("adaptive.composition", at: asset.url) {
            try require(source.utf8.count <= 16_384, "oversized composition")
            let declaration = try JSONDecoder().decode(Declaration.self, from: Data(source.utf8))
            let chains = try Self.discover(declaration, in: asset.summary.entries)
            extra = try Self.placements(
                chains, on: hardware.preferences.intersection(preferences), entries: asset.summary.entries)
            entry = declaration.entry
        } else {
            extra = []
            entry = nil
        }
        paths = extra
        routes += extra
        // Feedback can also be inferred between stateless functions.
        // Old plans predate the current binding and token-domain checks.
        let stateful = sequence != nil || asset.summary.entries.contains { !$0.states.isEmpty }
        let revision = guarded ? "guarded-state-3"
            : (stateful ? "program-state-3" : (entry == nil ? "program-2" : "composable-3"))
        identity = try PlanIdentity(
            model: asset.digest, revision: revision,
            routes: routes, hardware: hardware)
    }

    /// Find small acyclic subgraphs by exact named interfaces. Never infer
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
        let roots = Set(whole.inputs)
        let outputs = Set(whole.outputs)
        try require(roots.isDisjoint(with: outputs), "composition needs distinct external names")

        // Work backwards from a required output. This avoids spending the
        // search budget on unused stages or permutations of independent arms.
        typealias Entry = ProgramSummary.Entry
        typealias Search = (needs: Set<String>, assigned: Set<String>, selected: [Entry])
        var pending: [Search] = [(outputs, roots, [])]
        var cursor = 0
        var solutions = [[String]]()
        while cursor < pending.count && solutions.count < maxChains {
            let item = pending[cursor]
            cursor += 1
            if let port = item.needs.subtracting(item.assigned).min() {
                guard item.selected.count < maxStages else { continue }
                for node in nodes where node.outputs.contains(port) {
                    if pending.count >= 256 { break }
                    guard item.assigned.isDisjoint(with: node.outputs) else { continue }
                    pending.append(
                        (
                            item.needs.union(node.inputs), item.assigned.union(node.outputs),
                            item.selected + [node]
                        ))
                }
                continue
            }
            // Every declared input and produced value has a consumer. A name
            // may have several readers but cannot have two writers.
            guard item.selected.count >= 2 && item.needs == item.assigned else { continue }
            var waiting = item.selected.sorted { $0.name < $1.name }
            var ready = roots
            var order = [String]()
            while let index = waiting.firstIndex(where: { ready.isSuperset(of: $0.inputs) }) {
                let step = waiting.remove(at: index)
                order.append(step.name)
                ready.formUnion(step.outputs)
            }
            if waiting.isEmpty { solutions.append(order) }
        }
        try require(!solutions.isEmpty, "no complete acyclic composition to the declared outputs")
        return solutions
    }

    /// Keep a residual or shared tensor until its last reader. No earlier
    /// stage can read the value of a later stage, even when the names match.
    static func retained(
        inputs: Set<String>, outputs: Set<String>,
        steps: [(inputs: [String], outputs: [String])]
    ) throws -> [[String]] {
        var retained = Array(repeating: [String](), count: steps.count)
        var needed = outputs
        var written = Set<String>()
        for index in steps.indices.reversed() {
            let step = steps[index]
            try require(
                needed.isSuperset(of: step.outputs) && written.isDisjoint(with: step.outputs)
                    && inputs.isDisjoint(with: step.outputs),
                "unused result or duplicate tensor producer")
            written.formUnion(step.outputs)
            needed.subtract(step.outputs)
            retained[index] = needed.sorted()
            needed.formUnion(step.inputs)
        }
        try require(needed == inputs, "unresolved graph input")
        return retained
    }

    /// Two branches may interleave in the execution order. Grow islands along
    /// producer/reader edges only, ignoring shared external inputs.
    private static func islands(in steps: [ProgramSummary.Entry]) -> [[Int]] {
        var writer = [String: Int]()
        var readersAndWriter = [String: Set<Int>]()
        var neighbors = Array(repeating: Set<Int>(), count: steps.count)
        for (i, step) in steps.enumerated() {
            for input in step.inputs {
                guard let source = writer[input] else { continue }
                neighbors[source].insert(i)
                neighbors[i].insert(source)
                readersAndWriter[input, default: [source]].insert(i)
            }
            for output in step.outputs { writer[output] = i }
        }

        // Keep both ends outside the island. At eight calls there are at
        // most 63 nonempty subsets, disjoint from the single-cut proposals.
        let middle = 1..<(steps.count - 1)
        var regions = middle.map { Set([$0]) }
        var seen = Set(regions)
        var cursor = 0
        while cursor < regions.count {
            let region = regions[cursor]
            cursor += 1
            for member in region {
                for next in neighbors[member] where middle.contains(next) && !region.contains(next) {
                    let expanded = region.union([next])
                    if seen.insert(expanded).inserted { regions.append(expanded) }
                }
            }
        }

        // Count each boundary value once even when several stages read it.
        // This is a search heuristic. Only calibration can rank actual costs.
        let scored = regions.map { region in
            let crossings = readersAndWriter.values.count {
                !region.isDisjoint(with: $0) && !$0.isSubset(of: region)
            }
            let imbalance = abs(steps.count - 2 * region.count)
            return (indices: region.sorted(), crossings: crossings, imbalance: imbalance)
        }
        return scored.sorted {
            if $0.crossings != $1.crossings { return $0.crossings < $1.crossings }
            if $0.imbalance != $1.imbalance { return $0.imbalance < $1.imbalance }
            return $0.indices.lexicographicallyPrecedes($1.indices)
        }.map { $0.indices }
    }

    static func placements(
        _ chains: [[String]], on preferences: Set<Preference>, entries: [ProgramSummary.Entry] = []
    ) throws -> [Route] {
        let units = Preference.allCases.filter { $0 != .system && preferences.contains($0) }
        guard !units.isEmpty, !chains.isEmpty else { return [] }
        try require(chains.count <= maxChains, "too many composition chains")
        let limit = 16 / chains.count
        var result = [Route]()
        for (index, chain) in chains.enumerated() {
            let menus = Array(repeating: units, count: chain.count)
            var paths = try GraphFamily.placements(menus, limit: limit)
            if !entries.isEmpty, (4...maxStages).contains(chain.count),
                units.count < limit, try product(menus.map(\.count)) > limit
            {
                let steps = chain.compactMap { name in entries.first { $0.name == name } }
                try require(steps.count == chain.count, "missing composition entry")
                // Preserve uniform preferences and split the remaining budget
                // between central cuts and connected islands.
                let keep = (limit + units.count) / 2
                var proposals = Array(paths.prefix(keep))
                search: for island in islands(in: steps) {
                    for outside in units {
                        for inside in units where inside != outside {
                            proposals.append(chain.indices.map { island.contains($0) ? inside : outside })
                            if proposals.count == limit { break search }
                        }
                    }
                }
                proposals += paths.dropFirst(keep).prefix(limit - proposals.count)
                paths = proposals
            }
            for path in paths {
                let id = "chain-\(index + 1)/" + path.map(\.rawValue).joined(separator: "/")
                let stages = zip(chain, path).map { Route.Stage($0, on: .coreAI($1)) }
                result.append(Route(id, stages: stages))
            }
        }
        return result
    }
}
