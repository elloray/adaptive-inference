import Foundation
import CoreAI

extension GraphFamily {
    struct Manifest: Decodable {
        let version: Int
        let function, baseline: String
        let variants: [Single]
        let pipelines: [Pipeline]?
    }

    struct Single: Decodable {
        let id, asset, digest, entry: String
        let unit: Preference?
    }

    struct Pipeline: Decodable {
        struct Part: Decodable {
            let asset, digest, entry: String
            let units: [Preference]?
            let bindings: [String: String]?
        }
        let id: String
        let stages: [Part]
    }

    struct Step: Sendable {
        let asset, digest, entry: String
        let unit: Preference
        let bindings: [String: String]
    }

    struct Variant: Sendable {
        let id: String
        let steps: [Step]
    }

    /// Missing device lists are open choices. Explicit lists remain strict.
    /// Use one hardware snapshot for discovery and the plan's identity.
    static func expand(
        _ manifest: Manifest,
        preferences: Set<Preference> = HardwareProfile.current().preferences
    ) throws -> [Variant] {
        let limit = 64
        let available = Preference.allCases.filter(preferences.contains)
        let pipelines = manifest.pipelines ?? []
        try require(
            available.contains(.system) && (1...limit).contains(manifest.variants.count)
                && pipelines.count <= limit - manifest.variants.count, "graph family size")
        var variants = [Variant]()
        for v in manifest.variants {
            for unit in v.unit.map({ [$0] }) ?? available {
                let id = v.unit != nil || unit == .system ? v.id : v.id + "/" + unit.rawValue
                variants.append(
                    Variant(
                        id: id,
                        steps: [
                            .init(asset: v.asset, digest: v.digest, entry: v.entry, unit: unit, bindings: [:])
                        ]))
            }
        }
        try require(variants.count + pipelines.count <= limit, "too many function variants")

        var seats = limit - variants.count
        var automatic = 0
        let menus = try pipelines.map { pipeline in
            try require(
                !pipeline.id.isEmpty && (2...16).contains(pipeline.stages.count), "invalid pipeline")
            let choices = try pipeline.stages.enumerated().map { index, stage in
                let units = stage.units ?? available
                try require(
                    !units.isEmpty && Set(units).count == units.count && !stage.entry.isEmpty
                        && (index == 0) == (stage.bindings ?? [:]).isEmpty, "malformed pipeline")
                return units
            }
            if pipeline.stages.contains(where: { $0.units == nil }) {
                automatic += 1
            } else {
                // A fixed manifest must retain every declared combination.
                seats -= try product(choices.map(\.count))
            }
            try require(seats >= automatic, "too many explicit pipeline variants")
            return choices
        }
        for (pipeline, choices) in zip(pipelines, menus) {
            let inferred = pipeline.stages.contains { $0.units == nil }
            let count = inferred ? seats / automatic : try product(choices.map(\.count))
            let paths = try placements(choices, limit: count)
            if inferred {
                seats -= paths.count
                automatic -= 1
            }
            for path in paths {
                let steps = zip(pipeline.stages, path).map { stage, unit in
                    Step(
                        asset: stage.asset, digest: stage.digest, entry: stage.entry, unit: unit,
                        bindings: stage.bindings ?? [:])
                }
                let id = pipeline.id + "/" + path.map(\.rawValue).joined(separator: "/")
                variants.append(Variant(id: id, steps: steps))
            }
        }
        try require(Set(variants.map(\.id)).count == variants.count, "ambiguous graph variant name")
        return variants
    }

    /// Exhaust small search spaces. For long open chains, try uniform placement
    /// first, then a single device change, starting with the central cut.
    private static func placements(_ menus: [[Preference]], limit: Int) throws -> [[Preference]] {
        if try product(menus.map(\.count)) <= limit {
            return menus.reduce([[]]) { partial, menu in
                partial.flatMap { prefix in menu.map { prefix + [$0] } }
            }
        }
        let choices = Preference.allCases.filter { unit in menus.contains { $0.contains(unit) } }
        let cuts = (1..<menus.count).sorted {
            abs(2 * $0 - menus.count) < abs(2 * $1 - menus.count)
        }
        var paths = [[Preference]]()
        var seen = Set<[Preference]>()
        for cut in [menus.count] + cuts {
            for a in choices {
                for b in choices where (cut == menus.count) == (a == b) {
                    let path = menus.enumerated().map { i, menu in
                        let target = i < cut ? a : b
                        return menu.contains(target) ? target : menu[0]
                    }
                    if seen.insert(path).inserted { paths.append(path) }
                    if paths.count == limit { return paths }
                }
            }
        }
        return paths
    }
}

/// A linear chain of synchronous boundaries between asynchronous Core AI
/// calls. Only fully materialized NDArray outputs cross them. No writable
/// state, pointer alias contracts or implicit dtype conversions are allowed.
struct GraphPipeline: Sendable {
    private struct Call: Sendable {
        let program: Program
        let entry: String
        let bindings: [String: String]
    }
    private let calls: [Call]
    let shape: [Int]
    let loading: [ProgramLoading]

    init(family: GraphFamily, spec: GraphFamily.Variant, pool: ProgramStore) async throws {
        var calls = [Call](), loading = [ProgramLoading]()
        var shape = [Int]()
        var previous: InferenceFunctionDescriptor?
        for step in spec.steps {
            guard family.identity.hardware.preferences.contains(step.unit),
                let artifact = family.assets[step.asset]
            else { throw AdmissionFailure.unavailable }
            try artifact.summary.checkStateless(entry: step.entry)
            let (program, details) = try await pool.open(artifact, preference: step.unit)
            guard let d = program.descriptors[step.entry], d.stateNames.isEmpty else {
                throw AdaptiveError(program.entryErrors[step.entry] ?? "missing or stateful pipeline function")
            }
            if let prior = previous {
                try Self.validate(step.bindings, from: prior, to: d)
            } else {
                try require(d.inputNames.sorted() == family.inputs, "different input contract")
                for name in family.inputs {
                    guard case .ndArray(let port) = d.inputDescriptor(of: name) else {
                        throw AdaptiveError("expected NDArray input")
                    }
                    shape.append(port.shape.count + 1)
                    shape += port.shape
                }
            }
            calls.append(Call(program: program, entry: step.entry, bindings: step.bindings))
            loading.append(details)
            previous = d
        }
        guard let last = previous, Set(last.outputNames) == family.outputs else {
            throw AdaptiveError("different output contract")
        }
        self.calls = calls
        self.shape = shape
        self.loading = loading
    }

    private static func validate(
        _ map: [String: String], from: InferenceFunctionDescriptor,
        to: InferenceFunctionDescriptor
    ) throws {
        try require(
            Set(map.keys) == Set(to.inputNames) && Set(map.values) == Set(from.outputNames),
            "incomplete graph boundary")
        for (next, prior) in map {
            guard case .ndArray(let x) = from.outputDescriptor(of: prior),
                case .ndArray(let y) = to.inputDescriptor(of: next),
                x.scalarType == y.scalarType, x.shape.count == y.shape.count,
                zip(x.shape, y.shape).allSatisfy({ $1 < 0 || $0 == $1 })
            else { throw AdaptiveError("incompatible intermediate tensor") }
        }
    }

    func run(_ input: FunctionInput) async throws -> [String: NDArray] {
        var values = input.tensors
        for call in calls {
            try Task.checkCancellation()
            let args = call.bindings.isEmpty ? values : try call.bindings.mapValues { try values.tensor($0) }
            values = try await call.program.run(call.entry, inputs: args)
        }
        return values
    }
}
