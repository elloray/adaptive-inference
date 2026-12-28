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
    static func placements(_ menus: [[Preference]], limit: Int) throws -> [[Preference]] {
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

/// Execute the dependency order selected at load time. Only fully materialized
/// NDArray outputs cross boundaries between Core AI calls. No writable
/// state, pointer alias contracts or implicit dtype conversions are allowed.
struct GraphPipeline: Sendable {
    private struct Call: Sendable {
        let program: Program
        let entry: String
        let bindings: [String: String]
        var retained: [String] = []
    }
    private let calls: [Call]
    let shape: [Int]
    let loading: [ProgramLoading]

    init(family: GraphFamily, spec: GraphFamily.Variant, pool: ProgramStore) async throws {
        var calls = [Call](), loading = [ProgramLoading]()
        for step in spec.steps {
            guard family.identity.hardware.preferences.contains(step.unit),
                let artifact = family.assets[step.asset]
            else { throw AdmissionFailure.unavailable }
            try artifact.summary.checkStateless(entry: step.entry)
            let (program, details) = try await pool.open(artifact, preference: step.unit)
            calls.append(Call(program: program, entry: step.entry, bindings: step.bindings))
            loading.append(details)
        }
        try self.init(calls, loading: loading, inputs: family.inputs, outputs: family.outputs)
    }

    /// The public reference and the discovered path must expose compatible
    /// tensor contracts. Only a later independent numerical check can qualify it.
    init(
        entry: String, route: Route, programs: [String: Program], loading: [String: ProgramLoading]
    ) throws {
        // A guarded mutable asset omits the system preference entirely.
        let original = programs[Preference.system.rawValue] ?? programs[Preference.cpu.rawValue]
        guard let reference = original?.descriptors[entry],
            reference.stateNames.isEmpty
        else { throw AdmissionFailure.unavailable }
        let inputs = Set(reference.inputNames)
        let outputs = Set(reference.outputNames)
        var calls = [Call](), details = [ProgramLoading]()
        var boundaries = [(inputs: [String], outputs: [String])]()
        var producer = [String: InferenceValue.Descriptor]()
        var required = [String: [Int]]()
        for stage in route.stages {
            guard case .coreAI(let unit) = stage.backend,
                let p = programs[unit.rawValue], let info = loading[unit.rawValue],
                let d = p.descriptors[stage.name], d.stateNames.isEmpty
            else { throw AdmissionFailure.unavailable }
            var bindings = [String: String]()
            for name in d.inputNames {
                let consumer = d.inputDescriptor(of: name)
                if inputs.contains(name) {
                    try Self.checkPort(consumer, reference.inputDescriptor(of: name))
                    guard case .ndArray(let port) = consumer else { throw AdmissionFailure.unavailable }
                    // One public input may be read by differently specialized
                    // stages. Intersect static constraints across all readers.
                    var dims = required[name] ?? port.shape
                    for i in dims.indices where port.shape[i] >= 0 {
                        try require(dims[i] < 0 || dims[i] == port.shape[i], "incompatible input shapes")
                        dims[i] = port.shape[i]
                    }
                    required[name] = dims
                } else {
                    try Self.checkPort(producer[name], consumer)
                }
                bindings[name] = name
            }
            for name in d.outputNames {
                let result = d.outputDescriptor(of: name)
                if outputs.contains(name) {
                    try Self.checkPort(result, reference.outputDescriptor(of: name))
                }
                producer[name] = result
            }
            boundaries.append((d.inputNames, d.outputNames))
            calls.append(Call(program: p, entry: stage.name, bindings: bindings))
            details.append(info)
        }
        let retained = try ProgramTopology.retained(inputs: inputs, outputs: outputs, steps: boundaries)
        for i in calls.indices { calls[i].retained = retained[i] }
        var shape = [Int]()
        for name in inputs.sorted() {
            guard let dims = required[name] else { throw AdaptiveError("missing graph input") }
            shape.append(dims.count + 1)
            shape += dims
        }
        self.calls = calls
        self.shape = shape
        self.loading = details
    }

    private init(
        _ calls: [Call], loading: [ProgramLoading], inputs: [String], outputs: Set<String>
    ) throws {
        var shape = [Int]()
        var previous: InferenceFunctionDescriptor?
        for call in calls {
            guard let d = call.program.descriptors[call.entry], d.stateNames.isEmpty else {
                throw AdaptiveError(
                    call.program.entryErrors[call.entry] ?? "missing or stateful pipeline function")
            }
            if let prior = previous {
                try Self.validate(call.bindings, from: prior, to: d)
            } else {
                try require(d.inputNames.sorted() == inputs, "different input contract")
                for name in inputs {
                    guard case .ndArray(let port) = d.inputDescriptor(of: name) else {
                        throw AdaptiveError("expected NDArray input")
                    }
                    shape.append(port.shape.count + 1)
                    shape += port.shape
                }
            }
            previous = d
        }
        guard let last = previous, Set(last.outputNames) == outputs else {
            throw AdaptiveError("different output contract")
        }
        self.calls = calls
        self.shape = shape
        self.loading = loading
    }

    static func checkPort(
        _ candidate: InferenceValue.Descriptor?, _ reference: InferenceValue.Descriptor?
    ) throws {
        guard case .ndArray(let x) = candidate, case .ndArray(let y) = reference,
            x.scalarType == y.scalarType, x.shape.count == y.shape.count,
            zip(x.shape, y.shape).allSatisfy({ $1 < 0 || $0 == $1 })
        else { throw AdaptiveError("changed public tensor contract") }
    }

    private static func validate(
        _ map: [String: String], from: InferenceFunctionDescriptor,
        to: InferenceFunctionDescriptor
    ) throws {
        try require(
            Set(map.keys) == Set(to.inputNames) && Set(map.values) == Set(from.outputNames),
            "incomplete graph boundary")
        for (next, prior) in map {
            try checkPort(from.outputDescriptor(of: prior), to.inputDescriptor(of: next))
        }
    }

    /// Family references are single functions. Separate assets may have
    /// unrelated hidden schedules even when their tensor contracts agree.
    var singleFunction: (program: Program, entry: String)? {
        guard calls.count == 1, let call = calls.first else { return nil }
        return (call.program, call.entry)
    }

    /// Static length variants often share one specialization. Keep its
    /// verified program alive while checking sibling entry descriptors.
    func sibling(_ step: GraphFamily.Step, in family: GraphFamily) throws -> GraphPipeline {
        guard let call = singleFunction, call.program.artifactDigest == step.digest,
            call.program.preference == step.unit, let asset = family.assets[step.asset],
            step.bindings.isEmpty else { throw AdmissionFailure.unavailable }
        try asset.summary.checkStateless(entry: step.entry)
        return try GraphPipeline(
            [Call(program: call.program, entry: step.entry, bindings: [:])],
            loading: loading, inputs: family.inputs, outputs: family.outputs)
    }

    /// The last function in a declared family must expose the full response.
    func acceptsFamilyOutput(_ observed: ProgramResponse) -> Bool {
        guard let last = calls.last, let d = last.program.descriptors[last.entry],
            Set(d.outputNames) == Set(observed.ports.keys) else { return false }
        return observed.ports.allSatisfy { name, value in
            guard case .ndArray(let port) = d.outputDescriptor(of: name) else { return false }
            return value.matches(port)
        }
    }

    func singleFunctionBill(
        _ id: String, shape: [Int], observed: ProgramResponse? = nil
    ) throws -> ColdCosts.Bill {
        guard let call = singleFunction else { throw AdmissionFailure.unavailable }
        return try ProgramCosts.function(
            call.program, entry: call.entry, route: id, shape: shape, observed: observed)
    }

    func accepts(_ dimensions: [Int]) -> Bool {
        shape.count == dimensions.count && zip(shape, dimensions).allSatisfy { $0 < 0 || $0 == $1 }
    }

    func run(_ input: FunctionInput) async throws -> [String: NDArray] {
        var values = input.tensors
        for call in calls {
            try Task.checkCancellation()
            let args = call.bindings.isEmpty ? values : try call.bindings.mapValues { try values.tensor($0) }
            var next = try await call.program.run(call.entry, inputs: args)
            for name in call.retained { next[name] = try values.tensor(name) }
            values = next
        }
        return values
    }
}
