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
        let unit: Preference
    }

    struct Pipeline: Decodable {
        struct Part: Decodable {
            let asset, digest, entry: String
            let units: [Preference]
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

    /// The package declares the legal device choices at each closed boundary.
    /// Enumerate a bounded Cartesian product before specializing any model.
    static func expand(_ manifest: Manifest) throws -> [Variant] {
        let limit = 64
        try require((1...limit).contains(manifest.variants.count), "graph family size")
        var variants = manifest.variants.map { v in
            Variant(
                id: v.id,
                steps: [.init(asset: v.asset, digest: v.digest, entry: v.entry, unit: v.unit, bindings: [:])])
        }
        for pipeline in manifest.pipelines ?? [] {
            try require(
                !pipeline.id.isEmpty && (2...16).contains(pipeline.stages.count),
                "invalid pipeline")
            var paths: [[Step]] = [[]]
            for (index, stage) in pipeline.stages.enumerated() {
                let bindings = stage.bindings ?? [:]
                try require(
                    !stage.units.isEmpty && Set(stage.units).count == stage.units.count
                        && paths.count <= (limit - variants.count) / stage.units.count
                        && (index == 0) == bindings.isEmpty && !stage.entry.isEmpty,
                    "unbounded or malformed pipeline")
                paths = paths.flatMap { prefix in
                    stage.units.map { unit in
                        prefix + [
                            Step(
                                asset: stage.asset, digest: stage.digest, entry: stage.entry,
                                unit: unit, bindings: bindings)
                        ]
                    }
                }
            }
            for path in paths {
                variants.append(
                    Variant(
                        id: pipeline.id + "/" + path.map { $0.unit.rawValue }.joined(separator: "/"),
                        steps: path))
            }
        }
        return variants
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
