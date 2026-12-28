import CoreAI
import CoreML
import Foundation

/// One model per allowed compute-unit configuration. The MLModel and all
/// MLState instances it creates remain actor-isolated. There is no suspension
/// between a state update and copying the corresponding public outputs.
actor CoreMLExecutor {
    private struct Live {
        let state: MLState
        let lease: MemoryBudget.Reservation
        var calls: Int
    }

    private let model: MLModel
    private let source: CoreMLSource
    nonisolated let interface: CoreMLInterface
    nonisolated let preference: Preference
    private var sessions = [UUID: Live]()

    private init(model: sending MLModel, info: CoreMLImport, preference: Preference) {
        self.model = model
        source = info.source
        interface = info.interface
        self.preference = preference
    }

    static func prepare(_ info: CoreMLImport, on preference: Preference) async throws -> CoreMLExecutor {
        try Task.checkCancellation()
        try require(info.identity.routes.contains { $0.id == preference.rawValue }, "unavailable Core ML preference")
        let instance = try await MLModel.load(
            asset: info.source.asset(), configuration: preference.coreMLConfiguration)
        try Task.checkCancellation()
        let loaded = try CoreMLInterface(instance.modelDescription)
        try require(loaded == info.interface, "Core ML interface changed after specialization")
        return CoreMLExecutor(model: instance, info: info, preference: preference)
    }

    private func provider(_ inputs: [String: NDArray]) throws -> MLDictionaryFeatureProvider {
        try interface.validate(inputs)
        var bindings = [String: Any]()
        for (name, tensor) in inputs {
            let array: MLMultiArray
            switch tensor.scalarType {
            case .float16:
                let x = try tensor.values(Float16.self)
                try require(x.allSatisfy(\.isFinite), "nonfinite Core ML input")
                array = MLMultiArray(MLShapedArray<Float16>(scalars: x, shape: tensor.shape))
            case .float32:
                let x = try tensor.values(Float.self)
                try require(x.allSatisfy(\.isFinite), "nonfinite Core ML input")
                array = MLMultiArray(MLShapedArray<Float>(scalars: x, shape: tensor.shape))
            case .int32:
                array = MLMultiArray(MLShapedArray<Int32>(scalars: try tensor.values(Int32.self), shape: tensor.shape))
            default: throw AdaptiveError("unsupported Core ML input precision")
            }
            let value = MLFeatureValue(multiArray: array)
            guard model.modelDescription.inputDescriptionsByName[name]?.isAllowedValue(value) == true else {
                throw AdaptiveError("Core ML rejected input \(name)")
            }
            bindings[name] = value
        }
        return try MLDictionaryFeatureProvider(dictionary: bindings)
    }

    private static func copy(_ array: MLMultiArray) throws -> NDArray {
        let shape = array.shape.map(\.intValue)
        _ = try product(shape)
        // The system can return padded or strided views. Detach logical
        // values before another prediction is allowed to reuse the storage.
        switch array.dataType {
        case .float16:
            let values = Array(MLShapedArray<Float16>(array).scalars)
            try require(values.allSatisfy(\.isFinite), "nonfinite Core ML result")
            return try NDArray(values, shape)
        case .float32:
            let values = Array(MLShapedArray<Float>(array).scalars)
            try require(values.allSatisfy(\.isFinite), "nonfinite Core ML result")
            return try NDArray(values, shape)
        case .int32:
            return try NDArray(Array(MLShapedArray<Int32>(array).scalars), shape)
        default: throw AdaptiveError("unsupported Core ML output precision")
        }
    }

    private func predict(_ input: MLDictionaryFeatureProvider, using state: MLState?) throws -> [String: NDArray] {
        do {
            let result: any MLFeatureProvider
            if let state { result = try model.prediction(from: input, using: state) }
            else { result = try model.prediction(from: input) }
            var output = [String: NDArray]()
            for feature in interface.outputs {
                guard let array = result.featureValue(for: feature.name)?.multiArrayValue else {
                    throw AdaptiveError("missing Core ML output \(feature.name)")
                }
                let value = try Self.copy(array)
                try require(feature.accepts(value), "Core ML returned incompatible output \(feature.name)")
                output[feature.name] = value
            }
            try Task.checkCancellation()
            return output
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            let failure = error as NSError
            throw RegionExecutionFailure(domain: failure.domain, code: failure.code)
        }
    }

    func execute(
        _ input: FunctionInput, expected request: RequestClass, budget: MemoryBudget
    ) throws -> [String: NDArray] {
        try Task.checkCancellation()
        guard try interface.classify(input) == request else { throw AdaptiveError("changed Core ML request") }
        let lease = try budget.reserve(interface.stateBytes)
        defer { withExtendedLifetime(lease) {} }
        let state = interface.states.isEmpty ? nil : model.makeState()
        if input.entry == interface.entry {
            return try autoreleasepool { try predict(provider(input.tensors), using: state) }
        }
        var result = [String: NDArray]()
        let names = interface.inputs.map(\.name)
        for step in 0...request.expectedSteps {
            try Task.checkCancellation()
            let prefix = step == 0 ? "prefill/" : "decode/\(step - 1)/"
            let output = try autoreleasepool {
                let tensors = try SequenceBindings.read(input, names, prefix)
                return try predict(provider(tensors), using: state)
            }
            for (name, x) in output { result[prefix + name] = x }
        }
        return result
    }

    func step(
        _ inputs: [String: NDArray], session: UUID, replacing: Bool, budget: MemoryBudget
    ) throws -> [String: NDArray] {
        try Task.checkCancellation()
        return try autoreleasepool {
            // Complete validation before crossing the mutation boundary.
            let features = try provider(inputs)
            try Task.checkCancellation()
            if replacing {
                let key = try FunctionInput(interface.entry, inputs).request(ordered: interface.inputs.map(\.name))
                try interface.admit(key, budget: budget, resources: .current())
                let lease = try budget.reserve(interface.stateBytes)
                let fresh = Live(state: model.makeState(), lease: lease, calls: 1)
                let output = try predict(features, using: fresh.state)
                sessions[session] = fresh
                return output
            }
            guard var live = sessions[session], live.calls < Int.max else {
                throw AdaptiveError("start the Core ML session with prefill")
            }
            do {
                let output = try predict(features, using: live.state)
                live.calls += 1
                sessions[session] = live
                return output
            } catch {
                // Core ML may already have written the state before failing.
                sessions[session] = nil
                throw error
            }
        }
    }

    func calls(_ id: UUID) -> Int { sessions[id]?.calls ?? 0 }
    func reset(_ id: UUID) { sessions[id] = nil }
}
