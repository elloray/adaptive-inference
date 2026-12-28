import CoreAI
import Foundation

/// A measured mix of continuation lengths for a caller who does not know
/// its horizon. Qualification is stricter than for a single closed request.
/// Neither a prefill measurement nor an average of unrelated timings can
/// populate the open-stream class.
struct OpenStreamCalibration: Workload {
    struct Trial: Sendable {
        let source: FunctionInput
        let known: RequestClass
        let prompt: [String: NDArray]
        let tokens: [[String: NDArray]]

        init(_ input: FunctionInput, model: EditableModel, pair: EncoderDecoder? = nil) throws {
            if let pair {
                let key = try pair.classify(input)
                var prefix = input.tensors
                guard let next = prefix.removeValue(forKey: "continuation"), key.expectedSteps > 0 else {
                    throw AdaptiveError("expected continuation examples")
                }
                source = input
                known = key
                prompt = prefix
                tokens = try pair.decoder.program.splitRows(
                    [pair.decoder.program.inputs[0].name: next], count: key.expectedSteps)
                return
            }
            let (prompt, values) = try model.ports(input)
            let key = try model.sequenceRequest(input)
            guard let values, key.expectedSteps > 0 else { throw AdaptiveError("expected continuation examples") }
            self.source = input
            self.known = key
            self.prompt = prompt
            tokens = try model.program.splitRows(values, count: key.expectedSteps)
        }
    }

    struct Group {
        let key: RequestClass
        let sets: [CalibrationSet<FunctionInput>]
        let allowed: Set<String>
        let mix: Calibration.ContinuationMix

        func samples(_ model: EditableModel, pair: EncoderDecoder? = nil) throws -> CalibrationSet<Trial> {
            func trial(_ sample: FunctionInput) throws -> Trial {
                try Task.checkCancellation()
                return try Trial(sample, model: model, pair: pair)
            }
            let digest = try Evidence.digest(Evidence.data(["interactive-1"] + sets.map(\.digest)))
            return try CalibrationSet(
                examples: sets.flatMap { try $0.examples.map(trial) },
                qualification: sets.flatMap { try $0.qualification.map(trial) },
                sequenceDigest: digest)
        }
    }

    let model: EditableModel
    let key: RequestClass
    let allowed: Set<String>
    private let pair: EncoderDecoder?

    init(model: EditableModel, key: RequestClass, allowed: Set<String>, pair: EncoderDecoder? = nil) {
        self.model = pair?.decoder ?? model
        self.key = key
        self.allowed = allowed
        self.pair = pair
    }

    var baseline: String { pair?.baseline ?? model.baseline }
    var identity: PlanIdentity { pair?.identity ?? model.identity }
    var graphExecutions: [String: GraphExecution] { pair?.graphExecutions ?? model.graphExecutions }
    var resident: Set<String> {
        get async {
            if let pair { return (await pair.residentRoutes(for: key)).intersection(allowed) }
            return (await model.residentRoutes(for: key)).intersection(allowed)
        }
    }

    /// Keep a horizon mix only when every participating closed class
    /// independently qualified the route. No additional application data
    /// are captured. The mixed work is timed again from the original inputs.
    static func groups(
        _ sets: [CalibrationSet<FunctionInput>], model: EditableModel, plan: Calibration,
        pair: EncoderDecoder? = nil
    ) throws -> [Group] {
        guard let compiler = model.streaming else { return [] }
        typealias SetAndKey = (samples: CalibrationSet<FunctionInput>, key: RequestClass)
        let entry = pair == nil ? StreamCompiler.phase : EncoderDecoder.entry
        let phase = pair == nil ? StreamCompiler.openPhase : EncoderDecoder.openEntry
        var buckets = [[Int]: [SetAndKey]]()
        for set in sets where set.examples.first?.entry == entry {
            let sample = set.examples[0]
            let request = try pair?.classify(sample) ?? model.sequenceRequest(sample)
            guard request.expectedSteps > 0 else { continue }
            buckets[request.shape, default: []].append((set, request))
        }
        let measured = plan.matched
        var result = [Group]()
        for shape in buckets.keys.sorted(by: { $0.lexicographicallyPrecedes($1) }) {
            guard let cohort = buckets[shape], Set(cohort.map { $0.key.expectedSteps }).count >= 2 else { continue }
            let key = RequestClass(phase, shape: shape)
            var candidates = pair.map { Set($0.pairs.keys) }
                ?? compiler.available(key, capacity: shape[0] + 1, interactive: true)
            // Bound the number of short-lived tensor objects in the additional
            // pass. Large input sets keep their normal closed-request plans.
            var remaining = SequenceBindings.maximumSteps
            for batch in cohort {
                guard let hits = measured[batch.key] else { candidates.removeAll(); break }
                candidates.formIntersection(hits.keys)
                let tensors = (model.program.inputs.count + 1) * batch.key.expectedSteps
                let runs = batch.samples.examples.count + batch.samples.qualification.count
                guard runs <= remaining / tensors else { candidates.removeAll(); break }
                remaining -= runs * tensors
            }
            guard candidates.contains(plan.baseline), candidates.count >= 2 else { continue }
            let bins = cohort.map { batch in
                Calibration.ContinuationMix.Bin(
                    source: batch.key, examples: batch.samples.examples.count,
                    qualification: batch.samples.qualification.count)
            }
            result.append(Group(
                key: key, sets: cohort.map { $0.samples }, allowed: candidates, mix: .init(request: key, bins: bins)))
        }
        return result
    }

    static func enrich(
        _ closed: Calibration, model: EditableModel, sets: [CalibrationSet<FunctionInput>], power: Calibrator.Meter?,
        pair: EncoderDecoder? = nil
    ) async throws -> Calibration {
        let cohorts = try groups(sets, model: model, plan: closed, pair: pair)
        guard !cohorts.isEmpty else { return closed }
        var records = closed.observations
        var rejected = closed.rejections ?? []
        var mixes = [Calibration.ContinuationMix]()
        for cohort in cohorts {
            try Task.checkCancellation()
            let probe = Self(model: model, key: cohort.key, allowed: cohort.allowed, pair: pair)
            do {
                let timed = try await Calibrator.fit(
                    probe, sets: [cohort.samples(model, pair: pair)], rounds: closed.rounds, power: power,
                    equivalent: probe.equivalent)
                records += timed.observations
                mixes.append(cohort.mix)
                let reasons = timed.rejections ?? []
                rejected += reasons
                for route in timed.failures.keys.sorted() where !reasons.contains(where: { $0.route == route }) {
                    rejected.append(.init(request: cohort.key, route: route, reason: "interactive qualification failed"))
                }
            } catch is AdmissionFailure {
                // Memory can change between the closed and optional open pass.
                // Keep the measured classes and omit this entire open class.
                try Task.checkCancellation()
            }
        }
        return try Calibration(
            identity: closed.identity, observations: records, rounds: closed.rounds,
            baseline: closed.baseline, failures: closed.failures, rejections: rejected, continuationMixes: mixes)
    }

    func classify(_ input: Trial) throws -> RequestClass {
        try require(input.known.shape == key.shape && !input.tokens.isEmpty, "inconsistent interactive sample")
        return key
    }

    func available(for request: RequestClass) async -> Set<String> { request == key ? allowed : [] }

    func bindReference(_ request: RequestClass, resources: Resources) async throws -> BoundRoute<Trial, [NDArray]> {
        guard request == key else { throw AdmissionFailure.unavailable }
        return BoundRoute { sample in
            let reference: BoundRoute<FunctionInput, [String: NDArray]>
            if let pair { reference = try await pair.bindReference(sample.known, resources: resources) }
            else { reference = try await model.bindReference(sample.known, resources: resources) }
            let expected = try await reference.run(sample.source)
            let full = try model.program.outputMatrix(
                expected.tensor(model.summary.output), width: model.summary.outputWidth)
            let rows = sample.known.shape[pair == nil ? 0 : 1]
            var result = [try model.program.array(full.taking(0..<rows))]
            for i in rows..<full.rows {
                try Task.checkCancellation()
                result.append(try model.program.array(full.taking(i..<(i + 1))))
            }
            return result
        }
    }

    func bind(_ request: RequestClass, route: String, resources: Resources) async throws -> BoundRoute<Trial, [NDArray]> {
        guard request == key, allowed.contains(route), let compiler = model.streaming else {
            throw AdmissionFailure.unavailable
        }
        if let pair {
            let bound = try await pair.prepare(request, route: route, resources: resources)
            let prefix = RequestClass(EncoderDecoder.entry, shape: request.shape)
            let program = pair.decoder.program
            return BoundRoute(setupMS: bound.setupMS) { sample in
                let input = FunctionInput(EncoderDecoder.entry, sample.prompt)
                let first = try await bound.start(pair.inputs(input, key: prefix))
                var state = first.state
                var output = [try program.array(first.prefill)]
                for token in sample.tokens {
                    try Task.checkCancellation()
                    let input = try program.matrix(token, limit: 1)
                    if state.decoder.position == state.decoder.capacity {
                        _ = try state.decoder.grow(resources: .current())
                    }
                    let row = try await state.append(input)
                    output.append(try program.array(row))
                }
                return output
            }
        }
        let prepared = try await compiler.bind(
            request, route: route, capacity: request.shape[0] + 1, resources: resources, allowGrowth: true)
        let program = model.program
        return BoundRoute(setupMS: prepared.setupMS) { sample in
            // Match interactive bindings and output fences, with no gaps
            // between calls. The planner did not receive the token count.
            var state = try prepared.makeState()
            let prompt = try program.matrix(sample.prompt, limit: prepared.promptRows)
            let first = try await state.append(prompt)
            var output = [try program.array(first)]
            for token in sample.tokens {
                try Task.checkCancellation()
                let input = try program.matrix(token, limit: 1)
                if state.position == state.capacity { _ = try state.grow(resources: .current()) }
                let row = try await state.append(input)
                output.append(try program.array(row))
            }
            return output
        }
    }

    func execute(_ input: Trial, route: String) async throws -> [NDArray] {
        let action = try await bind(classify(input), route: route, resources: .current())
        return try await action.run(input)
    }

    func equivalent(_ output: [NDArray], _ reference: [NDArray]) throws -> Bool {
        guard output.count == reference.count && output.count > 1 else { return false }
        for (x, y) in zip(output, reference) {
            let actual = try model.program.outputMatrix(x, width: model.summary.outputWidth)
            let expected = try model.program.outputMatrix(y, width: model.summary.outputWidth)
            guard try actual.worstRowError(to: expected) < 0.005 else { return false }
        }
        return true
    }
}

extension TensorProgram {
    /// Prepare public row tensors once, outside measurement. Do not feed
    /// already packed Float32 activations into an integer or NCS interface.
    fileprivate func splitRows(_ values: [String: NDArray], count: Int) throws -> [[String: NDArray]] {
        let n = try checkedRows(values, limit: count)
        try require(n == count && n > 0, "invalid interactive row count")
        var output = Array(repeating: [String: NDArray](), count: n)
        let indexShape = batched ? [1, 1] : [1]
        for port in inputs {
            try Task.checkCancellation()
            let x = try values.tensor(port.name)
            switch port.indexType {
            case .int32:
                let indices = try x.values(Int32.self)
                for i in 0..<n { output[i][port.name] = try NDArray([indices[i]], indexShape) }
            case .int64:
                let indices = try x.values(Int64.self)
                for i in 0..<n { output[i][port.name] = try NDArray([indices[i]], indexShape) }
            case nil:
                let width = port.width
                let shape = channelsFirst ? [1, width, 1] : (batched ? [1, 1, width] : [1, width])
                let data = try x.values(Float.self)
                for i in 0..<n {
                    let row = channelsFirst
                        ? (0..<width).map { data[$0 * n + i] }
                        : Array(data[(i * width)..<((i + 1) * width)])
                    output[i][port.name] = try NDArray(row, shape)
                }
            }
        }
        return output
    }
}
