import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private func values(_ v: [Float], width: Int = 2) throws -> NDArray {
    try NDArray(v, [v.count / width, width])
}

private func passing(_ width: Int) throws -> TensorProgram {
    try TensorProgram(
        input: "features", inputWidth: width,
        steps: [.init("featuresOut", .identity, inputs: ["features"])], weights: [:], output: "featuresOut")
}

private func accumulating(_ width: Int) throws -> TensorProgram {
    try TensorProgram(
        input: "token", inputWidth: width,
        steps: [.init("sum", .cumulativeSum(exclusive: false), inputs: ["token"])], weights: [:], output: "sum")
}

private func cross(_ budget: MemoryBudget? = nil, residual: Bool = false) throws -> EncoderDecoder {
    try EncoderDecoder(
        encoder: passing(2), decoder: accumulating(2),
        connection: .crossAttention(Attention(heads: 2, kvHeads: 1, width: 1), residual: residual),
        stateBudget: budget, metal: nil)
}

@Test func prefixRowsAreAppendedOnceBeforeContinuation() async throws {
    let model = try EncoderDecoder(encoder: passing(2), decoder: accumulating(2), metal: nil)
    let engine = try Adaptive.load(model: model, goal: .energy)
    let source = try values([1, 2, 3, 4])
    let prompt = try values([5, 6])
    let next = try values([7, 8, 9, 10])
    let input = FunctionInput.encoderDecoder(source: source, prompt: prompt, continuation: next)
    let result = try await engine.run(input)
    #expect(result.receipt.request == RequestClass("encoder-decoder", shape: [2, 3], expectedSteps: 2))
    #expect(result.receipt.decision.objective == .performance)
    #expect(result.receipt.decision.measuredGoal == nil)
    #expect(try result.output.tensor("sum").values(Float.self) == [1, 2, 4, 6, 9, 12, 16, 20, 25, 30])
    let activity = try #require(result.receipt.residency?.encoderDecoder)
    #expect(activity.prefillRows == 3 && activity.steps == 2 && activity.retainedBytes == 0)
    #expect(activity.handoff == .host && activity.stateBytes == 8)
    let swapped = FunctionInput.encoderDecoder(source: prompt, prompt: source, continuation: next)
    #expect(try model.classify(swapped) != result.receipt.request)
    #expect(try model.classify(.encoderDecoder(source: source, continuation: next)) != result.receipt.request)
    let bound = try await model.bind(result.receipt.request, route: model.baseline, resources: .current())
    await #expect(throws: AdaptiveError.self) { try await bound.run(swapped) }
    let y = try await engine.run(.encoderDecoder(source: source))
    #expect(try y.output.tensor("sum").values(Float.self) == [1, 2, 4, 6])
    let key = y.receipt.request
    #expect(key.shape == [2, 2])
    let plan = try Calibration(
        identity: model.identity,
        observations: (0..<3).map {
            RequestMeasurement(
                model.baseline, request: key, round: $0, sequence: "round-\($0)", ms: 1, correct: true)
        }, rounds: 3, baseline: model.baseline)
    let directory = try folder()
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appending(path: "plan.json")
    try plan.save(at: file)
    let previous = try Calibration.load(from: file, identity: model.identity)
    #expect(previous.matched[key]?[model.baseline]?.count == 3)
    #expect(previous.matched[result.receipt.request] == nil)
}

@Test func groupedQueriesSeeAllSourceRowsAndNoDecoderFuture() async throws {
    let model = try cross()
    let handle = ModelHandle.encoderDecoder(try Adaptive.load(model: model, mode: .fixed("host")))
    // K = [0, log(3)], V = [1, 5]. Scores at q=1 and q=-1 give
    // probabilities [1/4,3/4] and [3/4,1/4]. Both query heads share K,V.
    let source = try values([0, 1, logf(3), 5])
    let input = try FunctionInput.encoderDecoder(
        source: source, prompt: values([1, -1]), continuation: values([0, 0, -1, 1]))
    let result = try await handle.call(input)
    let y = try Matrix(rows: 3, columns: 2, result.output.tensor("sum").values(Float.self))
    let truth = try Matrix(rows: 3, columns: 2, [4, 2, 7, 5, 9, 9])
    #expect(try y.worstRowError(to: truth) < 1e-5)
    let key = result.receipt.request
    let report = try #require(result.receipt.residency?.encoderDecoder)
    #expect(report.sourceRows == 2 && report.prefillRows == 1 && report.steps == 2)
    #expect(report.retainedBytes == 16 && report.stateBytes == 8)
    let reference = try await model.bindReference(key, resources: .current())
    let control = try await reference.run(input)
    #expect(try model.equivalent(result.output, control))
    let estimate = try await handle.estimatePlacement(for: input, resources: simulated(model.identity.hardware, free: 1 << 30))
    let detail = try #require(estimate.reference.encoderDecoder)
    #expect(detail.sourceBytes == 16 && detail.retainedBytes == 16 && detail.memoryOwner == .accelerate)
    #expect(detail.memoryReadBytes == Double(2 * 3 * 2 * 8))
    #expect(estimate.reference.state?.stateBytes == 24)
    let longer = try await model.estimatePlacement(sourceRows: 2, promptRows: 1, expectedSteps: 8)
    #expect(longer.reference.encoderDecoder?.sourceBytes == 16)
    #expect(longer.reference.encoderDecoder?.memoryReadBytes == Double(2 * 9 * 2 * 8))
    #expect(try cross(residual: true).identity.model != model.identity.model)
    #expect(throws: AdmissionFailure.self) { try model.classify(.encoderDecoder(source: source)) }
    #expect(throws: AdaptiveError.self) { try EncoderDecoder(encoder: passing(3), decoder: accumulating(2)) }
    #expect(throws: AdaptiveError.self) { try EncoderDecoder(encoder: passing(2), decoder: passing(2)) }
}

@Test func privateEncoderMemorySurvivesFailedReplacementAndDecoderGrowth() async throws {
    let budget = try MemoryBudget(bytes: 48)
    let model = try cross(budget)
    let engine = try Adaptive.load(model: model, mode: .fixed("host"))
    let a = engine.session(), b = engine.session()
    let token = try values([0, 0])
    let first = try FunctionInput.encoderDecoder(source: values([0, 1, 0, 3]), prompt: token)
    let second = try FunctionInput.encoderDecoder(source: values([0, 5, 0, 7]), prompt: token)
    await #expect(throws: AdaptiveError.self) { try await a.decode(token) }
    _ = try await a.prefill(first)
    _ = try await b.prefill(second, expectedSteps: 1)
    #expect(budget.reserved == 48)
    await #expect(throws: AdmissionFailure.self) { try await a.prefill(second) }
    let invalid = try values([.nan, 0])
    await #expect(throws: AdaptiveError.self) { try await a.decode(invalid) }
    let x = try await a.decode(token)
    let y = try await b.decode(token)
    #expect(try x.values(Float.self) == [4, 4])
    #expect(try y.values(Float.self) == [12, 12])
    await #expect(throws: AdaptiveError.self) { try await b.decode(token) }
    let grown = try await a.decode(token)
    #expect(try grown.values(Float.self) == [6, 6])
    #expect(await a.status?.growths == 1)
    #expect(await a.status?.request.phase == EncoderDecoder.openEntry)
    #expect(await a.stateCost?.retainedBytes == 16)
    try await b.reset()
    #expect(budget.reserved == 24)
    _ = try await a.prefill(second, expectedSteps: 0)
    #expect(budget.reserved == 24)
    try await a.reset()
    #expect(budget.reserved == 0)
}

@Test func packageSelectionUsesBothStagesAndTheTypedEdge() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let loader = root.appending(path: EncoderDecoder.filename)
    let manifest = #"{"version":1,"encoder":"e","decoder":"d","connection":"prefix"}"#
    try Data(manifest.utf8).write(to: loader)
    func write(_ stage: String, _ text: String) throws {
        let path = root.appending(path: stage)
        try FileManager.default.createDirectory(at: path, withIntermediateDirectories: true)
        try Data(text.utf8).write(to: path.appending(path: EditableModel.filename))
    }
    let source = """
        {"version":1,"inputWidth":2,"output":"projected",
         "steps":[{"name":"projected","op":"projection","inputs":["input"],"weight":"w"}],
         "weights":{"w":{"rows":2,"columns":2,"values":[1,0,0,2]}}}
        """
    try write("e", source)
    try write("d", """
        {"version":1,"inputWidth":2,"output":"sum","weights":{},
         "steps":[{"name":"sum","op":"cumulativeSum","inputs":["input"]}]}
        """)
    let plans = PlanDirectory(root.appending(path: "plans"))
    let handle = try await Adaptive.load(
        model: root, options: .init(plans: plans, learning: .disabled))
    guard case .encoderDecoder(let engine) = handle else { throw AdaptiveError("wrong paired importer") }
    let features = try values([1, 2, 3, 4])
    let token = try values([1, 2])
    let result = try await handle.call(["source": features, "continuation": token])
    #expect(try result.output.tensor("sum").values(Float.self) == [1, 4, 4, 12, 5, 14])
    let stream = try handle.stream()
    let prefix = try await stream.prefill(["source": features])
    #expect(try prefix.tensor("sum").values(Float.self) == [1, 4, 4, 12])
    let next = try await stream.decode(["continuation": token])
    #expect(try next.tensor("sum").values(Float.self) == [5, 14])
    #expect(await stream.graphStatus?.position == 3)
    try await stream.reset()
    #expect(await stream.stateCost == nil)
    #expect(throws: AdaptiveError.self) { try EncoderDecoder(at: root, budget: 15) }
    let digest = engine.model.identity.model
    let model = try EncoderDecoder(at: root, trustedDigest: digest, budget: 16)
    #expect(model.identity.model == digest)
    try write("e", source.replacingOccurrences(of: "0,2]", with: "0,3]"))
    #expect(throws: AdaptiveError.self) { try EncoderDecoder(at: root, trustedDigest: digest) }
    let unsafe = manifest.replacingOccurrences(of: #""e""#, with: #""../e""#)
    try Data(unsafe.utf8).write(to: loader)
    #expect(throws: AdaptiveError.self) { try EncoderDecoder(at: root) }
}

@Test func multiPortEncoderKeepsIntegerContractInGeneratedProbes() async throws {
    let encoder = try TensorProgram(
        inputs: [.init("id", indices: .int32), .init("bias", width: 2)],
        steps: [
            .init("lookup", .gather("embed"), inputs: ["id"]),
            .init("out", .add, inputs: ["lookup", "bias"]),
        ], weights: ["embed": Matrix(rows: 2, columns: 2, [1, 2, 3, 4])], output: "out")
    let model = try EncoderDecoder(encoder: encoder, decoder: accumulating(2), metal: nil)
    let call = try FunctionInput.encoderDecoder(
        source: ["id": NDArray([Int32(1), 0], [2]), "bias": values([1, 0, 0, 1])])
    let key = try model.classify(call)
    let sample = try model.generated(model.shape(key), pass: 0)
    #expect(try model.classify(sample) == key)
    #expect(sample.tensors["source/id"]?.scalarType == .int32)
    let result = try await model.execute(call, route: model.baseline)
    #expect(try result.tensor("sum").values(Float.self) == [4, 4, 5, 7])
    let invalid = try FunctionInput.encoderDecoder(
        source: ["id": NDArray([Int32(2)], [1]), "bias": values([0, 0])])
    await #expect(throws: AdaptiveError.self) { try await model.execute(invalid, route: model.baseline) }
}

/// Short windows exercise the calibration contract, never a speed claim.
@Test func pairedStreamUsesSeparateMixedLengthMeasurements() async throws {
    let model = try cross()
    func sample(_ value: Float, _ steps: Int) throws -> FunctionInput {
        try .encoderDecoder(
            source: values([0, value, 0, value + 2]), prompt: values([0, 0]),
            continuation: values(Array(repeating: 0, count: steps * 2)))
    }
    let sets = try [1, 4].map { steps in
        try CalibrationSet(
            examples: [sample(1, steps)], qualification: [sample(3, steps)], sequenceDigest: "pair-\(steps)")
    }
    let closed = try await Calibrator.fit(
        model, sets: sets, minimumMS: 0.01, warmupMS: 0, minimumWarmups: 1,
        screen: model.screenEncoders, equivalent: model.equivalent)
    let key = RequestClass(EncoderDecoder.openEntry, shape: [2, 1])
    let bin = try sets.map { samples in
        Calibration.ContinuationMix.Bin(
            source: try model.classify(samples.examples[0]), examples: 1, qualification: 1)
    }
    let mix = Calibration.ContinuationMix(request: key, bins: bin)
    // Only the host is enabled in this fixture. A real sweep requires two
    // options in every bin before enrolling a second, interactive pass.
    let allowed: Set<String> = [model.baseline]
    let group = OpenStreamCalibration.Group(key: key, sets: sets, allowed: allowed, mix: mix)
    let trials = try group.samples(model.decoder, pair: model)
    let probe = OpenStreamCalibration(model: model.decoder, key: key, allowed: allowed, pair: model)
    let timed = try await Calibrator.fit(
        probe, sets: [trials], minimumMS: 0.01, warmupMS: 0, minimumWarmups: 1, equivalent: probe.equivalent)
    let unpaired = try Adaptive.load(model: model, calibration: timed).session()
    let prefix = FunctionInput(EncoderDecoder.entry, trials.examples[0].prompt)
    _ = try await unpaired.prefill(prefix)
    #expect(await unpaired.status?.decision.measuredGoal == nil)
    try await unpaired.reset()

    let combined = try Calibration(
        identity: model.identity, observations: closed.observations + timed.observations,
        rounds: closed.rounds, baseline: model.baseline, continuationMixes: [mix])
    let handle = ModelHandle.encoderDecoder(try Adaptive.load(model: model, goal: .energy, calibration: combined))
    let stream = try handle.stream()
    _ = try await stream.prefill(prefix.tensors)
    let status = try #require(await stream.graphStatus)
    #expect(status.request == key && status.decision.continuationMix == mix)
    #expect(status.decision.objective == .performance && status.decision.measuredGoal == .performance)
    for i in 1...4 {
        let row = try await stream.decode(["continuation": values([0, 0])])
        let expected = Float((i + 1) * 2)
        #expect(try row.tensor("sum").values(Float.self) == [expected, expected])
    }
    try await stream.reset()
}
