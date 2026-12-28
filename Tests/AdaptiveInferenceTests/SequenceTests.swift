import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

@Test(.enabled(if: hasFixtures)) func reservationAcrossRealSessions() async throws {
    let program = try await Program(asset: fixtures.appending(path: "classifier.aimodel"), preference: .cpu)
    let contract = SequenceSession.Contract(
        prefill: "residual", decode: "residual", limit: 2, links: ["x": "twice"])
    let bytes = try SequenceSession(program: program, contract: contract).stateBytes
    #expect(bytes >= 56 * 4)
    let budget = try MemoryBudget(bytes: bytes)
    let owner = try SequenceSession(program: program, contract: contract, stateBudget: budget)
    let other = try SequenceSession(program: program, contract: contract, stateBudget: budget)
    let input = try ["x": NDArray([Float](repeating: 1, count: 56), [1, 8, 7])]
    await #expect(throws: AdaptiveError.self) { try await owner.prefill([:]) }
    #expect(budget.reserved == 0)
    try await owner.prefill(input)
    #expect(budget.remaining == 0)
    await #expect(throws: AdmissionFailure.self) { try await other.prefill(input) }
    // A replacement needs its own space until the previous prompt can retire.
    await #expect(throws: AdmissionFailure.self) { try await owner.prefill(input) }
    _ = try await owner.decode([:])
    #expect(try await owner.explicitState.tensor("x").values(Float.self) == [Float](repeating: 4, count: 56))
    try await owner.reset()
    try await other.prefill(input)
    #expect(try await other.explicitState.tensor("x").values(Float.self) == [Float](repeating: 2, count: 56))
    try await other.reset()
    #expect(budget.reserved == 0)
}

/// A recurrence unrelated to language models. Feed each previous result into
/// the same public function and stop early on the application's own signal.
@Test(.enabled(if: hasFixtures)) func automaticRecurrentProgram() async throws {
    struct Input: Sendable {
        let start: Float
        let steps: Int
        var stop: Int? = nil
    }
    typealias Sequence = SequenceWorkload<Input, [Float]>
    let asset = try Artifact.open(fixtures.appending(path: "classifier.aimodel"))
    let pool = try ProgramStore()
    func variant(_ id: String, _ unit: Preference, _ capacity: Int, entry: String = "residual")
        -> Sequence.Variant
    {
        Sequence.Variant(
            id: id, artifact: asset, unit: unit,
            contract: .init(prefill: "residual", decode: entry, limit: capacity),
            begin: { input in
                try ["x": NDArray([Float](repeating: input.start, count: 56), [1, 8, 7])]
            },
            next: { input, index, out in
                if index == input.stop { return nil }
                return try ["x": out.tensor("twice")]
            }, finish: { _, _, out in try out.tensor("twice").values(Float.self) })
    }
    let base = variant("base", .cpu, 6)
    let short = variant("short", .gpu, 2)
    let missing = variant("unknown", .cpu, 6, entry: "not-a-function")
    func sequence(_ items: [Sequence.Variant], revision: String = "v1") async throws -> Sequence {
        try await Sequence(revision: revision, baseline: "base", variants: items, store: pool) {
            RequestClass("iterative", shape: [1, 8, 7], expectedSteps: $0.steps)
        }
    }
    let model = try await sequence([base, short, missing])
    #expect(model.failures.keys.sorted() == ["unknown"])
    let reversed = try await sequence([missing, short, base])
    #expect(model.identity == reversed.identity)
    let changed = try await sequence([base, variant("short", .gpu, 3), missing])
    #expect(model.identity != changed.identity)
    let sets = try [1, 4].map { n in
        try CalibrationSet(
            examples: [Input(start: 1, steps: n)], qualification: [Input(start: 2, steps: n)],
            sequenceDigest: "steps-\(n)")
    }
    let plan = try await Calibrator.fit(
        model, sets: sets, minimumMS: 2, warmupMS: 1, minimumWarmups: 1,
        excluded: model.failures
    ) { $0.value == $1.value }
    #expect(plan.observations.count == 9)
    #expect(plan.observations.allSatisfy { $0.route != "short" || $0.request.expectedSteps == 1 })
    let engine = try Adaptive.load(model: reversed, calibration: plan)
    let long = try await engine.run(Input(start: 3, steps: 4))
    #expect(long.output.decodeMS.count == 4 && long.output.prefillMS > 0)
    #expect(long.output.value == [Float](repeating: 96, count: 56))
    #expect(long.receipt.decision.route == "base" && long.receipt.decision.calibrated)
    let early = try await engine.run(Input(start: 4, steps: 4, stop: 1))
    #expect(early.output.decodeMS.count == 1 && early.output.value.first == 16)
    let zero = try await engine.run(Input(start: 5, steps: 0))
    #expect(zero.output.decodeMS.isEmpty && zero.output.value.first == 10 && !zero.receipt.decision.calibrated)
    let forced = try Adaptive.load(model: model, mode: .fixed("short"))
    await #expect(throws: AdaptiveError.self) { try await forced.run(Input(start: 2, steps: 3)) }
    await #expect(throws: AdaptiveError.self) { try await engine.run(Input(start: 1, steps: -1)) }
    await #expect(throws: AdaptiveError.self) { try await engine.run(Input(start: 1, steps: 7)) }
}

@Test(.enabled(if: hasFixtures)) func statefulHandleHonorsExplicitFeedbackBudget() async throws {
    let source = fixtures.appending(path: "classifier.aimodel")
    let pool = try MemoryBudget(bytes: 1 << 20)
    let options = LoadOptions(preference: .cpu, stateBudget: pool, learning: .disabled)
    let model = try await Adaptive.load(model: source, options: options)
    #expect(throws: AdaptiveError.self) { try model.nativeSession(startingAt: "residual") }
    let contract = SequenceSession.Contract(
        prefill: "residual", decode: "residual", limit: 3, links: ["x": "twice"])
    let session = try model.sequenceSession(contract)
    let data = try NDArray([Float](repeating: 1, count: 56), [1, 8, 7])
    try await session.prefill(["x": data])
    #expect(pool.reserved == session.stateBytes)
    _ = try await session.decode([:])
    #expect(try await session.explicitState.tensor("x").values(Float.self) == [Float](repeating: 4, count: 56))
    try await session.reset()
    #expect(pool.reserved == 0)
}

@Test func embeddedSequenceUsesOnlyDeclaredAndUnsharedFeedbackPairs() throws {
    let source = """
        {"version":1,"prefill":"open","decode":"tick","limit":12,
         "links":{"prior":"next"},"retained":{"frozen":"prefix"},"zeroed":["prior"]}
        """
    let entries: [ProgramSummary.Entry] = [
        .init(name: "open", inputs: ["x", "prior"], states: ["state"], outputs: ["next", "prefix", "y"]),
        .init(name: "tick", inputs: ["token", "prior", "frozen"], states: ["state"], outputs: ["next", "y"]),
    ]
    let contract = try SequenceSession.Contract.parse(source, entries: entries)
    #expect(contract.native == ["state"] && contract.zeroed == ["prior"])
    #expect(contract.prefill == "open" && contract.decode == "tick")
    #expect(contract.limit == 12 && contract.retained == ["frozen": "prefix"])
    for (field, invalid) in [
        ("\"tick\"", "\"unknown\""), ("\"prefix\"", "\"next\""),
        ("[\"prior\"]", "[\"frozen\"]"), ("[\"prior\"]", "[\"prior\",\"prior\"]"),
        ("\"version\":1", "\"version\":2"), ("\"limit\":12", "\"limit\":0"),
        ("\"limit\":12", "\"limit\":12,\"device\":\"ane\""),
    ] {
        #expect(throws: AdaptiveError.self) {
            try SequenceSession.Contract.parse(source.replacingOccurrences(of: field, with: invalid), entries: entries)
        }
    }
    let different = ProgramSummary.Entry(
        name: "tick", inputs: entries[1].inputs, states: ["foreign"], outputs: entries[1].outputs)
    #expect(throws: AdaptiveError.self) {
        try SequenceSession.Contract.parse(source, entries: [entries[0], different])
    }
}

@Test(.enabled(if: hasFixtures)) func explicitZeroSeedAndBadBindingsPreserveHistory() async throws {
    let source = fixtures.appending(path: "classifier.aimodel")
    let handle = try await Adaptive.load(
        model: source, options: LoadOptions(preference: .cpu, learning: .disabled))
    #expect(handle.sequenceContract == nil)
    #expect(throws: AdaptiveError.self) { try handle.sequenceSession() }
    let contract = SequenceSession.Contract(
        prefill: "residual", decode: "residual", limit: 3, links: ["x": "twice"], zeroed: ["x"])
    let session = try handle.sequenceSession(contract)
    let invalid = try NDArray([Float(9)], [1])
    await #expect(throws: AdaptiveError.self) { try await session.prefill(["x": invalid]) }
    try await session.prefill([:])
    await #expect(throws: AdaptiveError.self) { try await session.decode(["extra": invalid]) }
    #expect(await session.steps == 0)
    _ = try await session.decode([:])
    #expect(try await session.explicitState.tensor("x").values(Float.self) == [Float](repeating: 0, count: 56))
}

@Test func closedFeedbackValidatesEveryBindingAndHorizon() throws {
    let contract = SequenceSession.Contract(
        prefill: "seed", decode: "repeat", limit: 2, links: ["p": "new"])
    let binder = try NativeSequence(contract, entries: [
        .init(name: "seed", inputs: ["x"], states: [], outputs: ["new", "y"]),
        .init(name: "repeat", inputs: ["p", "n"], states: [], outputs: ["new", "z"]),
    ])
    let x = try NDArray([Float(1), 0], [1, 2])
    let y = try NDArray([Float(1)], [1])
    let one = FunctionInput.recurrent(prefill: ["x": x], decode: [["n": y]])
    let two = FunctionInput.recurrent(prefill: ["x": x], decode: [["n": y], ["n": x]])
    #expect(try binder.classify(one) == RequestClass("adaptive.sequence", shape: [3, 1, 2, 2, 1], expectedSteps: 1))
    #expect(try binder.classify(two).expectedSteps == 2)
    for malformed in [
        FunctionInput.recurrent(prefill: ["x": x], decode: [["p": y]]),
        FunctionInput.recurrent(prefill: ["x": x], decode: [["n": y], ["n": y], ["n": y]]),
        FunctionInput("adaptive.sequence/01", one.tensors),
        FunctionInput("adaptive.sequence/-1", [:]),
        FunctionInput("adaptive.sequence/0", one.tensors),
        FunctionInput("adaptive.sequence/1", ["prefill/x": x, "decode/1/n": y]),
    ] {
        #expect(throws: AdaptiveError.self) { try binder.classify(malformed) }
    }
}

@Test(.enabled(if: hasFixtures)) func declaredAssetRunsClosedAndInteractiveWithoutClientStateBindings() async throws {
    let asset = fixtures.appending(path: "feedback.aimodel")
    let pool = try MemoryBudget(bytes: 1 << 20)
    let handle = try await Adaptive.load(
        model: asset, options: LoadOptions(preference: .cpu, stateBudget: pool, learning: .disabled))
    let automatic = try handle.sequenceSession()
    #expect(automatic.contract.links == ["prior": "updated"])
    let x = try NDArray([Float](repeating: 3, count: 4), [1, 4])
    let step = try NDArray([Float](repeating: 4, count: 4), [1, 4])
    let y = try await automatic.prefill(["x": x])
    #expect(Set(y.keys) == ["y"])
    #expect(try y.tensor("y").values(Float.self) == [Float](repeating: 6, count: 4))
    let call = try Evidence.read(FunctionCall.self, at: fixtures.appending(path: "feedback-call.json"))
    let answer = try await handle.call(call.materialize())
    #expect(answer.receipt.request.expectedSteps == 2)
    #expect(Set(answer.output.keys) == ["prefill/y", "decode/0/y", "decode/1/y"])
    #expect(try answer.output.tensor("prefill/y").values(Float.self) == [Float](repeating: 6, count: 4))
    #expect(try answer.output.tensor("decode/0/y").values(Float.self) == [Float](repeating: 14, count: 4))
    #expect(try answer.output.tensor("decode/1/y").values(Float.self) == [Float](repeating: 24, count: 4))
    let wrong = try NDArray([Float(1)], [1])
    await #expect(throws: AdaptiveError.self) {
        try await handle.call(.recurrent(prefill: ["x": x], decode: [["x": step], ["x": wrong]]))
    }
    #expect(pool.reserved == automatic.stateBytes)
    let z = try await automatic.decode(["x": step])
    #expect(try z.tensor("y").values(Float.self) == [Float](repeating: 14, count: 4))
    try await automatic.reset()
    #expect(pool.reserved == 0)
}

@Test(.enabled(if: hasFixtures)) func opaqueColdForecastSeparatesFeedbackFromHostBindings() async throws {
    let asset = try Artifact.open(fixtures.appending(path: "feedback.aimodel"))
    let program = try await CoreWorkload(asset, preferences: [.system])
    let handle = ModelHandle.graph(try Adaptive.load(model: program))
    let owner = try handle.sequenceSession()
    let call = try Evidence.read(FunctionCall.self, at: fixtures.appending(path: "feedback-call.json"))
    let input = try call.materialize()
    let price = try await handle.estimatePlacement(for: input)
    let interactive = try owner.estimatePlacement(expectedSteps: 2)
    #expect(price.reference.state?.feedbackBytes == owner.stateBytes)
    #expect(price.reference.state?.kvBytes == nil && price.reference.state?.decodeSteps == 2)
    #expect(price.reference.switches == 0 && price.reference.submissions == 3)
    #expect(price.reference.boundaryOnly == true && price.reference.peakBytes >= interactive.reference.peakBytes)
    #expect(price.reference.boundaryBytes == interactive.reference.boundaryBytes)
    #expect(price.minimumUsesForCheck == nil && price.recommendation.route == program.baseline)
    #expect(await owner.steps == nil)
    let result = try await handle.call(input)
    #expect(result.receipt.decision.coldStart?.reference.state?.owner == .coreAI(.system))
    #expect(result.receipt.decision.estimatedMS == nil && result.receipt.decision.estimatedMJ == nil)
}
