import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

@Test func unknownTailUsesOnlyCompletionsThatReachedTheNextToken() {
    var history = ContinuationHistory()
    for n in [0, 0, 1, 2, 4, 17, 25, 40] { history.record(n) }
    #expect(history.remaining(after: 0) == 0)
    #expect(history.remaining(after: 4, nextRequested: true) == 13)
    #expect(history.projectedUses(after: 4) == 3)
    #expect(history.remaining(after: 17, nextRequested: true) == nil)
    for _ in 0..<16 { history.record(9) }
    #expect(history.remaining(after: 3, nextRequested: true) == 6)
    #expect(history.lengths.count == 16 && history.completed == 24)
    #expect(history.projectedUses(after: 3) == 24)
    #expect(history.projectedUses(after: 9) == 0)
}

@Test func transferMustCoverBothDirectionSpecificCostsAndUncertainty() throws {
    let prices = TransitionRates(
        route: "metal", hostMS: 1, deviceMS: 0.3, uploadMS: 3, downloadMS: 6,
        uploadBytes: 512, downloadBytes: 1024, qualificationMS: 16)
    func offer(_ n: Int, bytes: Int = 512, observed: Double? = nil) throws -> ContinuationDecision {
        try #require(prices.offer(
            toDevice: true, host: "host", recent: [1, 50, 1], remaining: n,
            bytes: bytes, uses: 8, observedMS: observed))
    }
    let short = try offer(3)
    let long = try offer(24)
    let large = try offer(24, bytes: 4096)
    let slow = try offer(24, observed: 14)
    #expect(!short.profitable && long.profitable)
    #expect(long.estimatedMoveMS == 5 && long.amortizedCheckMS == 2)
    #expect(!large.profitable && !slow.profitable)
    let back = try #require(prices.offer(
        toDevice: false, host: "host", recent: [2, 2, 2], remaining: 20,
        bytes: 1024, uses: 8, observedMS: nil))
    #expect(back.target == "host" && back.profitable && back.estimatedMoveMS == 6)
}

@Test func noisyOpaqueResultsCannotOverrideTheReference() {
    let reference = [10.0, 10, 10, 10]
    #expect(ProgramTrial.beats([7, 7.5, 6, 8], reference))
    #expect(!ProgramTrial.beats([9.5, 9.5, 9.5, 9.5], reference))
    #expect(!ProgramTrial.beats([2, 2, 12, 12], reference))
    #expect(!ProgramTrial.beats([2, 2, 2], reference))
    #expect(!ProgramTrial.beats([2, 2, .nan, 2], reference))
}

@Test func pagedAndPrivateOwnersPreserveWrappedSlotsAndAbsolutePositions() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let heads = try Attention(heads: 2, kvHeads: 1, width: 2)
    let program = try TensorProgram(
        input: "x", inputWidth: 4, steps: [
            .init("kv", .slice(start: 0, count: 2), inputs: ["x"]),
            .init("q", .rotary(width: 2, theta: 10000), inputs: ["x"]),
            .init("recent", .attention(heads, causal: true, window: 3), inputs: ["q", "kv", "kv"]),
            .init("all", .attention(heads, causal: true), inputs: ["recent", "kv", "kv"]),
        ], weights: [:], output: "all")
    let schema = try #require(program.stateSchema)
    let pool = try MemoryBudget(bytes: 1 << 20)
    let compiler = try StreamCompiler(
        program: program, schema: schema, maxRows: 64, budget: pool, metal: metal,
        allowANE: false, chunkLimit: 5)
    let target = try #require(compiler.continuationTarget)
    let key = RequestClass(StreamCompiler.openPhase, shape: [17, 4])
    let live = Resources.current()
    let binding = try await compiler.bind(key, route: "host", capacity: 33, resources: live)
    let x = try fixture(21, 4, seed: 163)
    let truth = try await TensorGraph(program: program).execute(x, route: "host").tensor
    var state = try binding.makeState()
    _ = try await state.append(x.taking(0..<17))
    let copy = try KVTransfer(schema: schema, position: 17, capacity: 33)
    #expect(copy.bytes == (17 + 3) * 2 * 8)
    do {
        let hold = try pool.reserve(pool.remaining)
        defer { withExtendedLifetime(hold) {} }
        let original = state
        await #expect(throws: AdmissionFailure.self) {
            try await compiler.move(original, to: target, request: key, resources: live)
        }
    }
    #expect(state.position == 17 && state.valid && pool.reserved == state.reservedBytes)
    for i in 17..<21 {
        if i == 17 || i == 19 {
            state = try await compiler.move(state, to: i == 17 ? target : "host", request: key, resources: live)
            #expect(state.position == i && state.capacity == 33)
        }
        let row = try await state.append(x.taking(i..<(i + 1)))
        #expect(try row.worstRowError(to: truth.taking(i..<(i + 1))) < 0.005)
    }
}

@Test(.enabled(if: hasFixtures)) func defaultProgramSearchNeverUsesCallerValuesOrSharesFeedback() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let asset = try Artifact.open(fixtures.appending(path: "feedback.aimodel"))
    let topology = try ProgramTopology(asset)
    let model = try await CoreWorkload(
        asset, topology: topology, preferences: [topology.baseline], optional: [],
        store: nil, certified: [:], explore: true)
    let call = try Evidence.read(FunctionCall.self, at: fixtures.appending(path: "feedback-call.json"))
    let key = try model.classify(call.materialize())
    let probe = try ProgramProbe(model: model, key: key)
    let a = try probe.input(pass: 0), b = try probe.input(pass: 1)
    #expect(try model.classify(a) == key)
    #expect(try model.classify(b) == key)
    #expect(try a.tensors.tensor("prefill/x").values(Float.self) != b.tensors.tensor("prefill/x").values(Float.self))
    let automatic = try await Adaptive.load(model: asset.url, options: .init(plans: PlanDirectory(dir)))
    guard case .graph(let active) = automatic else { Issue.record("expected Core AI"); return }
    #expect(active.model.exploration != nil)
    let owner = try automatic.sequenceSession()
    for i in 0..<4 {
        let run = try await automatic.call(call.materialize())
        #expect(try run.output.tensor("decode/1/y").values(Float.self) == [Float](repeating: 24, count: 4))
        let decision = run.receipt.decision
        #expect(!decision.calibrated && decision.estimatedMJ == nil)
        if i < 3 {
            #expect(decision.route == active.model.baseline && decision.programTrial == nil)
        } else if let trial = decision.programTrial {
            #expect(trial.rounds == 4 && trial.mediansMS[active.model.baseline] != nil)
            if let minimum = trial.minimumUses, minimum > 3 { #expect(decision.route == active.model.baseline) }
        } else {
            #expect(decision.coldStatus == .constrained || decision.coldStatus == .declined)
        }
    }
    #expect(await owner.steps == nil)
    let pinned = try await Adaptive.load(
        model: asset.url, options: .init(plans: PlanDirectory(dir), preference: .cpu, learning: .disabled))
    guard case .graph(let engine) = pinned else { Issue.record("expected Core AI"); return }
    #expect(engine.model.exploration == nil)
    let fixed = try await pinned.call(call.materialize())
    #expect(fixed.receipt.decision.programTrial == nil && fixed.receipt.decision.route == "cpu")
}
