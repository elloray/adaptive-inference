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

@Test func hybridStateMovesWrappedHistoryRecurrentVectorsSumsAndKVAsOneUnit() async throws {
    let g = try Attention(heads: 1, kvHeads: 1, width: 1)
    let filter = try TemporalConvolution(taps: 5)
    let cell = try RecurrentLayer(.lstm, hiddenSize: 1, inputWeight: "w", recurrentWeight: "r")
    let program = try TensorProgram(
        input: "x", inputWidth: 1,
        steps: [
            .init("f", .convolution(filter, weight: "filter"), inputs: ["x"]),
            .init("hidden", .recurrent(cell), inputs: ["f"]),
            .init("memory", .cumulativeSum(exclusive: false), inputs: ["hidden"]),
            .init("y", .attention(g, causal: true, window: 3), inputs: ["x", "f", "memory"]),
        ], weights: [
            "filter": Matrix(rows: 1, columns: 5, [0.125, -0.5, 0.125, 0.5, 0.25]),
            "w": Matrix(rows: 4, columns: 1, [0.8, 0.7, 0.6, 0.5]),
            "r": Matrix(rows: 4, columns: 1, [0.4, 0.3, 0.2, 0.1]),
        ], output: "y")
    let schema = try #require(program.stateSchema)
    let transfer = try KVTransfer(schema: schema, position: 7, capacity: 16)
    let ring = transfer.segments.filter { $0.name == "f" }
    #expect(ring.map(\.device) == [12, 0])
    #expect(ring.map(\.bytes) == [4, 12])
    #expect(transfer.bytes == 16 + 8 + 4 + 24)
    let short = try KVTransfer(schema: schema, position: 2, capacity: 16)
    #expect(short.bytes == 8 + 8 + 4 + 16)
    guard let metal = try? MetalExecutor() else { return }
    let pool = try MemoryBudget(bytes: 1 << 20)
    let compiler = try StreamCompiler(
        program: program, schema: schema, maxRows: 16, budget: pool, metal: metal,
        allowANE: false, chunkLimit: 3)
    let device = try #require(compiler.continuationTarget)
    let request = RequestClass(StreamCompiler.openPhase, shape: [7, 1])
    let live = Resources.current()
    let binding = try await compiler.bind(request, route: "host", capacity: 16, resources: live)
    let x = try fixture(13, 1, seed: 33)
    let truth = try await TensorGraph(program: program).execute(x, route: "host").tensor
    var state = try binding.makeState()
    _ = try await state.append(x.taking(0..<7))
    for i in 7..<13 {
        if i == 7 || i == 10 {
            state = try await compiler.move(state, to: i == 7 ? device : "host", request: request, resources: live)
            #expect(state.position == i && state.valid && pool.reserved == state.reservedBytes)
        }
        let y = try await state.append(x.taking(i..<(i + 1)))
        #expect(try y.worstRowError(to: truth.taking(i..<(i + 1))) < 0.005)
    }
}

@Test func resumeOverheadCanVetoAMoveAndIsChargedOnlyOnce() throws {
    var rates = TransitionRates(
        route: "target", hostMS: 2, deviceMS: 1, uploadMS: 1, downloadMS: 1,
        uploadBytes: 64, downloadBytes: 64, qualificationMS: 0)
    func offer(_ rates: TransitionRates, length: Int) throws -> ContinuationDecision {
        try #require(rates.offer(
            toDevice: true, host: "source", recent: [2, 2, 2], remaining: length, bytes: 64,
            uses: 3, observedMS: nil))
    }
    #expect(try offer(rates, length: 4).profitable)
    rates.firstUploadStepMS = 4
    let short = try offer(rates, length: 4)
    let long = try offer(rates, length: 20)
    #expect(short.resumeOverheadMS == 3 && short.estimatedMoveMS == 4)
    #expect(long.estimatedMoveMS == short.estimatedMoveMS)
    #expect(!short.profitable && long.profitable)
    rates.firstDownloadStepMS = 1
    let back = try #require(rates.offer(
        toDevice: false, host: "source", recent: [5, 5, 5], remaining: 5, bytes: 64,
        uses: 3, observedMS: nil))
    #expect(back.resumeOverheadMS == 0 && back.estimatedMoveMS == 1)
}

@Test func handoffGrowsTheDestinationAndKeepsWrappedAndFullKVInSync() async throws {
    let heads = try Attention(heads: 1, kvHeads: 1, width: 2)
    let program = try TensorProgram(
        input: "z", inputWidth: 2, steps: [
            .init("local", .attention(heads, causal: true, window: 4), inputs: ["z", "z", "z"]),
            .init("global", .attention(heads, causal: true), inputs: ["z", "local", "z"]),
        ], weights: [:], output: "global")
    let schema = try #require(program.stateSchema)
    let up = try KVTransfer(schema: schema, position: 13, capacity: 18)
    let down = try KVTransfer(schema: schema, position: 18, capacity: 18)
    #expect(up.bytes == (4 + 13) * 16 && down.bytes == (4 + 18) * 16)
    #expect(up.segments.filter { $0.name == "global" }.map(\.device) == [0, 18 * 8])
    #expect(up.segments.filter { $0.name == "local" }.map(\.device) == [0, 4 * 8])
    guard let metal = try? MetalExecutor() else { return }
    let pool = try MemoryBudget(bytes: 1 << 20)
    let compiler = try StreamCompiler(
        program: program, schema: schema, maxRows: 48, budget: pool, metal: metal,
        allowANE: false, chunkLimit: 5)
    let device = try #require(compiler.continuationTarget)
    let key = RequestClass(StreamCompiler.openPhase, shape: [10, 2])
    let live = Resources.current()
    let binding = try await compiler.bind(
        key, route: "host", capacity: 13, resources: live,
        interface: .lastRow, outputScratch: 8192, continuingTo: 48)
    let x = try fixture(24, 2, seed: 912)
    let truth = try await TensorGraph(program: program).execute(x, route: "host").tensor
    var state = try binding.makeState()
    _ = try await state.prefillLast { try x.taking($0) }
    for i in 10..<24 {
        if i == 13 || i == 18 {
            #expect(state.position == state.capacity)
            let route = i == 13 ? device : "host"
            let end = i == 13 ? 18 : 24
            do {
                let original = state
                let hold = try pool.reserve(pool.remaining - down.bytes)
                defer { withExtendedLifetime(hold) {} }
                await #expect(throws: AdmissionFailure.self) {
                    try await compiler.move(original, to: route, request: key, resources: live, through: end)
                }
                #expect(original.valid && original.position == i)
            }
            state = try await compiler.move(state, to: route, request: key, resources: live, through: end)
            #expect(state.position == i && state.capacity == end && state.binding.growthLimit == 48)
            #expect(state.binding.interface == .lastRow && state.binding.outputScratch == 8192)
            #expect(state.growths == (i == 13 ? 1 : 2) && state.stateCopyBytes == 0)
            #expect(pool.reserved == state.reservedBytes)
        }
        let row = try await state.append(x.taking(i..<(i + 1)))
        #expect(try row.worstRowError(to: truth.taking(i..<(i + 1))) < 0.005)
    }
}

@Test func forecastChargesGrowingReadsOnlyOnceAndCanVetoAnEarlyWin() throws {
    let rates = TransitionRates(
        route: "target", hostMS: 1, deviceMS: 0.35, uploadMS: 0.5, downloadMS: 1,
        uploadBytes: 64, downloadBytes: 128, qualificationMS: 0)
    func quote(_ projection: Int) throws -> ContinuationDecision {
        try #require(rates.offer(
            toDevice: true, host: "source", recent: [1, 1, 1], remaining: 12, bytes: 128,
            uses: 3, observedMS: nil, projectedBytes: projection))
    }
    let fixed = try quote(128), growing = try quote(512)
    #expect(fixed.profitable && !growing.profitable)
    #expect(growing.projectedBytes == 512 && growing.logicalBytes == 128)
    #expect(fixed.estimatedMoveMS == growing.estimatedMoveMS && growing.estimatedMoveMS == 1)
}
