import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

@Test(.enabled(if: hasFixtures)) func dynamicFamilyUsesConcreteOutputExtentsAndFiltersWrongFunctions() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let handle = try await Adaptive.load(
        model: fixtures.appending(path: "family"), options: .init(plans: PlanDirectory(dir)))
    guard case .family(let engine) = handle else { Issue.record("expected a graph family"); return }
    let model = engine.model
    let pool = try ProgramStore()
    #expect(model.exploration != nil)
    for n in [8, 12] {
        let shape = [1, n, 7]
        let x = try NDArray([Float](repeating: 3, count: n * 7), shape)
        let key = try model.classify(FunctionInput("residual", ["x": x]))
        let observed = try #require(ProgramResponse(["twice": x]))
        #expect(throws: ProbeFailure.self) { try model.makeProbe(key, observed: nil) }
        let probe = try model.makeProbe(key, observed: observed)
        #expect(probe.dynamicOutputBytes == n * 7 * 4)
        #expect(try model.classify(probe.input(pass: 0)) == key)
        let (targets, issues) = try await model.probeTargets(key, output: observed, pool: pool, check: {})
        #expect(targets["n\(n)"] != nil && targets["reference"] != nil)
        #expect(issues["missing"] != nil && issues[n == 8 ? "n12" : "n8"] != nil)
        let bad = try #require(targets["bad-math"])
        let binding = try bad.bind(model: model, request: key, resources: .current())
        let generated = try probe.input(pass: 1)
        let wrong = try await binding.run(generated)
        let truth = try await model.execute(generated, route: model.baseline)
        #expect(try !ProgramResponse.matches(wrong, truth))
        let snapshot = try await model.coldSnapshot(
            key, scope: .program(observed), resources: .current(), cached: nil)
        let estimate = try snapshot.rank(resources: .current(), uses: 3)
        #expect(estimate.reference.boundaryBytes == 2 * n * 7 * 4)
        for i in 0..<4 {
            let result = try await handle.call(["x": x])
            let decision = result.receipt.decision
            #expect(try result.output.tensor("twice").values(Float.self, shape: shape) ==
                [Float](repeating: 6, count: n * 7))
            #expect(["reference", "n\(n)"].contains(decision.route))
            if i < 3 { #expect(decision.programTrial == nil && decision.route == "reference") }
            if let trial = decision.programTrial {
                #expect(trial.dynamicOutputBytes == probe.dynamicOutputBytes)
                #expect(trial.rejected["missing"] != nil && trial.rejected["bad-math"] != nil)
                #expect(trial.rejected[n == 8 ? "n12" : "n8"] != nil)
                #expect(trial.mediansMS["bad-math"] == nil)
            }
        }
    }
}

@Test(.enabled(if: hasFixtures)) func explicitStateTransfersAreAtomicUnderTheSharedBudget() async throws {
    let asset = try Artifact.open(fixtures.appending(path: "feedback.aimodel"))
    let contract = try #require(try asset.resolvedSequence())
    let store = try ProgramStore()
    let host = try await store.open(asset, preference: .cpu).program
    let other = try await store.open(asset, preference: .system).program
    let pool = try MemoryBudget(bytes: 1 << 20)
    let stream = try SequenceSession(program: host, contract: contract, stateBudget: pool)
    let peer = try SequenceSession(program: host, contract: contract, stateBudget: pool)
    let bridge = try ProgramTransfer(
        reference: host, candidate: other, contract: contract, budget: pool)
    #expect(bridge.logicalBytes == 16)
    let x = try NDArray([Float](repeating: 3, count: 4), [1, 4])
    try await stream.prefill(["x": x])
    try await peer.prefill(["x": x])
    do {
        let hold = try pool.reserve(pool.remaining)
        defer { withExtendedLifetime(hold) {} }
        await #expect(throws: AdmissionFailure.self) {
            try await stream.transferForProbe(bridge, resources: .current())
        }
        #expect(stream.preference == .cpu)
        #expect(await stream.steps == 0)
    }
    for i in 0..<2 {
        try await stream.transferForProbe(bridge, resources: .current())
        let owner: Preference = i == 0 ? .system : .cpu
        #expect(stream.preference == owner && stream.stateCost.owner == .coreAI(owner))
        #expect(pool.reserved == stream.stateBytes + peer.stateBytes)
        try await stream.verifyState(against: peer)
        let result = try await stream.decode(["x": x])
        #expect(try result.tensor("y").values(Float.self) == [Float](repeating: Float(12 + i * 6), count: 4))
        _ = try await peer.decode(["x": x])
        try await stream.verifyState(against: peer)
    }
    try await stream.reset()
    try await peer.reset()
    #expect(pool.reserved == 0)
}

@Test(.enabled(if: hasFixtures)) func interactiveRoutingIsSessionScopedAndHonorsExplicitPolicy() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let asset = fixtures.appending(path: "feedback.aimodel")
    let plans = PlanDirectory(dir)
    let model = try await Adaptive.load(model: asset, goal: .energy, options: .init(plans: plans))
    let automatic = try model.stream()
    let x = try NDArray([Float](repeating: 1, count: 4), [1, 4])
    for turn in 0..<4 {
        _ = try await automatic.prefill(["x": x])
        for i in 1...4 {
            let output = try await automatic.decode(["x": x])
            #expect(try output.tensor("y").values(Float.self) == [Float](repeating: Float(2 * (1 + i)), count: 4))
        }
        let status = try #require(await automatic.programStatus)
        #expect(status.steps == 4 && status.decision.route == automatic.preference?.rawValue)
        #expect(status.decision.requested == .energy && status.decision.objective == .performance)
        #expect(!status.decision.calibrated && status.decision.estimatedMJ == nil)
        if turn < 3 {
            #expect(status.comparedSteps == nil && automatic.preference == .system)
        } else if let trial = status.decision.programTrial {
            #expect(trial.rounds == 4 && status.comparedSteps == 4)
        }
        try await automatic.reset()
        #expect(await automatic.programStatus == nil)
    }
    for options in [
        LoadOptions(plans: plans, preference: .cpu), LoadOptions(plans: plans, mode: .frozen),
        LoadOptions(plans: plans, learning: .disabled),
    ] {
        let pinned = try await Adaptive.load(model: asset, options: options)
        let stream = try pinned.stream()
        _ = try await stream.prefill(["x": x])
        #expect(await stream.programStatus == nil)
        #expect(stream.preference == (options.preference ?? .system))
        try await stream.reset()
    }
}

/// Optional asset from the existing gated decoder fixture. Exercise real
/// state cells without requiring any new model downloads or authoring.
@Test(.enabled(if: configuration["ADAPTIVE_GATED_MODEL"] != nil))
func nativeKVSurvivesBothPreferenceChangesAndRawCalls() async throws {
    let path = try #require(configuration["ADAPTIVE_GATED_MODEL"])
    let asset = try Artifact.open(URL(fileURLWithPath: path))
    try asset.summary.checkRecurrent(on: .system)
    let contract = SequenceSession.Contract(limit: 16, native: ["kv"])
    let rules = ProgramProbes(inputs: ["decode": [
        "slot": .oneHot(axis: 3, prompt: "x", promptAxis: 3),
        "mask": .prefixMask(axis: 1, prompt: "x", promptAxis: 3, masked: -10000, appendCurrent: true),
    ]])
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let store = try ProgramStore()
    let handle = try await Adaptive.load(
        model: asset.url,
        options: .init(programStore: store, plans: PlanDirectory(dir), programProbes: rules))
    guard case .graph(let engine) = handle else { Issue.record("expected an asset"); return }
    let reference = try engine.model.stateOwner()
    guard case .ndArray(let x) = reference.descriptors["prefill"]?.inputDescriptor(of: "x"),
        case .ndArray(let kv) = reference.descriptors["prefill"]?.stateDescriptor(of: "kv"),
        x.shape.count == 4, kv.shape.count == 4 else {
        Issue.record("expected a gated decoder")
        return
    }
    let capacity = kv.shape[3]
    let step = [4, 1, capacity + 1, 1, 5, 1, 1, 1, capacity, 5, 1, 768, 1, 1]
    let request = RequestClass(
        NativeSequence.phase, shape: [5] + x.shape + step + step + step, expectedSteps: 3)
    let input = try ProgramProbe(model: engine.model, key: request, sequence: contract).input(pass: 0)
    let pool = engine.model.stateBudget
    let control = try SequenceSession(program: reference, contract: contract, stateBudget: pool)
    let raw = try handle.nativeSession(startingAt: "prefill")
    let inferred = try handle.stream()
    let prompt = try SequenceBindings.read(input, ["x"], "prefill/")
    let first = try await control.prefill(prompt)
    let rawFirst = try await raw.call(FunctionInput("prefill", prompt))
    let inferredFirst = try await inferred.prefill(prompt)
    #expect(try ProgramResponse.matches(rawFirst, first))
    #expect(try ProgramResponse.matches(inferredFirst, first))
    #expect(await inferred.stateCost?.stateBytes == raw.stateBytes)
    await #expect(throws: AdaptiveError.self) { try await inferred.prefill([:]) }

    func frame(_ inputs: [String: NDArray], _ outputs: [String: NDArray]) throws -> ProgramStepShape {
        let shape = try #require(ProgramStepShape.dimensions(inputs))
        return ProgramStepShape(input: shape, output: try #require(ProgramResponse(outputs)))
    }
    var frames = [try frame(prompt, first)]
    let tokens = try (0..<3).map { try SequenceBindings.read(input, ["mask", "slot", "x"], "decode/\($0)/") }
    for token in tokens {
        let expected = try await control.decode(token)
        let direct = try await raw.call(FunctionInput("decode", token))
        let streamed = try await inferred.decode(token)
        #expect(try ProgramResponse.matches(direct, expected))
        #expect(try ProgramResponse.matches(streamed, expected))
        frames.append(try frame(token, expected))
    }
    #expect(await raw.calls == 4)
    #expect(await raw.status?.steps == 3)
    #expect(await inferred.programStatus?.steps == 3)
    try await inferred.reset()
    try await raw.reset()
    try await control.reset()
    #expect(pool.reserved == 0)

    // Check an uninterrupted specialization before attributing any error to
    // state transfer. A numerically invalid program must never enter a plan.
    let key = ProgramStreamKey(contract: contract, prompt: frames[0].input)
    let search = ProgramSearch(asset: asset, store: store)
    let plan = try await search.compareStream(engine.model, key: key, frames: frames, current: { .current() })
    let probe = try SequenceProbe(input, contract: contract, program: reference, frames: frames)
    var qualified = 0
    for unit in [Preference.cpu, .gpu] {
        let candidate = try await store.open(asset, preference: unit).program
        let fixed = try SequenceSession(program: candidate, contract: contract, stateBudget: pool)
        let moved = try SequenceSession(program: reference, contract: contract, stateBudget: pool)
        let transfer = try ProgramTransfer(
            reference: reference, candidate: candidate, contract: contract, budget: pool)
        let start = try await control.prefill(prompt)
        let steady = try await fixed.prefill(prompt)
        let initial = try await moved.prefill(prompt)
        #expect(try ProgramResponse.matches(initial, start))
        var valid = try ProgramResponse.matches(steady, start)
        var transferMismatch = false
        for (i, token) in tokens.enumerated() {
            if i > 0 {
                let handoff = try await moved.handoffForProbe(transfer, resources: .current())
                #expect(handoff.copied == handoff.logical && handoff.forwarded == 0)
                #expect(handoff.additional == moved.stateBytes)
                try await control.verifyState(against: moved)
            }
            let expected = try await control.decode(token)
            let direct = try await fixed.decode(token)
            let actual = try await moved.decode(token)
            let correct = try ProgramResponse.matches(direct, expected)
            if !correct { valid = false }
            if try !ProgramResponse.matches(actual, expected) {
                try #require(!correct && moved.preference == unit)
                transferMismatch = true
            }
            try await control.verifyState(against: moved)
        }
        try await moved.reset()
        try await fixed.reset()
        try await control.reset()
        #expect(pool.reserved == 0)
        if transferMismatch {
            // The very same handoff must fail the production comparison.
            do {
                _ = try await probe.verify(
                    reference: reference, startingOn: reference, budget: pool, transfer: transfer,
                    current: { .current() }, check: {})
                Issue.record("admitted a numerically invalid handoff")
            } catch let error as AdaptiveError {
                #expect(error.description == "preference change altered a public result")
            }
        }
        if valid {
            qualified += 1
        } else {
            #expect(plan.trial.rejected[unit.rawValue] == "a step disagreed with the reference")
            #expect(plan.trial.mediansMS[unit.rawValue] == nil && plan.fresh?.preference != unit)
            #expect(plan.bridge?.candidate.preference != unit)
            #expect(plan.phase?.bridge.reference.preference != unit && plan.phase?.bridge.candidate.preference != unit)
        }
        print("Native KV", unit.rawValue, "fixed control passed", valid, "handoff passed", !transferMismatch)
        #expect(pool.reserved == 0)
    }
    #expect(qualified > 0)
}

@Test(.enabled(if: hasFixtures)) func declaredShapesStillPinOtherwiseDynamicFeedback() async throws {
    let asset = try Artifact.open(fixtures.appending(path: "family/dynamic.aimodel"))
    let store = try ProgramStore()
    let program = try await store.open(asset, preference: .cpu).program
    let alternate = try await store.open(asset, preference: .system).program
    let pool = try MemoryBudget(bytes: 1 << 20)
    let contract = SequenceSession.Contract(
        prefill: "add", decode: "add", limit: 3, links: ["x": "twice"], stateShapes: ["x": [1, 8, 7]])
    let stream = try SequenceSession(program: program, contract: contract, stateBudget: pool)
    let link = try ProgramTransfer(reference: program, candidate: alternate, contract: contract, budget: pool)
    #expect(link.logicalBytes == 8 * 7 * 4)
    let input = try NDArray([Float](repeating: 1, count: 56), [1, 8, 7])
    let wrong = try NDArray([Float](repeating: 1, count: 84), [1, 12, 7])
    try await stream.prefill(["x": input])
    await #expect(throws: AdaptiveError.self) { try await stream.prefill(["x": wrong]) }
    #expect(await stream.steps == 0)
    #expect(pool.reserved == stream.stateBytes)
    try await stream.transferForProbe(link, resources: .current())
    _ = try await stream.decode([:])
    let state = await stream.explicitState
    #expect(try state.tensor("x").values(Float.self) == [Float](repeating: 4, count: 56))
    try await stream.reset()
    #expect(pool.reserved == 0)
}

@Test func dynamicFeedbackTracksOneGrowingAxisAndRejectsShapeDrift() throws {
    let a = [1, 5, 2, 8], b = [1, 6, 2, 8]
    #expect(try ProgramCarryLayout.growthAxis(from: a, to: b, prior: nil, retained: false) == 1)
    #expect(try ProgramCarryLayout.growthAxis(from: b, to: b, prior: 1, retained: false) == 1)
    #expect(throws: AdaptiveError.self) {
        try ProgramCarryLayout.growthAxis(from: b, to: a, prior: 1, retained: false)
    }
    #expect(throws: AdaptiveError.self) {
        try ProgramCarryLayout.growthAxis(from: a, to: b, prior: nil, retained: true)
    }
    #expect(throws: AdaptiveError.self) {
        try ProgramCarryLayout.growthAxis(from: b, to: [1, 6, 3, 8], prior: 1, retained: false)
    }
    #expect(throws: AdaptiveError.self) {
        try ProgramCarryLayout.growthAxis(from: a, to: [1, 6, 3, 8], prior: nil, retained: false)
    }
    let frames: [[String: [Int]]] = (0...3).map { i in
        ["a": [1, 5 + i, 8], "b": [2, 4, 10 + i * 2], "c": [5, 4]]
    }
    let series = try #require(ProgramGrowth(frames))
    #expect(series.shapes(after: 20) == ["a": [1, 25, 8], "b": [2, 4, 50], "c": [5, 4]])
    #expect(series.shapes(after: Int.max) == nil)
    #expect(ProgramGrowth(Array(frames.prefix(3))) == nil)
    #expect(ProgramGrowth(frames + [frames[3]]) == nil)
}

@Test(.enabled(if: hasFixtures)) func outputBoundFeedbackResolvesAgainAfterPromptReplacement() async throws {
    let asset = try Artifact.open(fixtures.appending(path: "family/dynamic.aimodel"))
    let store = try ProgramStore()
    let program = try await store.open(asset, preference: .cpu).program
    let alternate = try await store.open(asset, preference: .system).program
    let pool = try MemoryBudget(bytes: 1 << 20)
    let contract = SequenceSession.Contract(prefill: "add", decode: "add", limit: 3, links: ["x": "twice"])
    let stream = try SequenceSession(program: program, contract: contract, stateBudget: pool)
    let link = try ProgramTransfer(reference: program, candidate: alternate, contract: contract, budget: pool)
    #expect(stream.stateBytes == 0 && stream.dynamicStateShapes.isEmpty)
    #expect(stream.stateCost.unresolvedSlots == 1)
    let x = try NDArray([Float](repeating: 1, count: 56), [1, 8, 7])
    let y = try NDArray([Float](repeating: 2, count: 84), [1, 12, 7])
    try await stream.prefill(["x": x])
    #expect(stream.dynamicStateShapes == ["x": [1, 8, 7]])
    #expect(stream.stateBytes >= 56 * 4 && pool.reserved == stream.stateBytes)
    #expect(stream.stateCost.unresolvedSlots == 0)
    do {
        let hold = try pool.reserve(pool.remaining)
        defer { withExtendedLifetime(hold) {} }
        await #expect(throws: AdmissionFailure.self) { try await stream.prefill(["x": y]) }
        await #expect(throws: AdmissionFailure.self) { try await stream.decode([:]) }
        #expect(await stream.steps == 0)
        #expect(stream.dynamicStateShapes == ["x": [1, 8, 7]])
    }
    let moved = try await stream.transferForProbe(link, resources: .current())
    #expect(moved == 56 * 4 && stream.preference == .system)
    _ = try await stream.decode([:])
    let state = await stream.explicitState
    #expect(try state.tensor("x").values(Float.self) == [Float](repeating: 4, count: 56))
    try await stream.prefill(["x": y])
    #expect(stream.dynamicStateShapes == ["x": [1, 12, 7]])
    #expect(stream.stateBytes >= 84 * 4 && pool.reserved == stream.stateBytes)
    try await stream.reset()
    #expect(stream.dynamicStateShapes.isEmpty && stream.stateBytes == 0 && pool.reserved == 0)
    #expect(stream.stateCost.unresolvedSlots == 1)
}

@Test(.enabled(if: hasFixtures)) func explicitStateTransfersUseTheLiveStrideAndExtent() async throws {
    // Supply completed output tensors directly to the frame ABI to exercise
    // growth independently of the fixture's shape-preserving arithmetic.
    let asset = try Artifact.open(fixtures.appending(path: "family/dynamic.aimodel"))
    let store = try ProgramStore()
    let a = try await store.open(asset, preference: .cpu).program
    let b = try await store.open(asset, preference: .system).program
    let pool = try MemoryBudget(bytes: 1 << 20)
    let contract = SequenceSession.Contract(prefill: "add", decode: "add", limit: 8, links: ["x": "twice"])
    let bridge = try ProgramTransfer(reference: a, candidate: b, contract: contract, budget: pool)
    var frame = try ProgramFrame(bridge.original, first: "add", budget: pool)
    for n in 5...10 {
        let data = (0..<(7 * n)).map { Float($0 + n) }
        let value = try NDArray(data, [1, n, 7])
        try frame.install(["x": value], decoding: n > 5, provision: frame.prepareUpdate())
        #expect(frame.placement.bytes == pool.reserved)
        if n == 7 || n == 9 {
            let prediction = 7 * (n + 3) * 4
            do {
                let old = frame
                #expect(throws: AdmissionFailure.self) {
                    try bridge.move(old, resources: .current(), nextUpdateBytes: pool.remaining + 1)
                }
                #expect(pool.reserved == old.placement.bytes)
            }
            frame = try bridge.move(frame, resources: .current(), nextUpdateBytes: prediction)
            #expect(pool.reserved == frame.placement.bytes + max(prediction, frame.placement.live.feedback))
        }
        #expect(try bridge.liveBytes(frame.placement) == 7 * n * 4)
        #expect(try frame.carry.tensor("x").values(Float.self) == data)
    }
    #expect(frame.owner === a)
    let shorter = try NDArray([Float](repeating: 0, count: 63), [1, 9, 7])
    #expect(throws: AdaptiveError.self) { try frame.install(["x": shorter], decoding: true) }
    #expect(frame.placement.live.shapes["x"] == [1, 10, 7])
}

@Test(.enabled(if: hasFixtures)) func compatiblePromptLeasesAreSharedButMutableSuccessorsAreNot() async throws {
    let asset = try Artifact.open(fixtures.appending(path: "family/dynamic.aimodel"))
    let store = try ProgramStore()
    let a = try await store.open(asset, preference: .cpu).program
    let b = try await store.open(asset, preference: .system).program
    let pool = try MemoryBudget(bytes: 1 << 20)
    let shape = [1, 8, 7]
    for retained in [true, false] {
        let edges = ["x": "twice"]
        let contract = SequenceSession.Contract(
            prefill: "add", decode: "add", limit: 3, links: retained ? [:] : edges,
            retained: retained ? edges : [:])
        let bridge = try ProgramTransfer(reference: a, candidate: b, contract: contract, budget: pool)
        var frame = try ProgramFrame(bridge.original, first: "add", budget: pool)
        let src = try #require(try bridge.original.resolving(["x": shape], decoding: false).carry["x"])
        let dst = try #require(try bridge.alternate.resolving(["x": shape], decoding: false).carry["x"])
        let completed = try ProgramState.zeroed(src)
        try frame.install(["x": completed], decoding: false)
        let prepared = try bridge.prepare(frame)
        let traffic = prepared.traffic
        #expect(traffic.logical == 224)
        #expect(ProgramTransfer.canForward(completed, from: src, to: src))
        if src == dst {
            #expect(traffic.shared == ["x"] && traffic.copied == 0)
        }
        let prior = pool.reserved
        var moved = try prepared.move(resources: .current())
        #expect(pool.reserved == prior + traffic.additional)
        #expect(try moved.agrees(with: frame))
        if retained {
            #expect(try moved.prepareUpdate() == nil)
        } else {
            let update = try #require(try moved.prepareUpdate())
            #expect(pool.reserved >= prior + traffic.additional + 224)
            let next = try NDArray([Float](repeating: 3, count: 56), shape)
            try moved.install(["x": next], decoding: true, provision: update)
            #expect(try frame.carry.tensor("x").values(Float.self) == [Float](repeating: 0, count: 56))
        }
        let padded = NDArray(shape: shape, scalarType: .float32, strides: [128, 16, 1])
        if padded.strides != dst.preferredStrides {
            #expect(!ProgramTransfer.canForward(padded, from: src, to: dst))
        }
        withExtendedLifetime((frame, moved)) {}
    }
    #expect(pool.reserved == 0)
}

@Test func expandingSharedCacheHasReadCostButNoPerByteCopyCharge() throws {
    let transport = ProgramTransport(logical: 64, forwarded: 64, additional: 0, shared: ["past"])
    let rates = TransitionRates(
        route: "target", hostMS: 5, deviceMS: 0.1, uploadMS: 2, downloadMS: 2,
        uploadBytes: 64, downloadBytes: 64, qualificationMS: 0, outbound: transport)
    func offer(_ live: ProgramTransport, future: Int) -> ContinuationDecision? {
        rates.offer(
            toDevice: true, host: "source", recent: [5, 5, 5], remaining: 12, bytes: live.logical,
            uses: 10, observedMS: nil, projectedBytes: future, transport: live)
    }
    let grown = ProgramTransport(logical: 512, forwarded: 512, additional: 0, shared: ["past"])
    let first = try #require(offer(transport, future: 64))
    let next = try #require(offer(grown, future: 1024))
    #expect(first.estimatedMoveMS == 2 && next.estimatedMoveMS == 2)
    #expect(next.estimatedSavingMS < first.estimatedSavingMS)
    #expect(next.copiedBytes == 0 && next.forwardedBytes == 512 && next.additionalStateBytes == 0)
    #expect(offer(.init(logical: 512, forwarded: 0, additional: 512, shared: []), future: 512) == nil)
    #expect(offer(.init(logical: 512, forwarded: 512, additional: 0, shared: ["other"]), future: 512) == nil)
}
