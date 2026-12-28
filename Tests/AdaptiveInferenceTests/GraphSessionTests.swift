import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private func sequenceProgram(causal: Bool = true, fixed: Int? = nil) throws -> TensorProgram {
    let g = try Attention(heads: 2, kvHeads: 1, width: 2)
    return try TensorProgram(
        input: "features", inputWidth: 4, rows: fixed, batched: true,
        steps: [
            .init("q", .rotary(width: 2, theta: 10000), inputs: ["features"]),
            .init("half", .projection("w"), inputs: ["features"]),
            .init("k", .rotary(width: 2, theta: 10000), inputs: ["half"]),
            .init("a", .attention(g, causal: causal), inputs: ["q", "k", "half"]),
            .init("b", .add, inputs: ["a", "features"]),
            .init("second", .attention(g, causal: true), inputs: ["b", "half", "half"]),
            .init("s", .cumulativeSum(exclusive: true), inputs: ["second"]),
            .init("y", .add, inputs: ["s", "b"]),
        ], weights: ["w": Matrix(rows: 2, columns: 4, [1, 0, 0, -0.5, 0, 1, 0.5, 0])], output: "y")
}

private func sequenceArray(_ x: Matrix) throws -> NDArray {
    try NDArray(x.elements, [1, x.rows, x.columns])
}

private func resultMatrix(_ x: NDArray) throws -> Matrix {
    let rows = x.shape[1]
    return try Matrix(rows: rows, columns: 4, x.values(Float.self, shape: [1, rows, 4]))
}

@Test func inferredStateAndIndependentCausalReference() async throws {
    let program = try sequenceProgram()
    let schema = try #require(program.stateSchema)
    #expect(schema.cacheCount == 2)
    #expect(schema.slots.filter { $0.kind == .keyValue }.map(\.node) == ["a", "second"])
    #expect(try schema.bytes(capacity: 17, storage: .pagedCPU) == 2 * 32 * 2 * 8 + 16)
    #expect(try schema.bytes(capacity: 17, storage: .privateMetal) == 2 * 17 * 2 * 8 + 16)
    #expect(throws: AdaptiveError.self) { try schema.bytes(capacity: Int.max, storage: .pagedCPU) }
    #expect(try sequenceProgram(causal: false).stateSchema == nil)
    #expect(try sequenceProgram(fixed: 3).stateSchema == nil)
    let invalid = try Adaptive.load(model: sequenceProgram(causal: false))
    #expect(throws: AdaptiveError.self) { try invalid.session() }

    let x = try fixture(19, 4, seed: 163)
    let input = try FunctionInput.sequence(
        prompt: sequenceArray(x.taking(0..<3)), continuation: sequenceArray(x.taking(3..<19)))
    let engine = try Adaptive.load(model: program, goal: .energy)
    let incremental = try await engine.run(input)
    #expect(incremental.receipt.decision.route == "host")
    #expect(incremental.receipt.decision.objective == .performance)
    #expect(incremental.receipt.request == RequestClass("sequence", shape: [3, 4], expectedSteps: 16))
    let complete = try await engine.model.graph.execute(x, route: "host").tensor
    let y = try resultMatrix(incremental.output.tensor("y"))
    #expect(try y.worstRowError(to: complete) < 0.0001)
    let full = try await engine.model.execute(input, route: StreamCompiler.recompute)
    #expect(try resultMatrix(full.tensor("y")).worstRowError(to: complete) < 0.0001)
    let shifted = try Matrix(rows: 2, columns: 1, [1e5, 2])
    let actual = try Matrix(rows: 2, columns: 1, [1e5, 3])
    #expect(try actual.relativeError(to: shifted) < 0.005)
    #expect(try actual.worstRowError(to: shifted) == 0.5)
}

@Test func sessionIsolationAdmissionAndReplacement() async throws {
    let program = try sequenceProgram()
    let bytes = try #require(program.stateSchema).bytes(capacity: 4, storage: .pagedCPU)
    let budget = try MemoryBudget(bytes: bytes * 2)
    let engine = try Adaptive.load(model: program, stateBudget: budget)
    let a = try engine.session(capacity: 4), b = try engine.session(capacity: 4)
    let x = try fixture(4, 4, seed: 819), z = try fixture(4, 4, seed: 72)
    let p = try sequenceArray(x.taking(0..<2)), q = try sequenceArray(z.taking(0..<2))
    let token = try sequenceArray(x.taking(2..<3))
    await #expect(throws: AdaptiveError.self) { try await a.decode(token) }
    _ = try await a.prefill(p, expectedSteps: 2)
    _ = try await b.prefill(q, expectedSteps: 2)
    #expect(budget.reserved == 2 * bytes)
    await #expect(throws: AdmissionFailure.self) { try await a.prefill(q) }
    let wrong = try NDArray([Int32](repeating: 1, count: 4), [1, 1, 4])
    let nan = try NDArray([Float.nan, 0, 0, 1], [1, 1, 4])
    for invalid in [wrong, nan, p] {
        await #expect(throws: AdaptiveError.self) { try await a.decode(invalid) }
    }
    #expect(await a.position == 2)
    for i in 2..<4 {
        for (session, values) in [(a, x), (b, z)] {
            let y = try await session.decode(sequenceArray(values.taking(i..<(i + 1))))
            let reference = try await engine.model.graph.execute(
                values.taking(0..<(i + 1)), route: "host").tensor
            #expect(try resultMatrix(y).relativeError(to: reference.taking(i..<(i + 1))) < 0.0001)
        }
    }
    await #expect(throws: AdaptiveError.self) { try await b.decode(token) }
    try await b.reset()
    #expect(budget.reserved == bytes)
    _ = try await a.prefill(q)
    #expect(await a.position == 2)
    #expect(budget.reserved == bytes)
    try await a.reset()
    #expect(budget.reserved == 0)
    #expect(await a.status == nil)
}

@Test func accumulatorIsIndependentOfAttentionAndFailedWritesInvalidate() async throws {
    let program = try TensorProgram(
        input: "data", inputWidth: 1,
        steps: [
            .init("sum", .cumulativeSum(exclusive: false), inputs: ["data"]),
            .init("inverse", .unary(.reciprocal), inputs: ["sum"]),
        ], weights: [:], output: "inverse")
    let budget = try MemoryBudget(bytes: 4)
    let session = try Adaptive.load(model: program, stateBudget: budget).session(capacity: 18)
    let one = try NDArray([Float(1)], [1, 1]), negative = try NDArray([Float(-1)], [1, 1])
    #expect(session.schema.cacheCount == 0)
    let y = try await session.prefill(one)
    #expect(try y.values(Float.self) == [1])
    // The accumulator was updated before the reciprocal failed.
    await #expect(throws: AdaptiveError.self) { try await session.decode(negative) }
    #expect(await session.position == 0)
    #expect(budget.reserved == 0)
    await #expect(throws: AdaptiveError.self) { try await session.decode(one) }
    _ = try await session.prefill(negative)
    let t = try await session.decode(negative)
    #expect(try t.values(Float.self) == [-0.5])
}

@Test func metalStateAndHostAgreeAcrossAllSteps() async throws {
    let program = try sequenceProgram()
    let engine = try Adaptive.load(model: program, mode: .fixed("sequence/metal"))
    let session = try engine.session(capacity: 18)
    let x = try fixture(18, 4, seed: 9117)
    let full = try await engine.model.graph.execute(x, route: "host").tensor
    let y = try await session.prefill(sequenceArray(x.taking(0..<2)), expectedSteps: 16)
    #expect(try resultMatrix(y).worstRowError(to: full.taking(0..<2)) < 0.005)
    for i in 2..<18 {
        let token = try sequenceArray(x.taking(i..<(i + 1)))
        let next = try await session.decode(token)
        #expect(try resultMatrix(next).worstRowError(to: full.taking(i..<(i + 1))) < 0.005)
    }
    let status = try #require(await session.status)
    #expect(status.storage == .privateMetal)
    #expect(status.residency.sharedHandoffs > 0)
    #expect(status.residency.readbackBytes == x.elements.count * 4)
    #expect(status.residency.uploadedBytes == x.elements.count * 4)
}

@Test func localAttentionKeepsAbsolutePositionsAcrossPageAndChunkBoundaries() async throws {
    let g = try Attention(heads: 2, kvHeads: 1, width: 2)
    let n = 75
    let query = try fixture(n, 4, seed: 201)
    let key = try fixture(n, 2, seed: 202), value = try fixture(n, 2, seed: 203)
    for window in [1, 3, 17, 33] {
        let pages = try PagedKV(
            attention: g, pageSize: 8, limit: n, budget: MemoryBudget(bytes: 2048), window: window)
        let expected = try g.evaluate(query: query, key: key, value: value, causalOffset: 0, window: window)
        var start = 0
        for end in [35, 38, 64, 65, 75] {
            let q = try query.taking(start..<end), k = try key.taking(start..<end), v = try value.taking(start..<end)
            let result = try start == 0
                ? pages.prefill(query: q, key: k, value: v) : pages.decode(query: q, key: k, value: v)
            #expect(try result.worstRowError(to: expected.taking(start..<end)) < 0.0001)
            #expect(pages.length == end)
            #expect(pages.pageIDs.count == (window + 7) / 8)
            start = end
        }
        let last = try g.evaluate(
            query: query.taking(n - 1..<n), key: key.taking(n - window..<n), value: value.taking(n - window..<n))
        #expect(try last.relativeError(to: expected.taking(n - 1..<n)) < 0.0001)
    }
}

@Test func preparedPromptChunksUseAResidentDecoderAndNoContextSizedActivations() async throws {
    let geometry = try Attention(heads: 2, kvHeads: 1, width: 2)
    let program = try TensorProgram(
        input: "x", inputWidth: 4,
        steps: [
            .init("norm", .normalize(.rmsNorm, gain: "g", bias: nil, epsilon: 1e-5), inputs: ["x"]),
            .init("k", .projection("w"), inputs: ["norm"]),
            .init("v", .silu, inputs: ["k"]),
            .init("q", .rotary(width: 2, theta: 10000), inputs: ["norm"]),
            .init("y", .attention(geometry, causal: true, window: 3), inputs: ["q", "k", "v"]),
        ], weights: ["w": fixture(2, 4), "g": Matrix(rows: 1, columns: 4, [1, 1, 1, 1])], output: "y")
    let schema = try #require(program.stateSchema)
    #expect(try schema.bytes(capacity: 1_000_000, storage: .privateMetal) == 48)
    #expect(try schema.bytes(capacity: 1_000_000, storage: .pagedCPU) == 48)
    let compiler = try StreamCompiler(
        program: program, schema: schema, maxRows: 1_000_000, budget: MemoryBudget(bytes: 48),
        metal: try? MetalExecutor(), allowANE: false, chunkLimit: 5)
    let x = try fixture(16, 4, seed: 877)
    let full = try await TensorGraph(program: program).execute(x, route: "host").tensor
    let key = RequestClass("sequence", shape: [13, 4], expectedSteps: 3)
    let routes = ["host", "sequence/resident-metal"].filter { compiler.placements[$0] != nil }
    for id in routes {
        let binding = try await compiler.bind(key, route: id, capacity: 1_000_000, resources: .current())
        #expect(Set(binding.prepared.keys) == [5, 3, 1])
        let actual = try await binding.run(x.taking(0..<13), continuation: x.taking(13..<16))
        #expect(try actual.worstRowError(to: full) < 0.005)
        #expect(await compiler.resident(key).contains(id))
        var state = try binding.makeState()
        let tail = try await state.prefillLast { range in try x.taking(range) }
        #expect(try tail.relativeError(to: full.taking(12..<13)) < 0.005)
        #expect(state.position == 13)
        if id == "sequence/resident-metal" {
            #expect(state.traffic.readbackBytes == 4 * MemoryLayout<Float>.stride)
        }
    }
}

@Test func prefillMeasurementsCannotQualifyAnOpenStream() async throws {
    let program = try sequenceProgram()
    let x = try sequenceArray(fixture(2, 4))
    let token = try sequenceArray(fixture(1, 4))
    let engine = try Adaptive.load(model: program)
    let prefill = try await engine.run(.sequence(prompt: x))
    #expect(prefill.receipt.residency == TensorResidency())
    let session = try engine.session(capacity: 9)
    _ = try await session.prefill(x, expectedSteps: 0)
    #expect(await session.status?.request == prefill.receipt.request)
    #expect(await session.status?.capacity == 2)
    await #expect(throws: AdaptiveError.self) { try await session.decode(token) }

    _ = try await session.prefill(x)
    let open = try #require(await session.status)
    #expect(open.request.phase == StreamCompiler.openPhase)
    #expect(open.request != prefill.receipt.request)
    #expect(open.capacity == 9)
    _ = try await session.decode(token)
    _ = try await session.prefill(x, expectedSteps: 1)
    let known = try #require(await session.status)
    #expect(known.request == RequestClass("sequence", shape: [2, 4], expectedSteps: 1))
    #expect(known.capacity == 3)
    _ = try await session.decode(token)
    await #expect(throws: AdaptiveError.self) { try await session.decode(token) }
    #expect(await session.position == 3)
}

@Test func residentReductionsBroadcastsAndViewsStayOnDevice() async throws {
    guard (try? MetalExecutor()) != nil else { return }
    let program = try TensorProgram(
        input: "x", inputWidth: 3,
        steps: [
            .init("sum", .cumulativeSum(exclusive: false), inputs: ["x"]),
            .init("a", .channel(.subtract, weight: "offset", left: true), inputs: ["sum"]),
            .init("b", .channel(.maximum, weight: "lower", left: false), inputs: ["a"]),
            .init("p", .softmax, inputs: ["b"]),
            .init("q", .unary(.logSoftmax), inputs: ["a"]),
            .init("v", .concatenate, inputs: ["p", "q"]),
            .init("mean", .mean, inputs: ["v"]),
            .init("centered", .binary(.subtract), inputs: ["v", "mean"]),
            .init("z", .leakyRelu(alpha: 0.1), inputs: ["centered"]),
        ], weights: [
            "offset": Matrix(rows: 1, columns: 3, [0.2, 0.5, 0.4]),
            "lower": Matrix(rows: 1, columns: 1, [0]),
        ], output: "z")
    let engine = try Adaptive.load(model: program, mode: .fixed("sequence/resident-metal"))
    let x = try fixture(7, 3, seed: 7501)
    func array(_ range: Range<Int>) throws -> NDArray {
        try NDArray(x.taking(range).elements, [range.count, 3])
    }
    let answer = try await engine.run(.sequence(prompt: array(0..<4), continuation: array(4..<7)))
    let report = try #require(answer.receipt.residency)
    #expect(report.uploadedBytes == 7 * 3 * 4)
    #expect(report.readbackBytes == 7 * 6 * 4)
    #expect(report.sequenceSubmissions == 4)
    let complete = try await engine.model.graph.execute(x, route: "host").tensor
    let actual = try Matrix(rows: 7, columns: 6, answer.output.tensor("z").values(Float.self, shape: [7, 6]))
    #expect(try actual.worstRowError(to: complete) < 0.005)
}

@Test func pagedAndFullAttentionAgreeOnFiniteScaledOverflow() throws {
    let g = try Attention(heads: 1, kvHeads: 1, width: 4)
    let x = try Matrix(rows: 1, columns: 4, Array(repeating: Float(1e19), count: 4))
    let v = try fixture(1, 4)
    let expected = try g.evaluate(query: x, key: x, value: v)
    let kv = try PagedKV(attention: g, pageSize: 1, limit: 3, budget: MemoryBudget(bytes: 96))
    #expect(try kv.prefill(query: x, key: x, value: v) == expected)
    #expect(try kv.decode(query: x, key: x, value: v) == expected)
    let invalid = try Matrix(rows: 1, columns: 4, Array(repeating: Float(1e21), count: 4))
    #expect(throws: AdaptiveError.self) { try kv.decode(query: invalid, key: x, value: v) }
    #expect(kv.length == 2 && kv.valid)
}

@Test func continuationCanDropPromptRegionsWithoutMovingState() async throws {
    let program = try TensorProgram(
        input: "features", inputWidth: 4,
        steps: [
            .init("projected", .projection("w"), inputs: ["features"]),
            .init("out", .cumulativeSum(exclusive: false), inputs: ["projected"]),
        ], weights: ["w": fixture(3, 4, seed: 1)], output: "out")
    let schema = try #require(program.stateSchema)
    let id = "sequence/prefill-gpu+host"
    let compiler = try StreamCompiler(
        program: program, schema: schema, maxRows: 100, budget: MemoryBudget(bytes: 32),
        metal: MetalExecutor(), allowANE: false, chunkLimit: 4)
    let path = try #require(compiler.placements[id])
    let decode = try #require(path.route.decodeStages)
    #expect(path.storage == .pagedCPU)
    #expect(path.route.stages[1].backend == .metal)
    #expect(decode.allSatisfy { $0.backend == .accelerate })
    #expect(decode.last == path.route.stages.last)
    let inspect = try EditableModel(program: program)
    #expect(inspect.summary.boundaryBytesPerRow[id] == (4 + 3) * 4)
    #expect(inspect.summary.decodeBoundaryBytesPerRow[id] == 0)
    #expect(inspect.graphExecutions[id] == .mixed)
    for count in [8, 9] {
        let promptOnly = RequestClass("sequence", shape: [count, 4])
        #expect(!compiler.available(promptOnly, capacity: count, interactive: false).contains(id))
        let key = RequestClass("sequence", shape: [count, 4], expectedSteps: 3)
        let x = try fixture(count + 3, 4, seed: 61)
        let y = try await TensorGraph(program: program).execute(x, route: "host").tensor
        for route in [id, "sequence/prefill-gpu+metal"] {
            let bound = try await compiler.bind(key, route: route, capacity: count + 3, resources: .current())
            // The one-row tail is a prompt specialization, never a decode fallback.
            #expect((bound.prepared[1] != nil) == (count == 9))
            let run = try await bound.runReporting(
                x.taking(0..<count), continuation: x.taking(count..<(count + 3)))
            #expect(try run.output.worstRowError(to: y) < 0.0001)
            let rows = route == id ? count : count + 3
            #expect(run.residency.uploadedBytes == rows * 4 * 4)
            #expect(run.residency.readbackBytes == rows * 3 * 4)
            let resident = await compiler.resident(key)
            #expect(resident.contains(route))
            if count == 8 {
                #expect(!resident.contains("sequence/gpu+host"))
            }
        }
    }
}

@Test func collectedRequestsTileBeyondOrdinaryForwardAndUseASeparateControl() async throws {
    let program = try TensorProgram(
        input: "x", inputWidth: 1,
        steps: [.init("sum", .cumulativeSum(exclusive: false), inputs: ["x"])],
        weights: [:], output: "sum")
    let budget = try MemoryBudget(bytes: 4)
    let engine = try Adaptive.load(model: program, stateBudget: budget)
    let model = engine.model
    let rows = model.summary.maxRows * 2 + 1
    let limit = try #require(model.summary.maxCollectedRows)
    #expect(rows + 2 <= limit)
    let x = try NDArray([Float](repeating: 1, count: rows), [rows, 1])
    let tokens = try NDArray([Float(3), -4], [2, 1])
    #expect(throws: AdaptiveError.self) { try model.classify(FunctionInput("forward", ["x": x])) }
    let input = FunctionInput.sequence(prompt: x, continuation: tokens)
    let key = try model.classify(input)
    let available = await model.available(for: key)
    #expect(available.contains("host"))
    #expect(!available.contains(StreamCompiler.recompute))
    let execution = try await engine.run(input)
    let result = try execution.output.tensor("sum").values(Float.self, shape: [rows + 2, 1])
    #expect(result[rows - 1] == Float(rows))
    #expect(result[rows] == Float(rows + 3))
    #expect(result[rows + 1] == Float(rows - 1))
    #expect(budget.reserved == 0)

    // The full reference must not allocate a single KV or accumulator slot.
    let held = try budget.reserve(4)
    let control = try await model.bindReference(key, resources: .current())
    let reference = try await control.run(input)
    #expect(try model.equivalent(execution.output, reference))
    withExtendedLifetime(held) {}
    await #expect(throws: AdmissionFailure.self) {
        try await model.bindReference(key, resources: Resources(available: 32))
    }
    let changed = try NDArray([Float(100_000), 3], [2, 1])
    let correct = try NDArray([Float(100_000), 2], [2, 1])
    #expect(try !model.equivalent(["sum": changed], ["sum": correct]))
}

@Test func implicitCapacityLeavesRoomForDecodeAndRespectsPageRounding() async throws {
    let g = try Attention(heads: 1, kvHeads: 1, width: 1)
    func program(_ window: Int?) throws -> TensorProgram {
        try TensorProgram(
            input: "x", inputWidth: 1,
            steps: [.init("y", .attention(g, causal: true, window: window), inputs: ["x", "x", "x"])],
            weights: [:], output: "y")
    }
    let x = try NDArray([Float(1), 2], [2, 1])
    let token = try NDArray([Float(3)], [1, 1])
    let pool = try MemoryBudget(bytes: 24)
    let stream = try Adaptive.load(model: program(nil), stateBudget: pool).session()
    _ = try await stream.prefill(x)
    #expect(await stream.status?.capacity == 3)
    _ = try await stream.decode(token)
    await #expect(throws: AdmissionFailure.self) { try await stream.decode(token) }
    #expect(await stream.position == 3)
    try await stream.reset()
    let explicit = try Adaptive.load(model: program(nil), stateBudget: pool).session(capacity: 4)
    await #expect(throws: AdmissionFailure.self) { try await explicit.prefill(x) }
    let local = try Adaptive.load(model: program(3), stateBudget: pool).session()
    _ = try await local.prefill(x)
    #expect(await local.status?.capacity == local.limit)
    for _ in 0..<18 { _ = try await local.decode(token) }
    #expect(pool.reserved == 24)

    let engine = try Adaptive.load(model: program(nil))
    let compiler = try #require(engine.model.streaming)
    let grow = try compiler.openCapacity(after: compiler.chunkRows, storage: .pagedCPU)
    #expect(grow > compiler.chunkRows)
}


@Test func namedTensorCallsAndStreamsShareAnInferredInterface() async throws {
    let model = ModelHandle.editable(try Adaptive.load(model: sequenceProgram()))
    let x = try fixture(4, 4, seed: 810)
    let all = try await model.call(["features": sequenceArray(x)])
    let reference = try resultMatrix(all.output.tensor("y"))
    let stream = try model.stream()
    let open = try await stream.prefill(["features": sequenceArray(x.taking(0..<3))])
    let next = try await stream.decode(["features": sequenceArray(x.taking(3..<4))])
    #expect(try resultMatrix(open.tensor("y")).worstRowError(to: reference.taking(0..<3)) < 0.0001)
    #expect(try resultMatrix(next.tensor("y")).worstRowError(to: reference.taking(3..<4)) < 0.0001)
    try await stream.reset()
    await #expect(throws: AdaptiveError.self) { try await stream.decode(["features": sequenceArray(x.taking(3..<4))]) }
    await #expect(throws: AdaptiveError.self) { try await model.call(["unknown": sequenceArray(x)]) }
}

@Test func implicitNativeFeedbackRequiresOneUnambiguousMutableFunction() throws {
    typealias Entry = ProgramSummary.Entry
    let mutable = Entry(name: "update", inputs: ["x"], states: ["memory"], outputs: ["y"])
    let other = Entry(name: "second", inputs: ["x"], states: ["memory"], outputs: ["y"])
    let read = Entry(name: "plain", inputs: ["x"], states: [], outputs: ["y"])
    let reserved = Entry(name: "adaptive.sequence/2", inputs: ["x"], states: [], outputs: ["y"])
    let contract = try #require(SequenceSession.Contract.implicitNative([read, mutable]))
    #expect(contract.prefill == "update" && contract.decode == "update" && contract.native == ["memory"])
    #expect(contract.links.isEmpty && contract.zeroed.isEmpty && contract.retained.isEmpty)
    #expect(SequenceSession.Contract.implicitNative([mutable, other]) == nil)
    #expect(SequenceSession.Contract.implicitNative([read]) == nil)
    #expect(SequenceSession.Contract.implicitNative([mutable, reserved]) == nil)
}

@Test func forecastsSeparateStateFromTransfersAndSessionFromCollectedWork() async throws {
    let program = try sequenceProgram()
    let pool = try MemoryBudget(bytes: 8192)
    let engine = try Adaptive.load(model: program, goal: .energy, stateBudget: pool)
    let handle = ModelHandle.editable(engine)
    let planned = try await handle.estimateSequencePlacement(promptRows: 3, expectedSteps: 14)
    let state = try #require(planned.reference.state)
    // Two GQA layers, one KV head of width two each. CPU rounds 17 to
    // two 16-row pages. Only the running sum occupies additional space.
    #expect(state.owner == .accelerate && state.capacity == 17 && state.decodeSteps == 14)
    #expect(state.kvBytes == 1024 && state.stateBytes == 1040)
    #expect(state.kvReadBytes == 4896 && state.kvWriteBytes == 544)
    #expect(planned.reference.boundaryBytes == 0 && planned.reference.switches == 0)
    #expect(pool.reserved == 0)
    let prompt = try sequenceArray(fixture(3, 4))
    let continuation = try sequenceArray(fixture(14, 4))
    let call = FunctionInput.sequence(prompt: prompt, continuation: continuation)
    let closed = try await handle.estimatePlacement(for: call)
    #expect(closed.reference.state?.stateBytes == state.stateBytes)
    #expect(closed.reference.peakBytes > planned.reference.peakBytes)
    let result = try await handle.call(call)
    #expect(result.receipt.decision.coldStart?.reference.state?.kvBytes == 1024)
    #expect(result.receipt.decision.objective == .performance && result.receipt.decision.measuredGoal == nil)
    try await engine.model.checkColdRoute("host", for: result.receipt.request, resources: .current())
    #expect(pool.reserved == 0)
    let session = try handle.session()
    _ = try await session.prefill(prompt, expectedSteps: 14)
    let status = try #require(await session.status)
    #expect(status.decision.coldStart?.expectedUses == 1 && status.reservedBytes == state.stateBytes)
    try await session.reset()
    let open = try await handle.estimateSequencePlacement(promptRows: 3, capacity: 17, expectedUses: 100)
    #expect(open.reference.state?.capacity == 17 && open.reference.state?.decodeSteps == nil)
    #expect(open.recommendation.route == "host" && open.minimumUsesForCheck == nil)
    await #expect(throws: AdmissionFailure.self) {
        try await handle.estimateSequencePlacement(promptRows: 3, expectedSteps: 15, capacity: 17)
    }
}

@Test func streamingEstimatesBillOnlyOneRowPerContinuationAndKeepStateLocal() async throws {
    let geometry = try Attention(heads: 2, kvHeads: 1, width: 2)
    let model = try EditableModel(program: TensorProgram(
        input: "x", inputWidth: 4, steps: [
            .init("k", .projection("w"), inputs: ["x"]),
            .init("y", .attention(geometry, causal: true, window: 3), inputs: ["x", "k", "k"]),
        ], weights: ["w": fixture(2, 4)], output: "y"))
    let compiler = try #require(model.streaming)
    let hardware = model.identity.hardware
    let resources = simulated(hardware, free: 256 << 20)
    let key = RequestClass("sequence", shape: [7, 4], expectedSteps: 4)
    let table = try await model.coldSnapshot(key, scope: .request, resources: resources, cached: nil)
    let forecast = try table.rank(resources: resources, uses: 16)
    #expect(forecast.reference.state?.kvBytes == 48)
    #expect(forecast.reference.state?.kvReadBytes == 480)
    #expect(forecast.reference.state?.kvWriteBytes == 176)
    let id = "sequence/resident-metal"
    guard compiler.placements[id] != nil, !hardware.lowPower else { return }
    let ignore = Set(model.identity.routes.map(\.id)).subtracting(["host", id])
    let plan = try table.costs.rank(resources: resources, resident: [id], expectedUses: 1, excluding: ignore)
    if plan.whole.route == id { #expect(plan.whole.state?.owner == .metal) }
    // A hypothetical whole-device route may not win on this tiny graph.
    // Price it with the same stream compiler and the language-model CPU head.
    let text = try await compiler.forecast(
        key, scope: .request, hardware: hardware, resources: resources,
        baseline: "host", forms: ["host": .whole, id: .mixed], vocabulary: 32)
    let estimate = try text.rank(resources: resources, uses: 1)
    let candidate = try #require(estimate.split)
    #expect(candidate.state?.owner == .metal && candidate.state?.kvBytes == 48)
    #expect(candidate.boundaryBytes == (7 + 4 + 1 + 4) * 4 * 4)
    #expect(candidate.switches == 10 && (candidate.switchCost ?? 0) > 0)
    #expect(candidate.submissions == 5 && candidate.setup > 0)
    let warm = try text.costs.rank(resources: resources, resident: [id], expectedUses: 1)
    #expect(warm.split?.setup == 0 && warm.split?.state?.kvBytes == 48)
    #expect(warm.split?.transfer == candidate.transfer)
}
