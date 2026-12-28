import CoreAI
import Testing
@testable import AdaptiveInference

/// One full horizon, one ring which already wrapped before the first
/// expansion, and one input suffix which reaches its bound during growth.
private func growingGraph() throws -> TensorProgram {
    let g = try Attention(heads: 1, kvHeads: 1, width: 1)
    let conv = try TemporalConvolution(taps: 5)
    return try TensorProgram(
        input: "x", inputWidth: 1,
        steps: [
            .init("local", .attention(g, causal: true, window: 2), inputs: ["x", "x", "x"]),
            .init("filtered", .convolution(conv, weight: "f"), inputs: ["x"]),
            .init("result", .attention(g, causal: true), inputs: ["x", "filtered", "local"]),
        ],
        weights: ["f": Matrix(rows: 1, columns: 5, [0.125, -0.5, 0.125, 0.5, 0.25])], output: "result")
}

@Test func expansionAccountsForBothPrivateLayoutsAndLeavesFullRingsInPlace() throws {
    let schema = try #require(try growingGraph().stateSchema)
    let initial = try schema.bytes(capacity: 3, storage: .privateMetal)
    let next = try schema.bytes(capacity: 4, storage: .privateMetal)
    let coexist = 3 * 4 + 3 * 8
    let need = next - initial + coexist
    #expect(throws: AdmissionFailure.self) {
        try StreamExpansion(
            schema: schema, storage: .privateMetal, current: 3, limit: 500, reserved: initial, available: need - 1)
    }
    let one = try StreamExpansion(
        schema: schema, storage: .privateMetal, current: 3, limit: 500, reserved: initial, available: need)
    #expect(one.capacity == 4 && one.bytes == next && one.temporaryBytes == coexist)
    #expect(one.moves.map(\.slot.node) == ["filtered", "result"])
    #expect(one.moves.map(\.planes) == [1, 2])
    #expect(one.moves.map(\.oldStride) == [12, 12])
    #expect(one.moves.map(\.newStride) == [16, 16])
    let two = try StreamExpansion(
        schema: schema, storage: .privateMetal, current: 4, limit: 6, reserved: next, available: 200)
    #expect(two.capacity == 6 && two.moves.map(\.slot.node) == ["result"])
    let cpu = try StreamExpansion(
        schema: schema, storage: .pagedCPU, current: 3, limit: 500, reserved: initial, available: next - initial)
    #expect(cpu.capacity == 4 && cpu.moves.isEmpty && cpu.temporaryBytes == 0)
}

@Test func openStreamsGrowWithoutReplayAndRetryBeforeMutation() async throws {
    let program = try growingGraph()
    let x = try Matrix(rows: 18, columns: 1, (0..<18).map { Float(($0 * 7) % 17 + 1) / 18 })
    func input(_ rows: Range<Int>) throws -> NDArray { try NDArray(Array(x.elements[rows]), [rows.count, 1]) }
    for id in ["host", "sequence/metal"] {
        let pool = try MemoryBudget(bytes: 8192)
        let engine = try Adaptive.load(model: program, mode: .fixed(id), stateBudget: pool)
        let truth = try await engine.model.graph.execute(x, route: "host").tensor
        let live = try engine.session()
        let cost = try live.schema.bytes(capacity: 3, storage: id == "host" ? .pagedCPU : .privateMetal)
        var competing: MemoryBudget.Reservation? = try pool.reserve(pool.limit - cost)
        _ = try await live.prefill(input(0..<2))
        _ = try await live.decode(input(2..<3))
        #expect(await live.status?.capacity == 3)
        await #expect(throws: AdmissionFailure.self) { try await live.decode(input(3..<4)) }
        #expect(await live.position == 3)
        #expect(await live.status?.growths == 0)
        #expect(competing?.bytes == pool.limit - cost)
        competing = nil
        #expect(pool.reserved == cost)
        for i in 3..<18 {
            let y = try await live.decode(input(i..<(i + 1)))
            let answer = try #require(try y.values(Float.self).first)
            #expect(abs(answer - truth.elements[i]) < 0.0001)
            let status = try #require(await live.status)
            #expect(status.position == i + 1 && status.capacity >= status.position)
            #expect(status.reservedBytes == pool.reserved && status.decision.route == id)
        }
        let status = try #require(await live.status)
        #expect(status.growths == 3)
        if id == "host" {
            #expect(status.stateCopyBytes == 0)
        } else {
            #expect(status.stateCopyBytes == 36 + 6 * 8 + 12 * 8)
            #expect(status.residency.readbackBytes == 18 * 4)
        }
        try await live.reset()
        #expect(pool.reserved == 0)

        let bounded = try engine.session(capacity: 3)
        _ = try await bounded.prefill(input(0..<2))
        _ = try await bounded.decode(input(2..<3))
        await #expect(throws: AdaptiveError.self) { try await bounded.decode(input(3..<4)) }
        #expect(await bounded.status?.growths == 0)
        try await bounded.reset()
        #expect(pool.reserved == 0)
    }
}

@Test func initialCapacityAccountsForLiveScratchAndTheSelectedPlacement() async throws {
    let compiler = try #require(try EditableModel(program: growingGraph()).streaming)
    let request = RequestClass(StreamCompiler.openPhase, shape: [2, 1])
    let small = Resources(available: 1024)
    let binding = try await compiler.bind(request, route: "host", capacity: 3, resources: small, allowGrowth: true)
    #expect(binding.capacity >= 3 && binding.bytes < small.available)
    #expect(binding.growthLimit == compiler.maxRows)
    #expect(try compiler.openCapacity(after: 2, storage: .pagedCPU) > binding.capacity)
    await #expect(throws: AdmissionFailure.self) {
        try await compiler.bind(request, route: "host", capacity: 2048, resources: small)
    }
}
