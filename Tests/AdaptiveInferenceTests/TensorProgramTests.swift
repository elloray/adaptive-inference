import Foundation
import Testing
@testable import AdaptiveInference

@Test func canonicalTensorProgramValidatesAndIdentifiesExecutableSemantics() async throws {
    func make(
        rows: Int? = nil, batched: Bool = false, change: Float = 0, gate: TensorProgram.Step.Kernel = .sigmoid,
        reverse: Bool = false
    ) throws -> TensorProgram {
        let steps: [TensorProgram.Step] = [
            .init("v", .bias("b"), inputs: ["features"]),
            .init("z", .relu, inputs: ["v"]),
            .init("g", gate, inputs: ["v"]),
            .init("out", .multiply, inputs: ["g", "z"]),
        ]
        return try TensorProgram(
            input: "features", inputWidth: 2, rows: rows, batched: batched,
            steps: reverse ? Array(steps.reversed()) : steps,
            weights: ["b": Matrix(rows: 1, columns: 2, [1 + change, -1])], output: "out")
    }
    let program = try make()
    #expect(try make(reverse: true).digest == program.digest)
    #expect(try make(change: 1).digest != program.digest)
    #expect(try make(rows: 1).digest != program.digest)
    #expect(try make(batched: true).digest != program.digest)
    #expect(try make(gate: .identity).digest != program.digest)
    let graph = try TensorGraph(program: program)
    let x = try Matrix(rows: 2, columns: 2, [0, -2, -3, 2])
    let output = try await graph.execute(x, route: graph.baseline)
    let value = 1 / (1 + expf(-1))
    #expect(output.tensor.elements == [value, 0, 0, value])
    let fixed = try TensorGraph(program: make(rows: 1))
    #expect(throws: AdaptiveError.self) { try fixed.classify(x) }
    let request = try graph.classify(x)
    #expect(await fixed.available(for: request).isEmpty)
    #expect(throws: AdaptiveError.self) {
        try TensorProgram(
            input: "x", inputWidth: 2,
            steps: [.init("y", .identity, inputs: ["x"]), .init("dead", .bias("b"), inputs: ["x"])],
            weights: ["b": Matrix(rows: 1, columns: 1, [1])], output: "y")
    }
}

@Test func generatedIntervalsPreserveResidualsAndBoundaries() throws {
    let program = try TensorProgram(
        input: "x", inputWidth: 2,
        steps: [
            .init("a", .relu, inputs: ["x"]),
            .init("b", .silu, inputs: ["a"]),
            .init("c", .sigmoid, inputs: ["b"]),
            .init("out", .add, inputs: ["c", "a"]),
        ], weights: [:], output: "out")
    let paths = program.generatedPaths(gpu: true, ane: true, limit: 12)
    #expect(paths.count <= 12 && Set(paths.map(\.id)).count == paths.count)
    #expect(paths.contains { $0.blocks.map(\.target) == [.gpu, .ane] })
    #expect(paths.contains { $0.blocks.map(\.target) == [.ane, .gpu] })
    #expect(paths.contains { $0.owner.count < program.steps.count })
    #expect(program.generatedPaths(gpu: false, ane: false, limit: 12).isEmpty)
    #expect(program.generatedPaths(gpu: true, ane: true, limit: 1).count == 1)
    for path in paths {
        for block in path.blocks {
            let region = block.region
            let names = Set(region.steps.map(\.name))
            let external = Set(region.steps.flatMap(\.inputs)).subtracting(names)
            #expect(external == [region.input])
            for step in program.steps where !names.contains(step.name) {
                #expect(Set(step.inputs).intersection(names).isSubset(of: [region.output]))
            }
        }
    }
}

@Test func automaticProjectionFusionAndTilingRequireEquivalentOperators() throws {
    let geometry = try Attention(heads: 4, kvHeads: 2, width: 2)
    func paths(causal: Bool, rows: Int?) throws -> [GeneratedPath] {
        let program = try TensorProgram(
            input: "source", inputWidth: 3, rows: rows,
            steps: [
                .init("left", .projection("a"), inputs: ["source"]),
                .init("middle", .projection("b"), inputs: ["source"]),
                .init("right", .projection("c"), inputs: ["source"]),
                .init("y", .attention(geometry, causal: causal), inputs: ["left", "middle", "right"]),
            ],
            weights: ["a": fixture(8, 3, seed: 1), "b": fixture(4, 3, seed: 2), "c": fixture(4, 3, seed: 3)],
            output: "y")
        return program.generatedPaths(gpu: true, ane: true, limit: 12).filter { $0.owner.count == 4 }
    }
    let full = try paths(causal: false, rows: nil)
    #expect(full.contains { $0.blocks.first?.target == .fusedANE && $0.blocks.first?.fusedGroups == 1 })
    #expect(full.contains { $0.blocks.first?.target == .fusedTileANE && $0.tiledHeads == 4 })
    let short = try paths(causal: false, rows: 256)
    #expect(short.allSatisfy { $0.tiledHeads == 0 })
    let causal = try paths(causal: true, rows: 512)
    #expect(causal.count == 1 && causal.first?.blocks.first?.target == .gpu)
}

@Test func generatedGraphRoutesMatchTheHostAndRetainTheRightShape() async throws {
    let program = try TensorProgram(
        input: "x", inputWidth: 4,
        steps: [
            .init("p", .projection("p"), inputs: ["x"]),
            .init("q", .projection("q"), inputs: ["x"]),
            .init("sum", .add, inputs: ["p", "q"]),
            .init("result", .softmax, inputs: ["sum"]),
        ],
        weights: ["p": fixture(4, 4, seed: 1), "q": fixture(4, 4, seed: 2)], output: "result")
    let graph = try TensorGraph(program: program)
    let x = try fixture(7, 4, seed: 3), other = try fixture(8, 4, seed: 4)
    let request = try graph.classify(x), next = try graph.classify(other)
    let engine = try Adaptive.load(model: graph, goal: .energy)
    let reference = try await engine.run(x)
    #expect(reference.receipt.decision.route == graph.baseline)
    let available = await graph.available(for: request)
    let warm = await graph.residentRoutes(for: request)
    let ids = available.filter { $0.hasPrefix("generated/") }
    #expect(ids.isDisjoint(with: warm))
    for route in ids.sorted() {
        let binding = try await graph.bind(request, route: route, resources: .current())
        let actual = try await binding.run(x)
        #expect(try actual.tensor.relativeError(to: reference.output.tensor) < 0.005)
        let currentRows = await graph.residentRoutes(for: request)
        let otherRows = await graph.residentRoutes(for: next)
        #expect(currentRows.contains(route) && !otherRows.contains(route))
        await #expect(throws: AdaptiveError.self) { try await binding.run(other) }
        let pinned = try Adaptive.load(model: graph, mode: .fixed(route))
        #expect(try await pinned.run(x).receipt.decision.route == route)
    }
}

@Test func scaledAttentionRecoversRepresentableSum() throws {
    let x = try Matrix(rows: 1, columns: 4, Array(repeating: Float(1e19), count: 4))
    let v = try Matrix(rows: 1, columns: 4, [1, 2, 3, 4])
    let op = try Attention(heads: 1, kvHeads: 1, width: 4)
    #expect(try op.evaluate(query: x, key: x, value: v) == v)
}

private struct ShapeDependentGraph: Workload {
    let identity: PlanIdentity
    let baseline = "reference"
    var resident: Set<String> { [baseline] }

    init() throws {
        identity = try PlanIdentity(
            model: "fixture", revision: "1",
            routes: [
                Route("reference", stages: [.init("y", on: .accelerate)]),
                Route("specialization", stages: [.init("y", on: .metal)]),
            ])
    }

    func classify(_ input: Int) -> RequestClass { RequestClass("forward", shape: [input / 10]) }

    func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        if route == "specialization", request.shape == [2] {
            throw AdmissionFailure.specialization(domain: "fixture", code: 10)
        }
    }

    func execute(_ input: Int, route: String) async throws -> Int { input }
}

@Test func aFailedSpecializationDoesNotPoisonOtherShapes() async throws {
    let model = try ShapeDependentGraph()
    let sets = try [2, 1].map { n in
        try CalibrationSet(examples: [10 * n], qualification: [10 * n + 1], sequenceDigest: String(n))
    }
    let plan = try await Calibrator.fit(
        model, sets: sets, minimumMS: 0.1, warmupMS: 0, minimumWarmups: 1
    ) { $0 == $1 }
    #expect(plan.failures["specialization"] == nil)
    #expect(plan.matched[model.classify(20)]?["specialization"] == nil)
    #expect(plan.matched[model.classify(10)]?["specialization"]?.count == 3)
    #expect(plan.rejections?.first?.request == model.classify(20))
}
