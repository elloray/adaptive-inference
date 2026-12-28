import CoreAI
import Foundation
import Metal
import Testing
@testable import AdaptiveInference

private func tinyExperts(k: Int = 2, shared: Bool = true) -> MixtureOfExperts {
    MixtureOfExperts(
        router: "r", topK: k, routed: [.init(linear: "a"), .init(linear: "b"), .init(linear: "c")],
        shared: shared ? [.init(linear: "a"), .init(linear: "d")] : [], sharedGate: shared ? "s" : nil)
}

private func tinyWeights() throws -> [String: Matrix] {
    func scale(_ factor: Float) throws -> Matrix {
        try Matrix(rows: 2, columns: 2, [factor, 0, 0, factor])
    }
    return try [
        "r": Matrix(rows: 3, columns: 2, [1, 0, 1, 0, 0, 1]),
        "a": scale(1), "b": scale(2), "c": scale(3), "d": scale(-0.5),
        "s": Matrix(rows: 1, columns: 2, [0, 0]),
    ]
}

private func expertProgram(_ layer: MixtureOfExperts, _ weights: [String: Matrix]) throws -> TensorProgram {
    try TensorProgram(
        input: "x", inputWidth: 2, steps: [.init("y", .mixture(layer), inputs: ["x"])],
        weights: weights, output: "y")
}

@Test func sparseAndSharedSemanticsArePartOfTheIR() async throws {
    let weights = try tinyWeights(), layer = tinyExperts()
    let program = try expertProgram(layer, weights)
    let graph = try TensorGraph(program: program, metal: nil)
    #expect(graph.identity.routes.map(\.id) == ["host"])
    let x = try Matrix(rows: 3, columns: 2, [1, 0, 0, 2, -1, -1])
    let actual = try await graph.execute(x, route: graph.baseline)
    let large = expf(2)
    let second = 2 * (3 * large + 1) / (large + 1) + 0.5
    let expected = try Matrix(rows: 3, columns: 2, [1.75, 0, 0, second, -1.75, -1.75])
    #expect(try actual.tensor.worstRowError(to: expected) < 1e-6)
    #expect(actual.residency.experts == nil)
    let analysis = try program.analyze(rows: 3)
    #expect(analysis.multiplyAccumulates["y"] == 3 * (6 + 8 + 8 + 2))
    #expect(analysis.operationCounts["moe"] == 1)
    #expect(try expertProgram(tinyExperts(k: 1), weights).digest != program.digest)
    #expect(try expertProgram(tinyExperts(shared: false), weights).digest != program.digest)
    var changed = weights
    changed["s"] = try Matrix(rows: 1, columns: 2, [1, 0])
    #expect(try expertProgram(layer, changed).digest != program.digest)
    let uncoupled = try expertProgram(tinyExperts(shared: false), weights)
    #expect(uncoupled.weights["s"] == nil && uncoupled.weights["d"] == nil)
}

@Test func activationGatePrecedesTheDownProjectionAndSharedGateFollowsTheSum() async throws {
    let expert = MixtureOfExperts.Expert(up: "a", gate: "b", down: "c", activation: .relu)
    let layer = MixtureOfExperts(
        router: "r", topK: 1, routed: [expert, .init(linear: "a"), .init(linear: "b")],
        shared: [.init(up: "a", down: "b")], sharedGate: "s")
    let graph = try TensorGraph(program: expertProgram(layer, tinyWeights()), metal: nil)
    let x = try Matrix(rows: 2, columns: 2, [1, -2, -1, 1])
    // First row ties on 0 and 1, second row uses linear expert 2.
    let sparse = try Matrix(rows: 2, columns: 2, [6, 0, -2, 2])
    let result = try await graph.execute(x, route: "host")
    #expect(try result.tensor.worstRowError(to: sparse.combine(x.silu(), +)) < 1e-6)
}

@Test func malformedExpertsFailBeforeAnyDeviceWork() throws {
    let weights = try tinyWeights()
    for k in [0, -1, 4] {
        #expect(throws: AdaptiveError.self) { try expertProgram(tinyExperts(k: k), weights) }
    }
    for key in ["r", "a", "s", "d"] {
        var changed = weights
        changed[key] = try Matrix(rows: 3, columns: 1, [1, 1, 1])
        #expect(throws: AdaptiveError.self) { try expertProgram(tinyExperts(), changed) }
    }
    let missing = MixtureOfExperts(
        router: "r", topK: 2, routed: tinyExperts().routed, shared: [.init(up: "a", gate: "missing", down: "d")])
    #expect(throws: AdaptiveError.self) { try expertProgram(missing, weights) }
    let stray = MixtureOfExperts(router: "r", topK: 1, routed: tinyExperts().routed, sharedGate: "s")
    #expect(throws: AdaptiveError.self) { try expertProgram(stray, weights) }
    let huge = try Matrix(rows: 1, columns: 2, [Float.greatestFiniteMagnitude, 2])
    let w = try Matrix(rows: 3, columns: 2, [2, 0, 0, 1, 0, 1])
    #expect(throws: AdaptiveError.self) { try tinyExperts().selections(huge, router: w) }
}

@Test func modelPlusGoalLoadsDataOnlyMoE() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let manifest = """
        {"version":1,"inputWidth":2,"output":"mix",
        "steps":[{"name":"mix","op":"moe","inputs":["input"],
          "mixture":{"router":"w","topK":1,"routed":[{"up":"w"},{"up":"two"}],"shared":[{"up":"w"}]}}],
        "weights":{"w":{"rows":2,"columns":2,"values":[1,0,0,1]},
                   "two":{"rows":2,"columns":2,"values":[2,0,0,2]}}}
        """
    let url = root.appending(path: EditableModel.filename)
    try Data(manifest.utf8).write(to: url)
    let input = try FunctionInput("forward", ["input": NDArray([Float(3), 1, 1, 4], [2, 2])])
    let engine = try await Adaptive.load(model: root, goal: .energy, options: .init(plans: PlanDirectory(root.appending(path: "plans"))))
    let run = try await engine.call(input)
    #expect(try TensorValues(run.output.tensor("mix")).values == [6, 2, 3, 12])
    #expect(run.receipt.decision.route == "host")
    #expect(run.receipt.decision.objective == .performance && run.receipt.decision.estimatedMJ == nil)
    let invalid = manifest.replacingOccurrences(of: "\"topK\":1", with: "\"topK\":0")
    try Data(invalid.utf8).write(to: url)
    #expect(throws: AdaptiveError.self) { try EditableModel(at: root) }
}

@Test func metalBankSupportsDifferentMLPsAndNoSharedExperts() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let layer = MixtureOfExperts(
        router: "r", topK: 2, routed: [
            .init(up: "wide", gate: "g", down: "down"),
            .init(up: "b", down: "c", activation: .geluTanh),
            .init(linear: "d"),
        ])
    var weights = try tinyWeights()
    weights["wide"] = try fixture(7, 2)
    weights["g"] = try fixture(7, 2, seed: 11)
    weights["down"] = try fixture(2, 7, seed: 17)
    let graph = try TensorGraph(program: expertProgram(layer, weights), metal: metal)
    #expect(!graph.identity.routes.contains { $0.pairedControl != nil })
    let request = RequestClass("forward", shape: [5, 2])
    let route = ExpertPlan.Mode.gpu.rawValue
    let x = try Matrix(rows: 5, columns: 2, [1, -2, 1, 1, 0, 0, 1, Float(1).nextUp, 3, 5])
    let ref = try await graph.execute(x, route: "host")
    let bound = try await graph.bind(request, route: route, resources: .current(), checkingExperts: true)
    let result = try await bound.run(x)
    #expect(try result.tensor.worstRowError(to: ref.tensor) < 1e-4)
    #expect(result.residency.experts?.selections == 10)
    #expect(result.residency.experts?.commands == 1)
    #expect(result.residency.experts?.sharedInputBytes == 0)
    #expect(result.residency.uploadedBytes == 40 && result.residency.readbackBytes == 40)
}

@Test func expertViewsAndFencesUseActualDeviceExecutors() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let layer = tinyExperts()
    let weights = try tinyWeights()
    let graph = try TensorGraph(program: expertProgram(layer, weights), metal: metal)
    let hw = graph.identity.hardware
    let gpu = ExpertPlan.Mode.gpu.rawValue, split = ExpertPlan.Mode.parallel.rawValue
    let rows = 9, bytes = rows * 2 * 4
    let request = RequestClass("forward", shape: [rows, 2])
    #expect(graph.graphExecutions[gpu] == .whole)
    let x = try fixture(rows, 2, seed: 42)
    let y = try await graph.execute(x, route: "host")
    let all = try await graph.execute(x, route: gpu)
    #expect(try all.tensor.worstRowError(to: y.tensor) < 1e-5)
    #expect(all.residency.experts?.commands == 1)
    let warm = await graph.residentRoutes(for: request)
    #expect(warm.contains(gpu) && !warm.contains(split))
    guard hw.neuralEngines > 0, metal.device.hasUnifiedMemory, Resources.current().permitsExploration(on: hw)
    else { return }
    let route = try #require(graph.identity.routes.first { $0.id == split })
    #expect(route.pairedControl == gpu && route.stages.last?.parallelBackend == .coreMLNeuralEngine)
    #expect(graph.graphExecutions[split] == .mixed)
    let bound = try await graph.bind(request, route: split, resources: .current(), checkingExperts: true)
    let second = try fixture(rows, 2, seed: 133)
    async let left = bound.run(x)
    async let right = bound.run(second)
    let (a, b) = try await (left, right)
    #expect(try a.tensor.worstRowError(to: y.tensor) < 0.005)
    #expect(try b.tensor.worstRowError(to: layer.evaluate(second, weights: weights)) < 0.005)
    for result in [a, b] {
        let activity = try #require(result.residency.experts)
        #expect(activity.parallelLayers == 1 && activity.commands == 2)
        #expect(activity.sharedInputBytes == bytes && activity.selections == 2 * rows)
        #expect(activity.directJoinBytes + activity.copiedJoinBytes == bytes)
        #expect(result.residency.uploadedBytes == bytes && result.residency.readbackBytes == bytes)
        #expect(result.residency.deviceLayoutBytes == 0 && result.residency.hostLayoutBytes == bytes)
        #expect(result.residency.fallbackCopyBytes == activity.copiedJoinBytes)
        #expect(result.residency.handoffs?.crossings == 1)
    }
    let another = await graph.residentRoutes(for: RequestClass("forward", shape: [1, 2]))
    #expect(!another.contains(split))
    let constrained = Resources(available: 1 << 29, thermal: 2, powerSource: hw.powerSource)
    await #expect(throws: AdmissionFailure.self) {
        try await graph.admit(request, route: split, resources: constrained)
    }
}

@Test func expertSequenceKeepsStateLocalAcrossOneRowPromptTailAndDecode() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let attention = try Attention(heads: 1, kvHeads: 1, width: 2)
    let program = try TensorProgram(
        input: "x", inputWidth: 2, steps: [
            .init("mixed", .mixture(tinyExperts()), inputs: ["x"]),
            .init("y", .attention(attention, causal: true), inputs: ["mixed", "mixed", "mixed"]),
        ], weights: tinyWeights(), output: "y")
    let schema = try #require(program.stateSchema)
    #expect(schema.cacheCount == 1)
    let model = try TensorGraph(program: program, metal: metal)
    let compiler = try StreamCompiler(
        program: program, schema: schema, maxRows: 10, budget: MemoryBudget(bytes: 1 << 20),
        metal: metal, allowANE: true, chunkLimit: 2, expertCache: model.expertCache)
    let key = RequestClass(StreamCompiler.phase, shape: [3, 2], expectedSteps: 2)
    let input = try Matrix(rows: 5, columns: 2, [1, 2, 3, 1, 2, 2, 1, 3, 2, 1])
    let reference = try await model.execute(input, route: "host").tensor
    var visited = Set<String>()
    for (id, placement) in compiler.placements {
        guard let phases = placement.experts else { continue }
        if phases.prompt.mode == .parallel && !Resources.current().permitsExploration(on: phases.hardware) {
            continue
        }
        let binding = try await compiler.bind(
            key, route: id, capacity: 5, resources: .current(), interface: .closed, checkingExperts: true)
        let result = try await binding.runReporting(input.taking(0..<3), continuation: input.taking(3..<5))
        #expect(try result.output.worstRowError(to: reference) < 0.005)
        #expect(placement.storage == .privateMetal)
        let activity = try #require(result.residency.experts)
        #expect(activity.layers == 4)
        #expect(activity.parallelLayers == (phases.changes ? 2 : phases.prompt.mode == .parallel ? 4 : 0))
        if phases.changes {
            #expect(binding.experts.count == 3)
            #expect(placement.route.stages.last == placement.route.decodeStages?.last)
        }
        visited.insert(id)
    }
    #expect(visited.contains("sequence/moe/metal"))
    if model.identity.hardware.neuralEngines > 0, metal.device.hasUnifiedMemory,
        Resources.current().permitsExploration(on: model.identity.hardware)
    {
        #expect(visited.contains("sequence/prefill-moe/ane+metal"))
        #expect(visited.contains("sequence/moe/ane+metal"))
    }
}

@Test func eligibleProducerWritesTheSharedLayoutWithoutAnExtraTranspose() async throws {
    guard let metal = try? MetalExecutor(), metal.device.hasUnifiedMemory else { return }
    let hw = HardwareProfile.current()
    guard hw.neuralEngines > 0 else { return }
    let layer = tinyExperts()
    let steps: [TensorProgram.Step] = [
        .init("p", .projection("a"), inputs: ["input"]),
        .init("y", .mixture(layer), inputs: ["p"]),
    ]
    let program = try TensorProgram(
        input: "input", inputWidth: 2, steps: steps, weights: tinyWeights(), output: "y")
    let plan = try #require(try ExpertPlan(program, mode: .parallel, metal: metal, hardware: hw))
    let order = plan.negotiate(program.expertContext(), program: program)
    #expect(order.blocks.first?.order == .channels)
    let residual = try TensorProgram(
        input: "input", inputWidth: 2, steps: steps + [.init("z", .add, inputs: ["p", "y"])],
        weights: tinyWeights(), output: "z")
    let branched = try #require(try ExpertPlan(residual, mode: .parallel, metal: metal, hardware: hw))
    let withReader = branched.negotiate(residual.expertContext(), program: residual)
    #expect(withReader.blocks.first?.order == .rows)
    let cursor = try TensorProgram(
        input: "input", inputWidth: 2,
        steps: [.init("p", .cumulativeSum(exclusive: false), inputs: ["input"]), steps[1]],
        weights: tinyWeights(), output: "y")
    let direct = SequenceLayout(program: cursor, path: .empty, splitExperts: ["y"])
    #expect(direct.output("p") == .channels)
    guard Resources.current().permitsExploration(on: hw) else { return }
    let graph = try TensorGraph(program: program, metal: metal)
    let x = try fixture(13, 2)
    let result = try await graph.execute(x, route: plan.mode.rawValue)
    let reference = try await graph.execute(x, route: graph.baseline)
    #expect(try result.tensor.worstRowError(to: reference.tensor) < 0.005)
    #expect(result.residency.deviceLayoutBytes == 0)
    #expect(result.residency.uploadedBytes == 13 * 2 * 4)
}
