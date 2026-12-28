import Foundation
import Testing
@testable import AdaptiveInference

/// Deterministic policy fixtures only. No observation here is a benchmark.
private func expertTrial(
    gpu: [Double] = [6, 6, 6, 6, 6, 6], split: [Double] = [4, 4, 4, 4, 4, 4],
    failures: [String: String] = [:]
) throws -> ExpertTrial {
    try ExpertTrial.decide(
        reference: "ref", gpu: "device", parallel: "both",
        samples: ["ref": [10, 10, 10, 10, 10, 10], "device": gpu, "both": split],
        failures: failures, elapsedMS: 200, parallelMS: 150)
}

@Test func expertAmortizationHonorsTheIncrementalCostOverGPU() throws {
    let study = try expertTrial()
    #expect(study.selected == "both")
    #expect(study.minimumUses == 76 && study.gpuMinimumUses == 51)
    let ready: Set<String> = ["ref", "device", "both"]
    #expect(study.route(uses: 50, ready: ready, vetoParallel: false) == nil)
    #expect(study.route(uses: 51, ready: ready, vetoParallel: false) == "device")
    #expect(study.route(uses: 76, ready: ready, vetoParallel: false) == "both")
    #expect(study.route(uses: 76, ready: ["device"], vetoParallel: false) == "device")
    #expect(study.route(uses: 76, ready: ready, vetoParallel: true) == "device")
    #expect(study.route(uses: 76, ready: [], vetoParallel: false) == nil)
    let copy = try JSONDecoder().decode(ExpertTrial.self, from: Evidence.data(study))
    #expect(copy.samplesMS == study.samplesMS && copy.selected == study.selected)
}

@Test func expertChecksRejectFailureNoiseAndMissingControls() throws {
    #expect(try expertTrial(split: [4, 7, 4, 7, 4, 7]).selected == "device")
    #expect(try expertTrial(split: [5.9, 5.9, 5.9, 5.9, 5.9, 5.9]).selected == "device")
    #expect(try expertTrial(split: [2, 2, 2, 2, 2]).selected == "device")
    #expect(try expertTrial(failures: ["both": "bad value"]).selected == "device")
    #expect(try expertTrial(failures: ["device": "unavailable"]).selected == nil)
    #expect(try expertTrial(gpu: [4, 4, 4]).selected == nil)
    #expect(try expertTrial(gpu: [6, 6, 6, .infinity, 6, 6]).selected == nil)
    let slow = try expertTrial(gpu: [12, 12, 12, 12, 12, 12], split: [11, 11, 11, 11, 11, 11])
    #expect(slow.selected == nil)
}

@Test func expertRegressionsCompareAgainstTheGPUAsWellAsHost() {
    var history = ColdHistory()
    for _ in 0..<3 { history.observe(route: "host", baseline: "host", ms: 10) }
    history.admit("both")
    for _ in 0..<2 {
        history.observe(route: "both", baseline: "host", ms: 6.1, controlRatio: 0.6)
    }
    #expect(history.admitted == "both")
    history.observe(route: "both", baseline: "host", ms: 6.1, controlRatio: 0.6)
    #expect(history.declined == .regressed)
}

@Test func matchedExpertSchedulesRequireTheirOwnControlEvenWithACommonHostPrefix() throws {
    let prefix = Route.Stage("a", on: .accelerate)
    let routes = [
        Route("base", stages: [prefix, .init("b", on: .accelerate)]),
        Route("single", stages: [prefix, .init("b", on: .metal)]),
        Route("pair", stages: [prefix, .init("b", on: .metal, parallelBackend: .coreMLNeuralEngine)],
              pairedControl: "single"),
    ]
    let id = try PlanIdentity(model: "expert", revision: "example", routes: routes)
    let forms: [String: GraphExecution] = ["base": .whole, "single": .mixed, "pair": .mixed]
    let live = simulated(id.hardware)
    func choose(
        _ goal: Goal, includeGPU: Bool = true, energy: Bool = true, allowGPU: Bool = true
    ) throws -> Decision {
        var items = records("base", [10, 10, 10], [10, 10, 10])
        if includeGPU { items += records("single", [4, 4, 4], [8, 8, 8]) }
        items += records("pair", [3.99, 3.99, 3.99], energy ? [3, 3, 3] : nil)
        let plan = try Calibration(identity: id, observations: items, rounds: 3, baseline: "base")
        var scheduler = try Scheduler(
            identity: id, baseline: "base", calibration: plan, graphExecutions: forms)
        return try scheduler.choose(
            forward, goal: goal, resources: live, allowed: allowGPU ? nil : ["base", "pair"])
    }
    let latency = try choose(.performance), energy = try choose(.energy)
    #expect(latency.route == "single")
    #expect(latency.graph?.parallelControls?["pair"]?.accepted == false)
    #expect(energy.route == "pair")
    #expect(energy.graph?.parallelControls?["pair"]?.accepted == true)
    #expect(try choose(.performance, includeGPU: false).route == "base")
    #expect(try choose(.energy, allowGPU: false).route == "base")
    let fallback = try choose(.energy, energy: false)
    #expect(fallback.objective == .performance && fallback.route == "single")
    #expect(throws: AdaptiveError.self) {
        try PlanIdentity(model: "expert", revision: "example", routes: [routes[0], routes[2]])
    }
}

@Test func tinyExpertsNeverTriggerAnExpensiveComparison() async throws {
    let layer = MixtureOfExperts(
        router: "w", topK: 1, routed: [.init(linear: "w"), .init(linear: "w")],
        shared: [.init(linear: "w")])
    let graph = try TensorGraph(
        inputWidth: 2, steps: [.init("y", .mixture(layer), inputs: ["input"])],
        weights: ["w": fixture(2, 2)], metal: try? MetalExecutor())
    let live = simulated(graph.identity.hardware, free: 1 << 29)
    let cost = try await graph.estimatePlacement(rows: 1, expectedUses: 4096, resources: live)
    #expect(cost.recommendation.route == graph.baseline)
    #expect(ExpertOffer(cost, available: live.available) == nil)
    for option in cost.expertCandidates ?? [] {
        let detail = try #require(option.experts)
        #expect(detail.layers == 1 && detail.routedWork > 0 && detail.sharedWork > 0)
        if detail.parallelLayers == 1 {
            #expect(detail.combinedWork < detail.routedWork + detail.sharedWork)
            #expect(detail.sharedInputBytes == 8 && detail.joinBytes == 8)
            #expect(option.submissions == 3 && option.directHandoffBytes == 8)
        } else {
            #expect(detail.combinedWork == detail.routedWork + detail.sharedWork)
            #expect(option.submissions == 2)
        }
    }
    let engine = try Engine(graph, goal: .energy, resources: { live })
    for _ in 0..<6 {
        let receipt = try await engine.run(fixture(1, 2)).receipt
        #expect(receipt.decision.route == graph.baseline)
        #expect(receipt.decision.expertTrial == nil && receipt.decision.estimatedMJ == nil)
    }
}
