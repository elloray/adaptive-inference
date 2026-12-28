import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

/// Structural comparisons and control-flow fixtures. Score units are neither
/// clock readings nor benchmarks of the executing machine.
private func coldProduct(_ width: Int, activation: Bool, generated: Bool = false) throws -> TensorGraph {
    var steps = [TensorProgram.Step("p", .projection("w"), inputs: ["input"])]
    if activation { steps.append(.init("y", .relu, inputs: ["p"])) }
    let program = try TensorProgram(
        input: "input", inputWidth: width, steps: steps, weights: ["w": fixture(width, width)],
        output: activation ? "y" : "p")
    return try TensorGraph(program: program, generateRegions: generated)
}

@Test func workHasToCoverBothPackingAndASeparateSubmission() async throws {
    let width = 1024
    let graph = try coldProduct(width, activation: true)
    let hardware = graph.identity.hardware
    let live = simulated(hardware, free: 512 << 20)
    let short = try await graph.estimatePlacement(rows: 1, resources: live)
    #expect(short.recommendation.route == graph.baseline)
    let long = try await graph.estimatePlacement(rows: 2048, resources: live)
    if graph.metal != nil && !hardware.lowPower && (hardware.metalWorkingSet ?? 0) >= 512 << 20 {
        let split = try #require(long.split)
        #expect(split.packedWeightBytes == width * width * 4)
        #expect(split.boundaryBytes == 2 * width * 2048 * 4)
        #expect(split.submissions == 1)
        #expect(long.recommendation.execution == .mixed)
        #expect(split.upperScore < 0.9 * long.whole.score)
        let count = try #require(long.minimumUsesForCheck)
        var history = ColdHistory()
        for _ in 1..<count { history.observe(route: "host", baseline: "host", ms: 1) }
        #expect(!history.coversCheck(long))
        history.observe(route: "host", baseline: "host", ms: 1)
        #expect(history.coversCheck(long))
        let margin = try #require(long.splitMargin)
        #expect(margin > 0.1)
        let pressure = simulated(hardware, free: 512 << 20, pressure: 2)
        let held = try await graph.estimatePlacement(rows: 2048, resources: pressure)
        #expect(held.recommendation.route == graph.baseline && held.split == nil)
        let limited = simulated(hardware, free: long.reference.peakBytes)
        let budget = try await graph.estimatePlacement(rows: 2048, resources: limited)
        #expect(budget.recommendation.route == graph.baseline)
    }
    let intact = try coldProduct(16, activation: false)
    let pure = try await intact.estimatePlacement(rows: 8, resources: live)
    #expect(pure.split == nil && pure.recommendation.execution == .whole)
    await #expect(throws: AdaptiveError.self) {
        try await graph.estimatePlacement(rows: 2, expectedUses: 0, resources: live)
    }
}

@Test func repeatedHostFacingProductsAreNotResidentSubgraphs() async throws {
    let program = try TensorProgram(
        input: "input", inputWidth: 8, steps: [
            .init("a", .projection("w"), inputs: ["input"]),
            .init("b", .projection("w"), inputs: ["a"]),
            .init("out", .relu, inputs: ["b"]),
        ], weights: ["w": fixture(8, 8)], output: "out")
    let graph = try TensorGraph(program: program, generateRegions: false)
    let hardware = graph.identity.hardware
    guard graph.metal != nil, !hardware.lowPower else { return }
    let table = try ColdCosts(graph, request: RequestClass("forward", shape: [4, 8]))
    let allowed = [graph.baseline, "mps"]
    let ignored = Set(graph.identity.routes.map(\.id)).subtracting(allowed)
    let prices = try table.rank(
        resources: simulated(hardware, free: 256 << 20), resident: graph.resident, expectedUses: 20,
        excluding: ignored)
    let split = try #require(prices.split)
    #expect(split.submissions == 2)
    #expect(split.boundaryBytes == 4 * 4 * 8 * 4)
    #expect(split.packedWeightBytes == 2 * 8 * 8 * 4)
    #expect(prices.recommendation.route == graph.baseline)
}

@Test func openWithoutAPlanKeepsEstimatesOutOfMeasurements() async throws {
    let model = try EditableModel(program: coldProduct(8, activation: true).program)
    let file = ModelHandle.editable(try Adaptive.load(model: model, goal: .energy))
    let inputs = try ["input": NDArray(fixture(4, 8).elements, [4, 8])]
    let result = try await file.call(inputs)
    let decision = result.receipt.decision
    let estimate = try #require(decision.coldStart)
    #expect(estimate.expectedUses == 1 && decision.route == model.baseline)
    #expect(!decision.calibrated && decision.estimatedMS == nil && decision.estimatedMJ == nil)
    #expect(decision.measuredGoal == nil && decision.graph == nil)
    #expect(decision.requested == .energy && decision.objective == .performance)
    let saved = try JSONDecoder().decode(Decision.self, from: Evidence.data(decision))
    #expect(saved.coldStart?.recommendation.route == estimate.recommendation.route)
    let frozen = ModelHandle.editable(try Adaptive.load(model: model, mode: .frozen))
    let staticResult = try await frozen.call(inputs)
    #expect(staticResult.receipt.decision.coldStart == nil)
    let measured = (0..<3).map {
        RequestMeasurement(
            model.baseline, request: result.receipt.request, round: $0, sequence: "round-\($0)",
            ms: 1, mj: nil, samples: 0, correct: true)
    }
    let plan = try Calibration(identity: model.identity, observations: measured, rounds: 3, baseline: model.baseline)
    let planned = ModelHandle.editable(try Adaptive.load(model: model, calibration: plan))
    let matched = try await planned.call(inputs)
    #expect(matched.receipt.decision.coldStart == nil)
    let missed = try await planned.call(["input": NDArray(fixture(2, 8).elements, [2, 8])])
    #expect(missed.receipt.decision.coldStart == nil && missed.receipt.decision.measuredGoal == nil)
}

@Test func syntheticGateNeverNeedsTheRequestOrAnOutOfRangeIndex() async throws {
    let table = try fixture(3, 3)
    let program = try TensorProgram(
        inputs: [.init("idx", indices: .int64), .init("f", width: 3)],
        steps: [
            .init("v", .gather("table"), inputs: ["idx"]),
            .init("y", .add, inputs: ["v", "f"]),
        ], weights: ["table": table], output: "y")
    let a = try program.probe(rows: 5, pass: 0)
    let b = try program.probe(rows: 5, pass: 1)
    #expect(a != b)
    // Signed Gather accepts [-rows, rows). Both endpoints must be probed,
    // and a negative index must select the correct row from the end.
    #expect(a.elements.first == -3 && b.elements.first == 2)
    let lookup = try TensorGraph(program: program, generateRegions: false)
    for probe in [a, b] {
        let result = try await lookup.execute(probe, route: lookup.baseline)
        for i in 0..<5 {
            let raw = try #require(Int(exactly: probe.elements[i * 4]))
            let index = raw < 0 ? table.rows + raw : raw
            try #require(index >= 0 && index < table.rows)
            for column in 0..<3 {
                let expected = table.elements[index * 3 + column] + probe.elements[i * 4 + 1 + column]
                #expect(result.tensor.elements[i * 3 + column] == expected)
            }
        }
    }
    let graph = try coldProduct(32, activation: true)
    if graph.metal != nil {
        try await graph.checkColdRoute("mps", for: RequestClass("forward", shape: [8, 32]), resources: .current())
    }
}

@Test func observedRegressionVetoesTheCheckedRoute() {
    var history = ColdHistory()
    for ms in [5.0, 6, 5] { history.observe(route: "a", baseline: "a", ms: ms) }
    history.admit("b")
    for ms in [3.0, 4, 6] { history.observe(route: "b", baseline: "a", ms: ms) }
    #expect(history.admitted == "b")
    history.observe(route: "b", baseline: "a", ms: 8)
    #expect(history.admitted == nil && history.declined == .regressed)
}

@Test func disconnectedRegionsChargeOnlyMissingSpecializations() throws {
    let model = try TensorProgram(
        input: "x", inputWidth: 4, steps: [
            .init("p", .projection("w"), inputs: ["x"]),
            .init("host", .function(.softsign), inputs: ["p"]),
            .init("q", .projection("w"), inputs: ["host"]),
        ], weights: ["w": fixture(4, 4)], output: "q")
    let paths = model.generatedPaths(gpu: true, ane: false, limit: 12)
    let pair = try #require(paths.first { $0.blocks.count == 2 })
    #expect(pair.blocks[0].region.output == "p" && pair.blocks[1].region.input == "host")
    let graph = try TensorGraph(program: model)
    let hardware = graph.identity.hardware
    guard graph.metal != nil, !hardware.lowPower else { return }
    let key = RequestClass("forward", shape: [4, 4])
    let costs = try ColdCosts(graph, request: key)
    let ignored = Set(graph.identity.routes.map(\.id)).subtracting([graph.baseline, pair.id])
    func forecast(_ resident: Set<String>) throws -> ColdStartEstimate.Candidate {
        let prices = try costs.rank(
            resources: simulated(hardware, free: 512 << 20), resident: graph.resident,
            expectedUses: 3, excluding: ignored, residentBlocks: resident)
        return try #require(prices.split)
    }
    let cold = try forecast([])
    let partial = try forecast([pair.blocks[0].id])
    let warm = try forecast(Set(pair.blocks.map(\.id)))
    #expect(cold.setup > 0 && cold.setup == 2 * partial.setup && warm.setup == 0)
    #expect(cold.score > partial.score && partial.score > warm.score)
    #expect(cold.boundaryBytes == 4 * 4 * 4 * 4)
    #expect(cold.packedWeightBytes == 0 && cold.submissions == 2)
}

@Test func disabledPreparationAndFixedRoutesBypassColdChecks() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let bytes = ONNXWire.model([ONNXWire.node("Relu", ["X"], "Y")])
    let file = dir.appending(path: "basic.onnx")
    try bytes.write(to: file)
    let inputs = try ["X": NDArray([Float(-1), 2], [1, 2])]
    for options in [
        LoadOptions(plans: PlanDirectory(dir), learning: .disabled),
        LoadOptions(plans: PlanDirectory(dir), mode: .fixed("host")),
    ] {
        let handle = try await Adaptive.load(model: file, options: options)
        let result = try await handle.call(inputs)
        #expect(result.receipt.decision.coldStatus == nil)
        #expect(result.receipt.decision.route == "host")
        let manual = try await handle.estimatePlacement(rows: 1)
        #expect(manual.reference.route == "host")
    }
}
