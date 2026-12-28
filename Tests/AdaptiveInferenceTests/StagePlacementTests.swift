import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

/// Deterministic policy inputs only. No synthetic millisecond value here
/// is evidence for a device ranking or a distributable calibration.
private func comparison(
    _ split: [Double], same: [Double] = [Double](repeating: 6, count: 6), spent: Double = 60,
    rejected: [String: String] = [:], splitMS: Double = 0
) throws -> EncoderDecoderTrial {
    try EncoderDecoderTrial.decide(
        reference: "ref", forms: ["ref": .whole, "same": .whole, "split": .mixed],
        times: ["ref": Array(repeating: 10, count: 6), "same": same, "split": split],
        activities: [:], failures: rejected, elapsedMS: spent, splitMS: splitMS)
}

@Test func stageAdmissionRequiresBothControlsAndRepayment() throws {
    let fast = Array(repeating: 4.0, count: 6)
    let accepted = try comparison(fast)
    #expect(accepted.selected == "split")
    #expect(accepted.minimumUses == 11)
    #expect(accepted.choose(uses: 10, ready: ["split"], vetoSplit: false) == nil)
    #expect(accepted.choose(uses: 11, ready: ["same", "split"], vetoSplit: false) == "split")
    #expect(accepted.choose(uses: 16, ready: ["same"], vetoSplit: false) == "same")
    #expect(accepted.choose(uses: 16, ready: ["same", "split"], vetoSplit: true) == "same")
    #expect(try comparison([4, 7, 4, 7, 4, 4]).selected == "same")
    #expect(try comparison(Array(repeating: 5.9, count: 6)).selected == "same")
    #expect(try comparison(fast, same: [6, 6]).selected == nil)
    #expect(try comparison(fast, rejected: ["split": "invalid output"]).selected == "same")
    #expect(try comparison(fast, spent: 1e9).selected == nil)
    let extra = try comparison(fast, splitMS: 48)
    #expect(extra.minimumUses == 25)
    #expect(extra.choose(uses: 16, ready: ["same", "split"], vetoSplit: false) == "same")
    #expect(extra.choose(uses: 25, ready: ["same", "split"], vetoSplit: false) == "split")
}

@Test func speechCandidatesUseAvailableDevicesAndHonorExplicitDecoder() {
    let hardware = HardwareProfile.current()
    let menu = SpeechRoute.menu(on: hardware, decoder: nil)
    #expect(menu.routes.contains(menu.baseline))
    #expect(Set(menu.routes.map(\.id)).count == menu.routes.count)
    #expect(menu.routes.contains { $0.decoder == .cpu })
    #expect(menu.routes.contains(where: { $0.decoder == .gpu }) == (hardware.metal != nil))
    #expect(menu.routes.contains(where: { $0.decoder == .ane }) == (hardware.neuralEngines > 0))
    let ids = Set(menu.routes.map(\.id))
    for pair in menu.routes {
        #expect(ids.contains(SpeechWorkload.samePreference(pair)))
        #expect(pair.route.stages[2].backend == pair.route.stages[3].backend)
    }
    let pinned = SpeechRoute.menu(on: hardware, decoder: .gpu)
    #expect(pinned.routes == SpeechRoute.candidates(decoder: .gpu))
}

@Test func encoderDecoderPricingKeepsSourceCostSeparateFromSelfAttention() async throws {
    let g = try Attention(heads: 2, kvHeads: 2, width: 2)
    let encoder = try TensorProgram(
        input: "x", inputWidth: 4, steps: [.init("bank", .concatenate, inputs: ["x", "x"])],
        weights: [:], output: "bank")
    let decoder = try TensorProgram(
        input: "q", inputWidth: 4,
        steps: [.init("context", .attention(g, causal: true, window: 4), inputs: ["q", "q", "q"])],
        weights: [:], output: "context")
    let model = try EncoderDecoder(
        encoder: encoder, decoder: decoder, connection: .crossAttention(g, residual: true))
    let free = simulated(model.identity.hardware, free: 1 << 30)
    let first = try await model.estimatePlacement(sourceRows: 7, promptRows: 3, expectedSteps: 1, resources: free)
    let more = try await model.estimatePlacement(sourceRows: 7, promptRows: 3, expectedSteps: 8, resources: free)
    let a = try #require(first.reference.encoderDecoder)
    let b = try #require(more.reference.encoderDecoder)
    #expect(a.encoderWork == b.encoderWork)
    #expect(a.sourceBytes == 7 * 8 * 4 && a.retainedBytes == b.retainedBytes)
    #expect(a.memoryReadBytes < b.memoryReadBytes && a.connectionWork < b.connectionWork)
    #expect(first.reference.state?.kvBytes == 4 * 4 * 8)
    #expect(first.reference.state?.kvBytes == more.reference.state?.kvBytes)
    #expect(more.reference.state?.stateBytes == b.retainedBytes + 4 * 4 * 8)
    let busy = simulated(model.identity.hardware, free: 1 << 30, pressure: 2)
    let constrained = try await model.estimatePlacement(
        sourceRows: 7, promptRows: 3, expectedSteps: 8, resources: busy)
    #expect(constrained.recommendation.route == model.baseline)
    let denied = simulated(model.identity.hardware, free: b.retainedBytes)
    await #expect(throws: AdmissionFailure.self) {
        try await model.estimatePlacement(sourceRows: 7, promptRows: 3, expectedSteps: 8, resources: denied)
    }
    let key = RequestClass(EncoderDecoder.entry, shape: [7, 3], expectedSteps: 8)
    try await model.checkColdRoute(model.baseline, for: key, resources: free)
}

@Test func metalMemoryReadsBothLayoutsWithoutAnEncoderRoundTrip() throws {
    guard let metal = try? MetalExecutor() else { return }
    let kernel = try MetalCrossAttention(metal)
    let g = try Attention(heads: 4, kvHeads: 2, width: 5)
    let packed = try fixture(7, 2 * g.kvWidth, seed: 338)
    let reference = try CrossAttentionMemory(packed: packed, attention: g)
    let bytes = packed.elements.count * 4
    let budget = try MemoryBudget(bytes: bytes)
    for order in [ResidentTensor.Order.rows, .channels] {
        let x = try ResidentTensor(packed, order: order, metal: metal)
        let source = StageActivation.device(.init(value: x, copied: false), .coreMLNeuralEngine)
        var traffic = TensorResidency()
        let bank = try EncoderMemory(
            source, geometry: g, residual: true, kernel: kernel,
            reservation: budget.reserve(bytes), traffic: &traffic)
        #expect(bank.entrance.mode == .shared)
        for n in [3, 1, 1] {
            let query = try fixture(n, g.queryWidth, seed: 339)
            let result = try bank.read(query, traffic: &traffic)
            guard case .device(let output, _) = result else { throw AdaptiveError("expected device output") }
            let truth = try reference.evaluate(query).combine(query, +)
            #expect(try output.value.host().worstRowError(to: truth) < 0.005)
        }
        #expect(traffic.handoffs?.directBytes == bytes && traffic.handoffs?.crossings == 1)
        #expect(traffic.readbackBytes == 0 && traffic.deviceLayoutBytes == 0)
        #expect(traffic.uploadedBytes == 5 * g.queryWidth * 4)
    }
}

/// A real generated encoder and private Metal decoder. Opt in separately
/// from CPU policy checks. This never requires an external model or input.
@Test(.enabled(if: configuration["ADAPTIVE_PAIR_DEVICES"] == "1"))
func generatedPairThroughPublicTensorAndSessionEntrypoints() async throws {
    let metal = try MetalExecutor()
    let width = 16
    let weights = try fixture(width, width, seed: 871)
    let encoder = try TensorProgram(
        input: "features", inputWidth: width,
        steps: [.init("projection", .projection("w"), inputs: ["features"])],
        weights: ["w": weights], output: "projection")
    let causal = try Attention(heads: 2, kvHeads: 2, width: 8)
    let decoder = try TensorProgram(
        input: "row", inputWidth: width,
        steps: [.init("out", .attention(causal, causal: true), inputs: ["row", "row", "row"])],
        weights: [:], output: "out")
    let cross = try Attention(heads: 2, kvHeads: 1, width: 8)
    let source = try NDArray(fixture(7, width, seed: 872).elements, [7, width])
    let prompt = try NDArray(fixture(3, width, seed: 873).elements, [3, width])
    let token = try NDArray(fixture(1, width, seed: 874).elements, [1, width])
    for connection in [EncoderDecoder.Connection.prefix, .crossAttention(cross)] {
        let model = try EncoderDecoder(encoder: encoder, decoder: decoder, connection: connection, metal: metal)
        let query = connection == .prefix ? nil : prompt
        let request = FunctionInput.encoderDecoder(source: source, prompt: query, continuation: token)
        let prefill = FunctionInput.encoderDecoder(source: source, prompt: query)
        let key = try model.classify(request)
        let reference = try await model.bindReference(key, resources: .current())
        let truth = try await reference.run(request)
        let candidates = await model.available(for: key)
        var units: [Backend] = [.metal]
        if model.identity.hardware.neuralEngines > 0 { units.append(.coreMLNeuralEngine) }
        for unit in units {
            let pair = try #require(model.pairs.values.first { pair in
                pair.storage == .privateMetal && pair.decoder == "sequence/metal"
                    && candidates.contains(pair.route.id) && pair.route.stages.first?.backend == unit
                    && pair.encoder != "mps"
            })
            let handle = ModelHandle.encoderDecoder(try Adaptive.load(model: model, mode: .fixed(pair.route.id)))
            let output = try await handle.call(request)
            #expect(try model.equivalent(output.output, truth))
            let traffic = try #require(output.receipt.residency)
            let activity = try #require(traffic.encoderDecoder)
            #expect(activity.producer == unit && activity.consumer == .metal)
            #expect(activity.handoff == .shared || activity.handoff == .reordered || activity.handoff == .fallbackCopy)
            #expect(activity.steps == 1 && activity.stateOwner == .metal)
            if unit == .coreMLNeuralEngine {
                // A direct prefix feeds Q, K and V. Counters describe
                // consuming edges, even when they alias one allocation.
                let edges = connection == .prefix ? 3 : 1
                #expect(traffic.crossBackendBytes == edges * 7 * width * 4)
            }
            let session = try handle.encoderDecoderSession()
            let a = try await session.prefill(prefill, expectedSteps: 1)
            let b = try await session.decode(token)
            let rows = try a.values(Float.self) + b.values(Float.self)
            let collected = try NDArray(rows, [a.shape[0] + 1, width])
            #expect(try model.equivalent(["out": collected], truth))
            try await session.reset()
        }
    }
}

@Test func stageControlsExplainWhyASplitLostDespiteBeatingTheReference() throws {
    let routes = [
        Route("reference", stages: [.init("encode", on: .accelerate), .init("decode", on: .accelerate)]),
        Route("single", stages: [.init("encode", on: .metal), .init("decode", on: .metal)]),
        Route("split", stages: [.init("encode", on: .coreMLNeuralEngine), .init("decode", on: .metal)],
              pairedControl: "single"),
    ]
    let identity = try PlanIdentity(model: "stage-policy", revision: "example", routes: routes)
    let request = RequestClass("pair", shape: [4, 1], expectedSteps: 3)
    var observations = [RequestMeasurement]()
    for round in 0..<3 {
        for (id, ms, mj) in [("reference", 10.0, 10.0), ("single", 5.0, 8.0), ("split", 4.99, 4.0)] {
            observations.append(.init(
                id, request: request, round: round, sequence: "round-\(round)", ms: ms,
                mj: mj, samples: 20, correct: true))
        }
    }
    let table = try Calibration(identity: identity, observations: observations, rounds: 3, baseline: "reference")
    var policy = try Scheduler(identity: identity, baseline: "reference", calibration: table, adaptive: false)
    let resources = simulated(identity.hardware)
    let latency = try policy.choose(request, goal: .performance, resources: resources)
    #expect(latency.route == "single" && latency.graph == nil)
    #expect(latency.stageControls?["split"]?.accepted == false)
    let energy = try policy.choose(request, goal: .energy, resources: resources)
    #expect(energy.route == "split" && energy.stageControls?["split"]?.accepted == true)
    let missing = try policy.choose(request, goal: .energy, resources: resources, allowed: ["reference", "split"])
    #expect(missing.route == "reference" && missing.stageControls?["split"]?.accepted == false)
}
