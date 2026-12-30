import Foundation
import Metal
import Testing
@testable import AdaptiveInference

private func detMatrix(_ rows: Int, _ cols: Int, seed: UInt64, scale: Float = 0.25) throws -> Matrix {
    var state = seed &* 6364136223846793005 &+ 1442695040888963407
    var values = [Float]()
    values.reserveCapacity(rows * cols)
    for _ in 0..<(rows * cols) {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        let unit = Float(Int64(bitPattern: (state >> 40)) - (1 << 23)) / Float(1 << 23)
        values.append(unit * scale)
    }
    return try Matrix(rows: rows, columns: cols, values)
}

private func expectedExpertBytes(
    _ layer: MixtureOfExperts, weights: [String: Matrix], ids: Set<Int>
) -> Int {
    let input = weights[layer.router]!.columns
    var elements = 0
    for id in ids {
        let e = layer.routed[id]
        let up = weights[e.up]!
        if let down = e.down {
            let out = weights[down]!.rows
            elements += up.rows * input + out * up.rows
            if e.gate != nil { elements += up.rows * input }
        } else {
            elements += up.rows * input
        }
    }
    return elements * MemoryLayout<Float>.stride
}

@Test func groupedMoEFP32ParityHeterogeneousAndChannelOrder() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let hw = HardwareProfile.current()
    let d = 16
    let layer = MixtureOfExperts(
        router: "r", topK: 2,
        routed: [
            .init(up: "u0", gate: "g0", down: "d0", activation: .silu),      // hidden 24
            .init(up: "u1", down: "d1", activation: .geluTanh),               // hidden 12
            .init(up: "u2", gate: "g2", down: "d2", activation: .relu),       // hidden 10
            .init(linear: "lin3"),                                            // linear (hidden 0)
            .init(up: "u0", gate: "g0", down: "d0", activation: .silu),       // tied weights
        ],
        shared: [.init(up: "su", gate: "sg", down: "sd")],
        sharedGate: "sgate")

    let weights: [String: Matrix] = try [
        "r": detMatrix(5, d, seed: 1, scale: 0.6),
        "u0": detMatrix(24, d, seed: 2),
        "g0": detMatrix(24, d, seed: 3),
        "d0": detMatrix(d, 24, seed: 4),
        "u1": detMatrix(12, d, seed: 5),
        "d1": detMatrix(d, 12, seed: 6),
        "u2": detMatrix(10, d, seed: 7),
        "g2": detMatrix(10, d, seed: 8),
        "d2": detMatrix(d, 10, seed: 9),
        "lin3": detMatrix(d, d, seed: 10),
        "su": detMatrix(16, d, seed: 11),
        "sg": detMatrix(16, d, seed: 12),
        "sd": detMatrix(d, 16, seed: 13),
        "sgate": detMatrix(1, d, seed: 14),
    ]

    let program = try TensorProgram(
        input: "x", inputWidth: d, steps: [.init("y", .mixture(layer), inputs: ["x"])],
        weights: weights, output: "y")
    let plan = try #require(try ExpertPlan(program, mode: .gpu, metal: metal, hardware: hw))
    let metalLayer = try MetalExperts(layer: plan.layers[0], weights: weights, metal: metal)

    // Verify sparse-only branch across edge row counts and both orders.
    let sparseLayer = MixtureOfExperts(router: "r", topK: 2, routed: layer.routed)
    let sparseProgram = try TensorProgram(
        input: "x", inputWidth: d, steps: [.init("y", .mixture(sparseLayer), inputs: ["x"])],
        weights: weights, output: "y")
    let sparsePlan = try #require(try ExpertPlan(sparseProgram, mode: .gpu, metal: metal, hardware: hw))
    let sparseMetal = try MetalExperts(layer: sparsePlan.layers[0], weights: weights, metal: metal)

    for rows in [1, 2, 7, 8, 16, 19] {
        let x = try detMatrix(rows, d, seed: UInt64(100 + rows), scale: 0.8)
        let choices = try sparseLayer.selections(x, router: weights["r"]!)
        let uniqueSet = Set(choices.flatMap { $0.map(\.id) })
        let expBytes = expectedExpertBytes(sparseLayer, weights: weights, ids: uniqueSet)
        let cpuRef = try sparseLayer.evaluate(x, weights: weights)

        for order in [ResidentTensor.Order.rows, ResidentTensor.Order.channels] {
            let xRes = try ResidentTensor(x, order: order, metal: metal)
            let workUn = try sparseMetal.encode(xRes, dense: nil, metal: metal, strategy: .unclustered)
            workUn.command.commit()
            try workUn.wait()
            try workUn.verify(choices)
            let tUn = workUn.telemetry()
            let yUn = try workUn.result.host()

            let workCl = try sparseMetal.encode(xRes, dense: nil, metal: metal, strategy: .clustered)
            workCl.command.commit()
            try workCl.wait()
            try workCl.verify(choices)
            let tCl = workCl.telemetry()
            let yCl = try workCl.result.host()

            #expect(tUn.uniqueExperts == uniqueSet.count)
            #expect(tCl.uniqueExperts == uniqueSet.count)
            #expect(tUn.logicalRoutedWeightBytes == expBytes)
            #expect(tCl.logicalRoutedWeightBytes == expBytes)
            #expect(try yUn.worstRowError(to: cpuRef) < 1e-5)
            #expect(try yCl.worstRowError(to: cpuRef) < 1e-5)
            #expect(try yCl.worstRowError(to: yUn) < 1e-6)
        }
    }

    // Verify full TensorGraph execution reports uniqueExperts & logicalRoutedWeightBytes.
    let graph = try TensorGraph(program: program, metal: metal)
    let x19 = try detMatrix(19, d, seed: 999, scale: 0.7)
    let refFull = try await graph.execute(x19, route: "host")
    let gpuFull = try await graph.execute(x19, route: ExpertPlan.Mode.gpu.rawValue)
    let activity = try #require(gpuFull.residency.experts)
    let choices19 = try layer.selections(x19, router: weights["r"]!)
    let unique19 = Set(choices19.flatMap { $0.map(\.id) })
    #expect(activity.selections == 19 * 2)
    #expect(activity.uniqueExperts == unique19.count)
    #expect(activity.logicalRoutedWeightBytes == expectedExpertBytes(layer, weights: weights, ids: unique19))
    #expect(activity.commands == 1)
    #expect(try gpuFull.tensor.worstRowError(to: refFull.tensor) < 1e-4)

    // Keep unused local alive-check meaningful.
    _ = metalLayer
}

@Test func groupedMoEFP32HighCoactivationMultiTileAndDisjoint() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let hw = HardwareProfile.current()
    let d = 16
    let eCount = 16
    let topK = 2
    // Bias router strongly toward experts 0 and 1 so ALL 19 tokens pick {0, 1} (m = 19 > 8!).
    var rVals = [Float](repeating: 0, count: eCount * d)
    rVals[0 * d + 0] = 5.0
    rVals[1 * d + 0] = 4.0
    var weights = [String: Matrix]()
    weights["r"] = try Matrix(rows: eCount, columns: d, rVals)
    var routed = [MixtureOfExperts.Expert]()
    for i in 0..<eCount {
        weights["u\(i)"] = try detMatrix(20, d, seed: UInt64(200 + i * 3))
        weights["g\(i)"] = try detMatrix(20, d, seed: UInt64(201 + i * 3))
        weights["d\(i)"] = try detMatrix(d, 20, seed: UInt64(202 + i * 3))
        routed.append(.init(up: "u\(i)", gate: "g\(i)", down: "d\(i)", activation: .silu))
    }
    let layer = MixtureOfExperts(router: "r", topK: topK, routed: routed)
    let program = try TensorProgram(
        input: "x", inputWidth: d, steps: [.init("y", .mixture(layer), inputs: ["x"])],
        weights: weights, output: "y")
    let plan = try #require(try ExpertPlan(program, mode: .gpu, metal: metal, hardware: hw))
    let metalLayer = try MetalExperts(layer: plan.layers[0], weights: weights, metal: metal)

    // Case 1: 100% coactivation (all 19 rows have x[0] > 0 -> experts 0, 1; m = 19 -> 3 tiles of 8, 8, 3).
    var xCoact = try detMatrix(19, d, seed: 300, scale: 0.3)
    var elems = xCoact.elements
    for r in 0..<19 { elems[r * d] = 1.0 }
    xCoact = try Matrix(rows: 19, columns: d, elems)
    let xRes = try ResidentTensor(xCoact, order: .rows, metal: metal)
    let un = try metalLayer.encode(xRes, dense: nil, metal: metal, strategy: .unclustered)
    un.command.commit()
    try un.wait()
    let cl = try metalLayer.encode(xRes, dense: nil, metal: metal, strategy: .clustered)
    cl.command.commit()
    try cl.wait()
    #expect(cl.telemetry().uniqueExperts == 2)
    #expect(un.telemetry().uniqueExperts == 2)
    let expected2 = expectedExpertBytes(layer, weights: weights, ids: [0, 1])
    #expect(cl.telemetry().logicalRoutedWeightBytes == expected2)
    #expect(try cl.result.host().worstRowError(to: un.result.host()) < 1e-6)
    #expect(try cl.result.host().worstRowError(to: layer.evaluate(xCoact, weights: weights)) < 1e-5)

    // Case 2: Completely disjoint (one-hot inputs picking distinct experts, m = 1 each).
    var disjRouter = [Float](repeating: 0, count: eCount * d)
    for i in 0..<eCount { disjRouter[i * d + i] = 10.0 }
    weights["r"] = try Matrix(rows: eCount, columns: d, disjRouter)
    let disjProgram = try TensorProgram(
        input: "x", inputWidth: d, steps: [.init("y", .mixture(layer), inputs: ["x"])],
        weights: weights, output: "y")
    let disjPlan = try #require(try ExpertPlan(disjProgram, mode: .gpu, metal: metal, hardware: hw))
    let disjMetal = try MetalExperts(layer: disjPlan.layers[0], weights: weights, metal: metal)
    var disjX = [Float](repeating: 0, count: 8 * d)
    for r in 0..<8 {
        disjX[r * d + (r * 2)] = 1.0
        disjX[r * d + (r * 2 + 1)] = 0.9
    }
    let xDisj = try Matrix(rows: 8, columns: d, disjX)
    let xDisjRes = try ResidentTensor(xDisj, order: .rows, metal: metal)
    let dUn = try disjMetal.encode(xDisjRes, dense: nil, metal: metal, strategy: .unclustered)
    dUn.command.commit()
    try dUn.wait()
    let dCl = try disjMetal.encode(xDisjRes, dense: nil, metal: metal, strategy: .clustered)
    dCl.command.commit()
    try dCl.wait()
    #expect(dCl.telemetry().uniqueExperts == 16)
    #expect(try dCl.result.host().worstRowError(to: dUn.result.host()) < 1e-6)
}

@Test func groupedMoEQ4ParityAndMemoryStability() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let d = 128
    let h = 128
    let eCount = 16
    let topK = 4

    let router = try detMatrix(eCount, d, seed: 500, scale: 0.4)
    var qExperts = [(up: Matrix, gate: Matrix, down: Matrix)]()
    var fpWeights: [String: Matrix] = ["r": router]
    var routed = [MixtureOfExperts.Expert]()
    for i in 0..<eCount {
        let up = try detMatrix(h, d, seed: UInt64(600 + i * 3), scale: 0.15)
        let gate = try detMatrix(h, d, seed: UInt64(601 + i * 3), scale: 0.15)
        let down = try detMatrix(d, h, seed: UInt64(602 + i * 3), scale: 0.15)
        qExperts.append((up: up, gate: gate, down: down))
        fpWeights["u\(i)"] = up
        fpWeights["g\(i)"] = gate
        fpWeights["d\(i)"] = down
        routed.append(.init(up: "u\(i)", gate: "g\(i)", down: "d\(i)", activation: .silu))
    }
    let layer = MixtureOfExperts(router: "r", topK: topK, routed: routed)
    let qMetal = try QuantizedMetalExperts(router: router, experts: qExperts, topK: topK, groupSize: 64, metal: metal)

    for rows in [1, 4, 8, 16, 19] {
        let x = try detMatrix(rows, d, seed: UInt64(800 + rows), scale: 0.5)
        let choices = try layer.selections(x, router: router)
        let expectedUnique = Set(choices.flatMap { $0.map(\.id) }).count
        let expectedIDs = choices.flatMap { $0.map { UInt32($0.id) } }

        let rUn = try qMetal.run(x, metal: metal, strategy: .unclustered, includeIDsForCheck: true)
        let rCl = try qMetal.run(x, metal: metal, strategy: .clustered, includeIDsForCheck: true)

        #expect(rUn.idsForCheck == expectedIDs)
        #expect(rCl.idsForCheck == expectedIDs)
        #expect(rUn.uniqueExperts == expectedUnique)
        #expect(rCl.uniqueExperts == expectedUnique)
        #expect(rUn.selections == rows * topK)
        #expect(rCl.selections == rows * topK)
        #expect(rUn.logicalRoutedWeightBytes == expectedUnique * qMetal.bytesPerExpert)
        #expect(rCl.logicalRoutedWeightBytes == expectedUnique * qMetal.bytesPerExpert)
        #expect(try rCl.output.worstRowError(to: rUn.output) < 1e-5)

        // Check normal Q4 quantization error against FP32 CPU reference.
        let fpRef = try layer.evaluate(x, weights: fpWeights)
        #expect(try rCl.output.worstRowError(to: fpRef) < 0.25)
    }

    // Memory stability: 64 repeated invocations inside autoreleasepool must not leak Metal buffers.
    let program = try TensorProgram(
        input: "x", inputWidth: d, steps: [.init("y", .mixture(layer), inputs: ["x"])],
        weights: fpWeights, output: "y")
    let plan = try #require(try ExpertPlan(program, mode: .gpu, metal: metal, hardware: HardwareProfile.current()))
    let fpMetal = try MetalExperts(layer: plan.layers[0], weights: fpWeights, metal: metal)
    let xWarm = try detMatrix(8, d, seed: 950, scale: 0.5)
    let xWarmRes = try ResidentTensor(xWarm, order: .rows, metal: metal)

    // Warmup both paths once.
    _ = try autoreleasepool {
        let w = try fpMetal.encode(xWarmRes, dense: nil, metal: metal, strategy: .clustered)
        w.command.commit()
        try w.wait()
        return try qMetal.run(xWarm, metal: metal, strategy: .clustered)
    }
    let baselineBytes = metal.device.currentAllocatedSize
    for _ in 0..<64 {
        try autoreleasepool {
            let w = try fpMetal.encode(xWarmRes, dense: nil, metal: metal, strategy: .clustered)
            w.command.commit()
            try w.wait()
            _ = try qMetal.run(xWarm, metal: metal, strategy: .clustered)
        }
    }
    let afterBytes = metal.device.currentAllocatedSize
    let growth = afterBytes > baselineBytes ? afterBytes - baselineBytes : 0
    #expect(growth <= 4 * 1024 * 1024)
}

@Test func groupedMoECoactivationSmokeReport() async throws {
    guard let metal = try? MetalExecutor() else { return }
    let d = 128, h = 128, eCount = 16, topK = 4, rows = 8

    // Craft orthogonal one-hot-ish router rows so we can dial exact coactivation regimes.
    var rVals = [Float](repeating: 0, count: eCount * d)
    for e in 0..<eCount { rVals[e * d + e] = 10.0 }
    let router = try Matrix(rows: eCount, columns: d, rVals)

    var qExperts = [(up: Matrix, gate: Matrix, down: Matrix)]()
    var fpWeights: [String: Matrix] = ["r": router]
    var routed = [MixtureOfExperts.Expert]()
    for i in 0..<eCount {
        let up = try detMatrix(h, d, seed: UInt64(1000 + i * 3), scale: 0.15)
        let gate = try detMatrix(h, d, seed: UInt64(1001 + i * 3), scale: 0.15)
        let down = try detMatrix(d, h, seed: UInt64(1002 + i * 3), scale: 0.15)
        qExperts.append((up: up, gate: gate, down: down))
        fpWeights["u\(i)"] = up
        fpWeights["g\(i)"] = gate
        fpWeights["d\(i)"] = down
        routed.append(.init(up: "u\(i)", gate: "g\(i)", down: "d\(i)", activation: .silu))
    }
    let qMetal = try QuantizedMetalExperts(router: router, experts: qExperts, topK: topK, groupSize: 64, metal: metal)

    func makeRegimeInput(activePool: [Int], shiftPerToken: Int) throws -> Matrix {
        var vals = [Float](repeating: 0, count: rows * d)
        for r in 0..<rows {
            for j in 0..<topK {
                let e = activePool[(r * shiftPerToken + j) % activePool.count]
                vals[r * d + e] = 1.0 - Float(j) * 0.01
            }
        }
        return try Matrix(rows: rows, columns: d, vals)
    }

    // Low (~16 unique), Mid (~8 unique), High (~5 unique) for W=8, N=16, K=4.
    let regimes: [(String, Matrix, Int)] = try [
        ("Low-Coact (pool=16, shift=2)", makeRegimeInput(activePool: Array(0..<16), shiftPerToken: 2), 16),
        ("Mid-Coact (pool=8, shift=1)", makeRegimeInput(activePool: Array(0..<8), shiftPerToken: 1), 8),
        ("High-Coact (pool=5, shift=1)", makeRegimeInput(activePool: Array(0..<5), shiftPerToken: 1), 5),
    ]
    var prevUnique = Int.max
    for (label, x, expectedUnique) in regimes {
        let rUn = try qMetal.run(x, metal: metal, strategy: .unclustered)
        let rCl = try qMetal.run(x, metal: metal, strategy: .clustered)
        let err = try rCl.output.worstRowError(to: rUn.output)
        let uncachedReadBytes = rCl.selections * qMetal.bytesPerExpert
        let ratio = Double(uncachedReadBytes) / Double(max(1, rCl.logicalRoutedWeightBytes))
        let padded = label.padding(toLength: 28, withPad: " ", startingAt: 0)
        print(
            String(
                format: "[SMOKE] %@ | W=%d K=%d | unique=%2d/%d | sel=%2d | Q4 logic=%.3f MB vs slot=%.3f MB (%.2fx) | err=%.2e | alloc=%.2f MB",
                padded, rows, topK, rCl.uniqueExperts, eCount, rCl.selections,
                Double(rCl.logicalRoutedWeightBytes) / 1e6,
                Double(uncachedReadBytes) / 1e6,
                ratio, err,
                Double(metal.device.currentAllocatedSize) / (1024 * 1024)))
        #expect(rCl.uniqueExperts == expectedUnique)
        #expect(rCl.uniqueExperts <= prevUnique)
        #expect(err < 1e-5)
        prevUnique = rCl.uniqueExperts
    }
    _ = fpWeights
    _ = routed
}

