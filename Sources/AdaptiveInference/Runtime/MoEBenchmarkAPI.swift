import Foundation
import Metal

/// Experimental benchmark harness helpers (isolated `/tmp` research branch only)
/// exposing paired unclustered-vs-clustered FP32 and Q4 MoE measurements to `MoEBench`.
public enum MoEKernelBenchmark {
    public struct Sample: Sendable {
        public let regime: String
        public let precision: String
        public let windowSize: Int
        public let uniqueExperts: Int
        public let selections: Int
        public let logicalWeightMB: Double
        public let slotWeightMB: Double
        public let unclusteredWallMS: Double
        public let clusteredWallMS: Double
        public let unclusteredGPUMS: Double
        public let clusteredGPUMS: Double
        public let speedupWall: Double
        public let speedupGPU: Double
        public let effectiveGBsClustered: Double
        public let worstRowError: Double
        public let allocMB: Double
    }

    private static func detMatrix(_ rows: Int, _ cols: Int, seed: UInt64, scale: Float) throws -> Matrix {
        var state = seed &* 6364136223846793005 &+ 1442695040888963407
        var vals = [Float](repeating: 0, count: rows * cols)
        for i in 0..<vals.count {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Float(Int64(bitPattern: (state >> 40)) - (1 << 23)) / Float(1 << 23)
            vals[i] = u * scale
        }
        return try Matrix(rows: rows, columns: cols, vals)
    }

    private static func makeInput(rows: Int, width: Int, pool: [Int], shift: Int) throws -> Matrix {
        var vals = [Float](repeating: 0, count: rows * width)
        for r in 0..<rows {
            for j in 0..<4 {
                let e = pool[(r * shift + j) % pool.count]
                vals[r * width + e] = 1.0 - Float(j) * 0.01
            }
        }
        return try Matrix(rows: rows, columns: width, vals)
    }

    private static func med(_ xs: [Double]) -> Double {
        let s = xs.sorted()
        guard !s.isEmpty else { return 0 }
        let m = s.count / 2
        return s.count.isMultiple(of: 2) ? (s[m - 1] + s[m]) * 0.5 : s[m]
    }

    public static func runSuite(
        modelWidth: Int,
        expertHidden: Int,
        expertCount: Int,
        topK: Int,
        windows: [Int],
        rounds: Int,
        warmup: Int,
        precision: String,
        powerLogURL: URL?
    ) async throws -> (samples: [Sample], coldSetupMS: Double, powerNote: String) {
        let metal = try MetalExecutor()
        let hw = HardwareProfile.current()
        let setupStart = ContinuousClock.now

        // Orthogonal router so Low / Mid / High coactivation regimes are exact and reproducible.
        var rVals = [Float](repeating: 0, count: expertCount * modelWidth)
        for e in 0..<expertCount { rVals[e * modelWidth + e] = 10.0 }
        let router = try Matrix(rows: expertCount, columns: modelWidth, rVals)

        let weightScale: Float = 0.12 / sqrtf(Float(max(1, modelWidth / 64)))
        var fpWeights: [String: Matrix] = ["r": router]
        var routed = [MixtureOfExperts.Expert]()
        var qExperts = [(up: Matrix, gate: Matrix, down: Matrix)]()
        for i in 0..<expertCount {
            let up = try detMatrix(expertHidden, modelWidth, seed: UInt64(2000 + i * 3), scale: weightScale)
            let gate = try detMatrix(expertHidden, modelWidth, seed: UInt64(2001 + i * 3), scale: weightScale)
            let down = try detMatrix(modelWidth, expertHidden, seed: UInt64(2002 + i * 3), scale: weightScale)
            fpWeights["u\(i)"] = up
            fpWeights["g\(i)"] = gate
            fpWeights["d\(i)"] = down
            routed.append(.init(up: "u\(i)", gate: "g\(i)", down: "d\(i)", activation: .silu))
            if precision == "q4" || precision == "both" {
                qExperts.append((up: up, gate: gate, down: down))
            }
        }

        var fpMetal: MetalExperts?
        if precision == "fp32" || precision == "both" {
            let layer = MixtureOfExperts(router: "r", topK: topK, routed: routed)
            let program = try TensorProgram(
                input: "x", inputWidth: modelWidth, steps: [.init("y", .mixture(layer), inputs: ["x"])],
                weights: fpWeights, output: "y")
            guard let plan = try ExpertPlan(program, mode: .gpu, metal: metal, hardware: hw) else {
                throw AdaptiveError("FP32 ExpertPlan unavailable")
            }
            fpMetal = try MetalExperts(layer: plan.layers[0], weights: fpWeights, metal: metal)
        }
        var qMetal: QuantizedMetalExperts?
        if precision == "q4" || precision == "both" {
            qMetal = try QuantizedMetalExperts(
                router: router, experts: qExperts, topK: topK, groupSize: 64, metal: metal)
        }
        let coldSetupMS = milliseconds(.now - setupStart)

        let regimes: [(String, [Int], Int)] = [
            ("low", Array(0..<expertCount), 2),
            ("mid", Array(0..<min(8, expertCount)), 1),
            ("high", Array(0..<min(5, expertCount)), 1),
        ]

        var results = [Sample]()
        let fpBytesPerExpert = (2 * expertHidden * modelWidth + modelWidth * expertHidden) * 4

        let powerNote = powerLogURL == nil
            ? "power: unmeasured (no --power-log / macmon JSONL provided; energy NOT fabricated)"
            : "power: log attached at \(powerLogURL!.path) (system chip power via ChipPowerLog)"

        for (regimeName, pool, shift) in regimes {
            for w in windows {
                let x = try makeInput(rows: w, width: modelWidth, pool: pool, shift: shift)

                if let fpMetal {
                    let xRes = try ResidentTensor(x, order: .rows, metal: metal)
                    // Warmup + parity check outside timed loop
                    var lastErr: Double = 0
                    var unique = 0, sel = 0, logicBytes = 0
                    for _ in 0..<warmup {
                        try autoreleasepool {
                            let wu = try fpMetal.encode(xRes, dense: nil, metal: metal, strategy: .unclustered)
                            wu.command.commit(); try wu.wait()
                            let wc = try fpMetal.encode(xRes, dense: nil, metal: metal, strategy: .clustered)
                            wc.command.commit(); try wc.wait()
                            lastErr = try wc.result.host().worstRowError(to: wu.result.host())
                            let t = wc.telemetry()
                            unique = t.uniqueExperts; sel = w * topK; logicBytes = t.logicalRoutedWeightBytes
                        }
                    }
                    var uWall = [Double](), cWall = [Double]()
                    var uGPU = [Double](), cGPU = [Double]()
                    for r in 0..<rounds {
                        try autoreleasepool {
                            let firstCl = !r.isMultiple(of: 2)
                            func runOne(_ cl: Bool) throws -> (Double, Double) {
                                let t0 = ContinuousClock.now
                                let work = try fpMetal.encode(
                                    xRes, dense: nil, metal: metal,
                                    strategy: cl ? .clustered : .unclustered)
                                work.command.commit()
                                try work.wait()
                                let wall = milliseconds(.now - t0)
                                let gpu = work.command.gpuEndTime > work.command.gpuStartTime
                                    ? (work.command.gpuEndTime - work.command.gpuStartTime) * 1000.0
                                    : wall
                                return (wall, gpu)
                            }
                            if firstCl {
                                let a = try runOne(true); let b = try runOne(false)
                                cWall.append(a.0); cGPU.append(a.1); uWall.append(b.0); uGPU.append(b.1)
                            } else {
                                let a = try runOne(false); let b = try runOne(true)
                                uWall.append(a.0); uGPU.append(a.1); cWall.append(b.0); cGPU.append(b.1)
                            }
                        }
                    }
                    let uw = med(uWall), cw = med(cWall), ug = med(uGPU), cg = med(cGPU)
                    let logicMB = Double(logicBytes) / 1e6
                    let slotMB = Double(sel * fpBytesPerExpert) / 1e6
                    let gbs = cg > 0 ? (Double(logicBytes) / 1e9) / (cg / 1000.0) : 0
                    results.append(Sample(
                        regime: regimeName, precision: "fp32", windowSize: w,
                        uniqueExperts: unique, selections: sel,
                        logicalWeightMB: logicMB, slotWeightMB: slotMB,
                        unclusteredWallMS: uw, clusteredWallMS: cw,
                        unclusteredGPUMS: ug, clusteredGPUMS: cg,
                        speedupWall: cw > 0 ? uw / cw : 0,
                        speedupGPU: cg > 0 ? ug / cg : 0,
                        effectiveGBsClustered: gbs,
                        worstRowError: lastErr,
                        allocMB: Double(metal.device.currentAllocatedSize) / (1024 * 1024)))
                }

                if let qMetal {
                    var lastErr: Double = 0
                    var unique = 0, sel = 0, logicBytes = 0
                    for _ in 0..<warmup {
                        try autoreleasepool {
                            let ru = try qMetal.run(x, metal: metal, strategy: .unclustered)
                            let rc = try qMetal.run(x, metal: metal, strategy: .clustered)
                            lastErr = try rc.output.worstRowError(to: ru.output)
                            unique = rc.uniqueExperts; sel = rc.selections; logicBytes = rc.logicalRoutedWeightBytes
                        }
                    }
                    var uWall = [Double](), cWall = [Double]()
                    var uGPU = [Double](), cGPU = [Double]()
                    for r in 0..<rounds {
                        try autoreleasepool {
                            let firstCl = !r.isMultiple(of: 2)
                            if firstCl {
                                let a = try qMetal.run(x, metal: metal, strategy: .clustered)
                                let b = try qMetal.run(x, metal: metal, strategy: .unclustered)
                                cWall.append(a.wallMS); cGPU.append(a.gpuMS > 0 ? a.gpuMS : a.wallMS)
                                uWall.append(b.wallMS); uGPU.append(b.gpuMS > 0 ? b.gpuMS : b.wallMS)
                            } else {
                                let a = try qMetal.run(x, metal: metal, strategy: .unclustered)
                                let b = try qMetal.run(x, metal: metal, strategy: .clustered)
                                uWall.append(a.wallMS); uGPU.append(a.gpuMS > 0 ? a.gpuMS : a.wallMS)
                                cWall.append(b.wallMS); cGPU.append(b.gpuMS > 0 ? b.gpuMS : b.wallMS)
                            }
                        }
                    }
                    let uw = med(uWall), cw = med(cWall), ug = med(uGPU), cg = med(cGPU)
                    let logicMB = Double(logicBytes) / 1e6
                    let slotMB = Double(sel * qMetal.bytesPerExpert) / 1e6
                    let gbs = cg > 0 ? (Double(logicBytes) / 1e9) / (cg / 1000.0) : 0
                    results.append(Sample(
                        regime: regimeName, precision: "q4", windowSize: w,
                        uniqueExperts: unique, selections: sel,
                        logicalWeightMB: logicMB, slotWeightMB: slotMB,
                        unclusteredWallMS: uw, clusteredWallMS: cw,
                        unclusteredGPUMS: ug, clusteredGPUMS: cg,
                        speedupWall: cw > 0 ? uw / cw : 0,
                        speedupGPU: cg > 0 ? ug / cg : 0,
                        effectiveGBsClustered: gbs,
                        worstRowError: lastErr,
                        allocMB: Double(metal.device.currentAllocatedSize) / (1024 * 1024)))
                }
            }
        }
        return (results, coldSetupMS, powerNote)
    }
}
