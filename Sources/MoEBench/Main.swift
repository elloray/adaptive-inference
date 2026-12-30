import AdaptiveInference
import Foundation

private actor BenchDraft: SpeculativeDraftModel {
    nonisolated let backend: Backend = .accelerate
    private let oracle: [Int]
    private let promptLen: Int
    private let vocab: Int
    private let pattern: [Bool]

    init(oracle: [Int], promptLen: Int, vocab: Int, pattern: [Bool]) {
        self.oracle = oracle
        self.promptLen = promptLen
        self.vocab = vocab
        self.pattern = pattern
    }

    func propose(prefix: [Int], count: Int) async throws -> [Int] {
        let start = prefix.count - promptLen
        return (0..<count).map { step in
            let idx = start + step
            let truth = idx >= 0 && idx < oracle.count ? oracle[idx] : 0
            return pattern[step % pattern.count] ? truth : (truth + 1) % vocab
        }
    }
}

@main
struct MoEBenchMain {
    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        func flag(_ name: String, default fallback: String) -> String {
            if let idx = args.firstIndex(of: name), idx + 1 < args.count { return args[idx + 1] }
            return fallback
        }
        let mode = flag("--mode", default: "smoke")
        let precision = flag("--precision", default: "both")
        let powerPath = args.firstIndex(of: "--power-log").flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }
        let powerURL = powerPath.map { URL(fileURLWithPath: $0) }

        let isFull = mode == "full"
        let d = isFull ? 1024 : 256
        let h = isFull ? 768 : 256
        let windows = isFull ? [1, 2, 4, 8, 16] : [1, 4, 8]
        let rounds = isFull ? 6 : 2
        let warmup = isFull ? 3 : 1

        print("=== Adaptive MoE Bench (mode=\(mode), precision=\(precision), N=16 K=4 d=\(d) h=\(h)) ===")
        let (samples, coldMS, powerNote) = try await MoEKernelBenchmark.runSuite(
            modelWidth: d, expertHidden: h, expertCount: 16, topK: 4,
            windows: windows, rounds: rounds, warmup: warmup,
            precision: precision, powerLogURL: powerURL)
        print(String(format: "Cold setup: %.2f ms | %@", coldMS, powerNote))
        print("\n--- P0: Unclustered vs Clustered Metal MoE ---")
        print("prec | reg  |  W | uniq | logicMB | slotMB  | un_ms  | cl_ms  | sp_wall | sp_gpu | effGB/s | err      | allocMB")
        for s in samples {
            let pPad = s.precision.padding(toLength: 4, withPad: " ", startingAt: 0)
            let rPad = s.regime.padding(toLength: 4, withPad: " ", startingAt: 0)
            print(
                String(
                    format: "%@ | %@ | %2d | %2d   | %7.2f | %7.2f | %6.3f | %6.3f | %6.2fx | %5.2fx | %7.1f | %.2e | %7.2f",
                    pPad, rPad, s.windowSize, s.uniqueExperts,
                    s.logicalWeightMB, s.slotWeightMB,
                    s.unclusteredWallMS, s.clusteredWallMS,
                    s.speedupWall, s.speedupGPU, s.effectiveGBsClustered,
                    s.worstRowError, s.allocMB))
        }

        print("\n--- P1: End-to-End Lossless MoE Speculative Decoding (sequence/moe/resident-metal) ---")
        let sdLayers = isFull ? 4 : 2
        let sdWidth = isFull ? 512 : 32
        let sdHidden = isFull ? 512 : 32
        let sdMaxGen = isFull ? 32 : 24
        let sdRounds = isFull ? 3 : 1
        let prompt = [3, 14, 15, 9, 26, 5, 35, 8]

        func median(_ xs: [Double]) -> Double {
            let s = xs.sorted()
            guard !s.isEmpty else { return 0 }
            let m = s.count / 2
            return s.count.isMultiple(of: 2) ? (s[m - 1] + s[m]) * 0.5 : s[m]
        }

        print(String(format: "Model: %dL d=%d h=%d N=16 K=4 (~%.1f MB FP32 expert bank)", sdLayers, sdWidth, sdHidden, Double(sdLayers * 16 * 3 * sdWidth * sdHidden * 4) / 1e6))
        for (label, pool, pattern) in [
            ("high-coact / high-acc", 5 as Int?, [true, true, true, true, false]),
            ("low-coact  / low-acc ", nil, [true, false, false, false, false, false, false]),
        ] {
            let metal = try MetalExecutor()
            let model = try CausalMoELanguageModel.makeSynthetic(
                layers: sdLayers, modelWidth: sdWidth, expertHidden: sdHidden, expertCount: 16, topK: 4,
                heads: 4, kvHeads: 2, vocabSize: 64, context: prompt.count + sdMaxGen + 16,
                coactivationPool: pool, seed: 303)
            let arTarget = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")
            let denseTarget = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")
            let moeTarget = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")

            // Untimed warmup on ALL THREE arms so Metal pipeline compilation never skews timing.
            let warmAR = try await arTarget.generateGreedyAR(prompt: prompt, maximumTokens: sdMaxGen)
            let warmDenseDec = try HeterogeneousSpeculativeDecoder(
                draft: BenchDraft(oracle: warmAR.tokens, promptLen: prompt.count, vocab: model.vocabSize, pattern: pattern),
                target: denseTarget, maxDraftTokens: 7, moePolicy: nil)
            _ = try await warmDenseDec.generate(prompt: prompt, maximumTokens: sdMaxGen)
            let warmMoEDec = try HeterogeneousSpeculativeDecoder(
                draft: BenchDraft(oracle: warmAR.tokens, promptLen: prompt.count, vocab: model.vocabSize, pattern: pattern),
                target: moeTarget, maxDraftTokens: 7, moePolicy: MoEHorizonPolicy())
            _ = try await warmMoEDec.generate(prompt: prompt, maximumTokens: sdMaxGen)
            await denseTarget.reset(); await denseTarget.resetCounters()
            await moeTarget.reset(); await moeTarget.resetCounters()

            var arTimes = [Double](), dTimes = [Double](), mTimes = [Double]()
            var lastAR = warmAR
            var lastDense: SpeculativeGeneration!
            var lastMoE: SpeculativeGeneration!
            var dRoll = 0, mRoll = 0

            for _ in 0..<sdRounds {
                let arRun = try await arTarget.generateGreedyAR(prompt: prompt, maximumTokens: sdMaxGen)
                arTimes.append(arRun.elapsedMS)
                lastAR = arRun

                await denseTarget.reset(); await denseTarget.resetCounters()
                let dDec = try HeterogeneousSpeculativeDecoder(
                    draft: BenchDraft(oracle: arRun.tokens, promptLen: prompt.count, vocab: model.vocabSize, pattern: pattern),
                    target: denseTarget, maxDraftTokens: 7, moePolicy: nil)
                let dRun = try await dDec.generate(prompt: prompt, maximumTokens: sdMaxGen)
                dTimes.append(dRun.elapsedMS)
                lastDense = dRun
                dRoll = await denseTarget.rollbackCount

                await moeTarget.reset(); await moeTarget.resetCounters()
                let mDec = try HeterogeneousSpeculativeDecoder(
                    draft: BenchDraft(oracle: arRun.tokens, promptLen: prompt.count, vocab: model.vocabSize, pattern: pattern),
                    target: moeTarget, maxDraftTokens: 7, moePolicy: MoEHorizonPolicy())
                let mRun = try await mDec.generate(prompt: prompt, maximumTokens: sdMaxGen)
                mTimes.append(mRun.elapsedMS)
                lastMoE = mRun
                mRoll = await moeTarget.rollbackCount

                guard dRun.tokens == arRun.tokens && mRun.tokens == arRun.tokens else {
                    throw AdaptiveError("BIT-EXACT PARITY FAILURE on \(label)")
                }
            }
            let arMS = median(arTimes), dMS = median(dTimes), mMS = median(mTimes)
            let arTPS = Double(lastAR.tokens.count) / (arMS / 1000.0)
            let dTPS = Double(lastDense.tokens.count) / (dMS / 1000.0)
            let mTPS = Double(lastMoE.tokens.count) / (mMS / 1000.0)
            let arBytesPerTok = Double(lastAR.logicalBytes) / Double(lastAR.tokens.count) / 1e6
            print(
                String(
                    format: "[%@] AR: %5.1f ms (%5.1f tok/s, %.3f MB/tok) | DenseCtrl: %5.1f ms (%5.1f tok/s, draft=%2d, calls=%2d, roll=%2d, uniq/L=%.2f, %.3f MB/tok) | MoECtrl: %5.1f ms (%5.1f tok/s, draft=%2d, calls=%2d, roll=%2d, uniq/L=%.2f, %.3f MB/tok) | parity=EXACT",
                    label,
                    arMS, arTPS, arBytesPerTok,
                    dMS, dTPS, lastDense.totalDraftTokens, lastDense.totalTargetCalls, dRoll,
                    lastDense.meanUniqueExpertsPerLayerStep,
                    Double(lastDense.totalLogicalRoutedWeightBytes) / Double(lastDense.tokens.count) / 1e6,
                    mMS, mTPS, lastMoE.totalDraftTokens, lastMoE.totalTargetCalls, mRoll,
                    lastMoE.meanUniqueExpertsPerLayerStep,
                    Double(lastMoE.totalLogicalRoutedWeightBytes) / Double(lastMoE.tokens.count) / 1e6))
        }

        // Real non-oracle zero-draft SuffixNGramDraft MoE SD benchmark.
        do {
            let metal = try MetalExecutor()
            let repPrompt = [4, 9, 2, 7, 4, 9, 2, 7, 4, 9]
            let model = try CausalMoELanguageModel.makeSynthetic(
                layers: sdLayers, modelWidth: sdWidth, expertHidden: sdHidden, expertCount: 16, topK: 4,
                heads: 4, kvHeads: 2, vocabSize: 64, context: repPrompt.count + sdMaxGen + 16,
                coactivationPool: 5, seed: 505)
            let arT = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")
            let sdT = try StatefulMoETarget(model: model, metal: metal, route: "sequence/moe/resident-metal")
            let wAR = try await arT.generateGreedyAR(prompt: repPrompt, maximumTokens: sdMaxGen)
            let wDec = try HeterogeneousSpeculativeDecoder(
                draft: SuffixNGramDraft(maxNGramOrder: 4), target: sdT,
                maxDraftTokens: 7, moePolicy: MoEHorizonPolicy())
            _ = try await wDec.generate(prompt: repPrompt, maximumTokens: sdMaxGen)

            var arTs = [Double](), sdTs = [Double]()
            var lastAR = wAR
            var lastSD: SpeculativeGeneration!
            var rolls = 0
            for _ in 0..<sdRounds {
                let rAR = try await arT.generateGreedyAR(prompt: repPrompt, maximumTokens: sdMaxGen)
                arTs.append(rAR.elapsedMS); lastAR = rAR
                await sdT.reset(); await sdT.resetCounters()
                let dec = try HeterogeneousSpeculativeDecoder(
                    draft: SuffixNGramDraft(maxNGramOrder: 4), target: sdT,
                    maxDraftTokens: 7, moePolicy: MoEHorizonPolicy())
                let rSD = try await dec.generate(prompt: repPrompt, maximumTokens: sdMaxGen)
                guard rSD.tokens == rAR.tokens else {
                    throw AdaptiveError("BIT-EXACT PARITY FAILURE on zero-draft SuffixNGram")
                }
                sdTs.append(rSD.elapsedMS); lastSD = rSD; rolls = await sdT.rollbackCount
            }
            let aMS = median(arTs), sMS = median(sdTs)
            print(
                String(
                    format: "[zero-draft / NGram   ] AR: %5.1f ms (%5.1f tok/s, %.3f MB/tok) | MoECtrl: %5.1f ms (%5.1f tok/s, draft=%2d, acc=%2d, calls=%2d, roll=%2d, uniq/L=%.2f, %.3f MB/tok) | parity=EXACT",
                    aMS, Double(lastAR.tokens.count) / (aMS / 1000.0), Double(lastAR.logicalBytes) / Double(lastAR.tokens.count) / 1e6,
                    sMS, Double(lastSD.tokens.count) / (sMS / 1000.0), lastSD.totalDraftTokens, lastSD.acceptedDraftTokens,
                    lastSD.totalTargetCalls, rolls, lastSD.meanUniqueExpertsPerLayerStep,
                    Double(lastSD.totalLogicalRoutedWeightBytes) / Double(lastSD.tokens.count) / 1e6))
        }
        print("=== DONE ===")
    }
}
