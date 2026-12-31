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

        // Section P2: Full Q4 CompactMoEDecoder (attention + Q4 routed + Q4 shared + FP16 PagedKV O(1) rollback).
        print("\n--- P2: CompactMoEDecoder Q4 End-to-End MoE Speculative Decoding ---")
        let p2Layers = isFull ? 8 : 2
        let p2Width = isFull ? 512 : 64
        let p2Hidden = isFull ? 512 : 64
        let p2Shared = isFull ? 256 : 64
        let p2MaxGen = isFull ? 32 : 16
        let p2Rounds = isFull ? 3 : 1
        let powerLog: ChipPowerLog? = powerURL.flatMap { try? ChipPowerLog($0) }

        func measureArm(
            label: String, requestsMin: Int, _ body: () async throws -> Double
        ) async throws -> (medianMS: Double, watts: Double?, samples: Int) {
            if let powerLog {
                let wallStart = Date()
                let monoStart = ContinuousClock.now
                var count = 0
                while (milliseconds(.now - monoStart) < 2200.0) || count < requestsMin {
                    _ = try await body()
                    count += 1
                }
                let elapsedMS = milliseconds(.now - monoStart)
                let wallEnd = Date()
                let window = try Calibrator.Window(start: wallStart, end: wallEnd, ms: elapsedMS, requests: count)
                if let p = try? await powerLog.measure(window) {
                    return (elapsedMS / Double(count), p.meanWatts, p.samples)
                }
                return (elapsedMS / Double(count), nil, 0)
            }
            var ts = [Double]()
            for _ in 0..<requestsMin { ts.append(try await body()) }
            return (median(ts), nil, 0)
        }

        func formatPower(_ ms: Double, _ watts: Double?, _ tokens: Int) -> String {
            guard let watts, tokens > 0 else { return "pwr=unmeasured" }
            let mjPerTok = (watts * ms) / Double(tokens)
            return String(format: "%.2fW %.2fmJ/tok", watts, mjPerTok)
        }

        let metalP2 = try MetalExecutor()
        for (label, pool, pattern, isZeroDraft) in [
            ("high-coact / high-acc", 5 as Int?, [true, true, true, true, false], false),
            ("low-coact  / low-acc ", nil, [true, false, false, false, false, false, false], false),
            ("zero-draft / NGram   ", 5 as Int?, [true], true),
        ] {
            let p2Prompt = isZeroDraft ? [4, 9, 2, 7, 4, 9, 2, 7, 4, 9] : [3, 14, 15, 9, 26, 5, 35, 8]
            let cModel = try CompactMoEDecoder.makeSynthetic(
                layers: p2Layers, modelWidth: p2Width, expertHidden: p2Hidden, expertCount: 16, topK: 4,
                sharedHidden: p2Shared, heads: 4, kvHeads: 2, vocabSize: 64,
                context: p2Prompt.count + p2MaxGen + 16, coactivationPool: pool, groupSize: 64,
                seed: isZeroDraft ? 909 : 606, metal: metalP2)
            if label.hasPrefix("high") {
                print(String(format: "Model: %dL d=%d h=%d shared=%d N=16 K=4 (%.2f MB Q4 weights, GPU-resident=%@)", p2Layers, p2Width, p2Hidden, p2Shared, Double(cModel.totalQ4WeightBytes) / 1e6, cModel.supportsGPUResidentPipeline ? "ON" : "OFF"))
            }
            let arT = try CompactMoESpeculativeTarget(model: cModel)
            let dT = try CompactMoESpeculativeTarget(model: cModel)
            let mT = try CompactMoESpeculativeTarget(model: cModel)

            // Untimed warmup on all arms
            let wAR = try await arT.generateGreedyAR(prompt: p2Prompt, maximumTokens: p2MaxGen)
            if !isZeroDraft {
                _ = try await HeterogeneousSpeculativeDecoder(
                    draft: BenchDraft(oracle: wAR.tokens, promptLen: p2Prompt.count, vocab: cModel.vocabSize, pattern: pattern),
                    target: dT, maxDraftTokens: 7, moePolicy: nil).generate(prompt: p2Prompt, maximumTokens: p2MaxGen)
                _ = try await HeterogeneousSpeculativeDecoder(
                    draft: BenchDraft(oracle: wAR.tokens, promptLen: p2Prompt.count, vocab: cModel.vocabSize, pattern: pattern),
                    target: mT, maxDraftTokens: 7, moePolicy: MoEHorizonPolicy()).generate(prompt: p2Prompt, maximumTokens: p2MaxGen)
            } else {
                _ = try await HeterogeneousSpeculativeDecoder(
                    draft: SuffixNGramDraft(maxNGramOrder: 4), target: mT,
                    maxDraftTokens: 7, moePolicy: MoEHorizonPolicy()).generate(prompt: p2Prompt, maximumTokens: p2MaxGen)
            }

            let arMeas = try await measureArm(label: "AR", requestsMin: p2Rounds) {
                try await arT.generateGreedyAR(prompt: p2Prompt, maximumTokens: p2MaxGen).elapsedMS
            }
            let arMBTok = Double(wAR.logicalBytes) / Double(wAR.tokens.count) / 1e6
            if !isZeroDraft {
                var lastD: SpeculativeGeneration!
                var dRoll = 0
                let dMeas = try await measureArm(label: "Dense", requestsMin: p2Rounds) {
                    await dT.reset(); await dT.resetCounters()
                    let r = try await HeterogeneousSpeculativeDecoder(
                        draft: BenchDraft(oracle: wAR.tokens, promptLen: p2Prompt.count, vocab: cModel.vocabSize, pattern: pattern),
                        target: dT, maxDraftTokens: 7, moePolicy: nil).generate(prompt: p2Prompt, maximumTokens: p2MaxGen)
                    guard r.tokens == wAR.tokens else { throw AdaptiveError("P2 Dense parity failure") }
                    lastD = r; dRoll = await dT.rollbackCount
                    return r.elapsedMS
                }
                var lastM: SpeculativeGeneration!
                var mRoll = 0
                var mCB = 0
                let mMeas = try await measureArm(label: "MoE", requestsMin: p2Rounds) {
                    await mT.reset(); await mT.resetCounters()
                    let r = try await HeterogeneousSpeculativeDecoder(
                        draft: BenchDraft(oracle: wAR.tokens, promptLen: p2Prompt.count, vocab: cModel.vocabSize, pattern: pattern),
                        target: mT, maxDraftTokens: 7, moePolicy: MoEHorizonPolicy()).generate(prompt: p2Prompt, maximumTokens: p2MaxGen)
                    guard r.tokens == wAR.tokens else { throw AdaptiveError("P2 MoE parity failure") }
                    lastM = r; mRoll = await mT.rollbackCount; mCB = await mT.gpuCommandBuffersSubmitted
                    return r.elapsedMS
                }
                print(
                    String(
                        format: "[%@] AR: %5.1f ms (%5.1f tok/s, %.3f Q4-MB/tok, %@) | DenseCtrl: %5.1f ms (%5.1f tok/s, draft=%2d, roll=%2d, uniq/L=%.2f, %.3f MB/tok, %@) | MoECtrl: %5.1f ms (%5.1f tok/s, draft=%2d, roll=%2d, cb=%2d, uniq/L=%.2f, %.3f MB/tok, %@) | parity=EXACT",
                        label,
                        arMeas.medianMS, Double(wAR.tokens.count) / (arMeas.medianMS / 1000.0), arMBTok, formatPower(arMeas.medianMS, arMeas.watts, wAR.tokens.count),
                        dMeas.medianMS, Double(lastD.tokens.count) / (dMeas.medianMS / 1000.0), lastD.totalDraftTokens, dRoll, lastD.meanUniqueExpertsPerLayerStep, Double(lastD.totalLogicalRoutedWeightBytes) / Double(lastD.tokens.count) / 1e6, formatPower(dMeas.medianMS, dMeas.watts, lastD.tokens.count),
                        mMeas.medianMS, Double(lastM.tokens.count) / (mMeas.medianMS / 1000.0), lastM.totalDraftTokens, mRoll, mCB, lastM.meanUniqueExpertsPerLayerStep, Double(lastM.totalLogicalRoutedWeightBytes) / Double(lastM.tokens.count) / 1e6, formatPower(mMeas.medianMS, mMeas.watts, lastM.tokens.count)))
            } else {
                var lastM: SpeculativeGeneration!
                var mRoll = 0
                var mCB = 0
                let mMeas = try await measureArm(label: "NGram", requestsMin: p2Rounds) {
                    await mT.reset(); await mT.resetCounters()
                    let r = try await HeterogeneousSpeculativeDecoder(
                        draft: SuffixNGramDraft(maxNGramOrder: 4), target: mT,
                        maxDraftTokens: 7, moePolicy: MoEHorizonPolicy()).generate(prompt: p2Prompt, maximumTokens: p2MaxGen)
                    guard r.tokens == wAR.tokens else { throw AdaptiveError("P2 NGram parity failure") }
                    lastM = r; mRoll = await mT.rollbackCount; mCB = await mT.gpuCommandBuffersSubmitted
                    return r.elapsedMS
                }
                print(
                    String(
                        format: "[%@] AR: %5.1f ms (%5.1f tok/s, %.3f Q4-MB/tok, %@) | MoECtrl: %5.1f ms (%5.1f tok/s, draft=%2d, acc=%2d, roll=%2d, cb=%2d, uniq/L=%.2f, %.3f MB/tok, %@) | parity=EXACT",
                        label,
                        arMeas.medianMS, Double(wAR.tokens.count) / (arMeas.medianMS / 1000.0), arMBTok, formatPower(arMeas.medianMS, arMeas.watts, wAR.tokens.count),
                        mMeas.medianMS, Double(lastM.tokens.count) / (mMeas.medianMS / 1000.0), lastM.totalDraftTokens, lastM.acceptedDraftTokens, mRoll, mCB, lastM.meanUniqueExpertsPerLayerStep, Double(lastM.totalLogicalRoutedWeightBytes) / Double(lastM.tokens.count) / 1e6, formatPower(mMeas.medianMS, mMeas.watts, lastM.tokens.count)))
            }
        }

        if mode == "full" && (precision == "q4" || precision == "both") {
            print("\n--- P2-LargeVocab: Zero-Readback GPU Argmax (V=32000, FP16 vs INT8 GPU KV) ---")
            let lvPrompt = [4, 9, 2, 7, 4, 9, 2, 7, 4, 9]
            let lvModel = try CompactMoEDecoder.makeSynthetic(
                layers: p2Layers, modelWidth: p2Width, expertHidden: p2Hidden, expertCount: 16, topK: 4,
                sharedHidden: p2Shared, heads: 4, kvHeads: 2, vocabSize: 32000,
                context: lvPrompt.count + p2MaxGen + 16, coactivationPool: 5, groupSize: 64,
                seed: 1212, metal: metalP2)
            print(String(format: "Model: %dL d=%d h=%d shared=%d N=16 K=4 V=32000 (%.2f MB Q4 weights, GPU-resident=%@)", p2Layers, p2Width, p2Hidden, p2Shared, Double(lvModel.totalQ4WeightBytes) / 1e6, lvModel.supportsGPUResidentPipeline ? "ON" : "OFF"))
            for (kvName, kvPrec) in [("FP16-KV", KVStoragePrecision.float16), ("INT8-KV", KVStoragePrecision.int8)] {
                let arT = try CompactMoESpeculativeTarget(model: lvModel, kvPrecision: kvPrec)
                let mT = try CompactMoESpeculativeTarget(model: lvModel, kvPrecision: kvPrec)
                let wAR = try await arT.generateGreedyAR(prompt: lvPrompt, maximumTokens: p2MaxGen)
                _ = try await HeterogeneousSpeculativeDecoder(
                    draft: SuffixNGramDraft(maxNGramOrder: 4), target: mT,
                    maxDraftTokens: 7, moePolicy: MoEHorizonPolicy()).generate(prompt: lvPrompt, maximumTokens: p2MaxGen)
                let arMeas = try await measureArm(label: "LV-AR-\(kvName)", requestsMin: p2Rounds) {
                    try await arT.generateGreedyAR(prompt: lvPrompt, maximumTokens: p2MaxGen).elapsedMS
                }
                var lastM: SpeculativeGeneration!
                var mRoll = 0
                var mCB = 0
                let mMeas = try await measureArm(label: "LV-NGram-\(kvName)", requestsMin: p2Rounds) {
                    await mT.reset(); await mT.resetCounters()
                    let r = try await HeterogeneousSpeculativeDecoder(
                        draft: SuffixNGramDraft(maxNGramOrder: 4), target: mT,
                        maxDraftTokens: 7, moePolicy: MoEHorizonPolicy()).generate(prompt: lvPrompt, maximumTokens: p2MaxGen)
                    guard r.tokens == wAR.tokens else { throw AdaptiveError("P2-LV \(kvName) parity failure") }
                    lastM = r; mRoll = await mT.rollbackCount; mCB = await mT.gpuCommandBuffersSubmitted
                    return r.elapsedMS
                }
                print(
                    String(
                        format: "[%@] AR: %5.1f ms (%5.1f tok/s, %@) | NGram+MoECtrl: %5.1f ms (%5.1f tok/s, draft=%2d, acc=%2d, roll=%2d, cb=%2d, %.3f MB/tok, %@) | parity=EXACT",
                        kvName,
                        arMeas.medianMS, Double(wAR.tokens.count) / (arMeas.medianMS / 1000.0), formatPower(arMeas.medianMS, arMeas.watts, wAR.tokens.count),
                        mMeas.medianMS, Double(lastM.tokens.count) / (mMeas.medianMS / 1000.0), lastM.totalDraftTokens, lastM.acceptedDraftTokens, mRoll, mCB, Double(lastM.totalLogicalRoutedWeightBytes) / Double(lastM.tokens.count) / 1e6, formatPower(mMeas.medianMS, mMeas.watts, lastM.tokens.count)))
            }
        }
        print("=== DONE ===")
    }
}
