import Foundation
import Metal

/// On-device microbenchmark + real/synthetic LLM benchmark report used to measure
/// true Apple Silicon throughput, memory headroom, thermal progression, and
/// calibrate `SiliconPriors` with real physical hardware data.
public struct DeviceBenchmarkReport: Codable, Sendable {
    public struct Microbenchmarks: Codable, Equatable, Sendable {
        public let metal4MPPAvailable: Bool
        public let targetsGPUNeuralAccelerators: Bool
        public let fp16MatmulTFLOPS: Double
        public let w4a16PrefillTFLOPS: Double
        public let w8a16PrefillTFLOPS: Double
        public let q4GemvBandwidthGBs: Double
        public let q8GemvBandwidthGBs: Double
        public let gpuDispatchOverheadMS: Double
        public let splitKAttention512MS: Double
    }

    public struct ModelMetrics: Codable, Equatable, Sendable {
        public let source: String
        public let modelIdentity: String
        public let weightMode: String
        public let kvPrecision: String
        public let layers: Int
        public let width: Int
        public let vocabSize: Int
        public let loadMS: Double
        public let cachedLoadMS: Double?
        public let weightCacheLoadSpeedup: Double?
        public let residentWeightBytes: Int
        public let mappedWeightBytes: Int
        public let zeroCopyProjections: Int
        public let promptTokens: Int
        public let decodeSteps: Int
        public let gpuResidentPrefillMS: Double
        public let gpuResidentDecodeMS: Double
        public let gpuResidentDecodeTokPerSec: Double
        public let gpuResidentCommandBuffers: Int
        public let autonomousDecodeTokPerSec: Double?
        public let autonomousCommandBuffers: Int?
        public let speculativeLookupTokPerSec: Double?
        public let speculativeTokensPerStep: Double?
        public let batchedDecodeB16TokPerSec: Double?
        public let cpuSyncPrefillMS: Double?
        public let cpuSyncDecodeMS: Double?
        public let cpuSyncDecodeTokPerSec: Double?
        public let gpuResidentSpeedup: Double?
        public let exactTokenMatch: Bool?
    }

    public let timestampISO8601: String
    public let hardware: HardwareProfile
    public let capabilities: SiliconCapabilities
    public let initialResources: Resources
    public let finalResources: Resources
    public let finalThermalTier: ThermalTier
    public let peakGPUQueueWaitMS: Double?
    public let microbenchmarks: Microbenchmarks
    public let modelMetrics: ModelMetrics?
    public let calibratedPriors: SiliconPriors
}

/// Runs hardware microbenchmarks and optional real/synthetic LLM benchmarks on
/// macOS 27, iOS 27 (iPhone 18 Pro+ / A20 Pro), or iPadOS 27, producing a
/// `DeviceBenchmarkReport` and optionally installing calibrated `SiliconPriors`.
public enum DeviceBenchmarkRunner {
    public struct Options: Sendable {
        public var modelURL: URL?
        public var weightMode: CompactWeightMode
        public var kvPrecision: KVStoragePrecision
        public var promptTokens: Int
        public var decodeSteps: Int
        public var compareCPUSync: Bool
        public var includeSyntheticLLMIfNoModel: Bool
        public var installCalibratedPriors: Bool
        public var persistCalibratedPriors: Bool

        public init(
            modelURL: URL? = nil,
            weightMode: CompactWeightMode = .quantizedQ4(),
            kvPrecision: KVStoragePrecision = .float16,
            promptTokens: Int = 32,
            decodeSteps: Int = 24,
            compareCPUSync: Bool = true,
            includeSyntheticLLMIfNoModel: Bool = true,
            installCalibratedPriors: Bool = false,
            persistCalibratedPriors: Bool = false
        ) {
            self.modelURL = modelURL
            self.weightMode = weightMode
            self.kvPrecision = kvPrecision
            self.promptTokens = max(1, promptTokens)
            self.decodeSteps = max(1, decodeSteps)
            self.compareCPUSync = compareCPUSync
            self.includeSyntheticLLMIfNoModel = includeSyntheticLLMIfNoModel
            self.installCalibratedPriors = installCalibratedPriors
            self.persistCalibratedPriors = persistCalibratedPriors
        }
    }

    public static func run(options: Options = .init()) async throws -> DeviceBenchmarkReport {
        let hardware = HardwareProfile.current()
        let initialResources = Resources.current()
        let metal = try MetalExecutor(preferMPP: true)
        let capabilities = SiliconCapabilities.current(device: metal.device)
        let mpp = try metal.mpp()

        let micro = try await runMicrobenchmarks(metal: metal, mpp: mpp)

        let modelMetrics: DeviceBenchmarkReport.ModelMetrics?
        if let modelURL = options.modelURL {
            modelMetrics = try await benchmarkModelDirectory(
                at: modelURL, sourceLabel: modelURL.lastPathComponent,
                metal: metal, options: options)
        } else if options.includeSyntheticLLMIfNoModel {
            modelMetrics = try await benchmarkSyntheticTransformer(metal: metal, options: options)
        } else {
            modelMetrics = nil
        }

        let finalResources = Resources.current()
        let finalThermal = ThermalTier(rawThermal: finalResources.thermal)
        let basePriors = SiliconPriors.forCapabilities(capabilities)
        let calibrated = deriveCalibratedPriors(base: basePriors, micro: micro, capabilities: capabilities)

        if options.persistCalibratedPriors {
            try SiliconPriors.saveCalibrated(calibrated, for: capabilities.deviceClass)
        } else if options.installCalibratedPriors {
            SiliconPriors.installCalibrated(calibrated, for: capabilities.deviceClass)
        }

        let formatter = ISO8601DateFormatter()
        return DeviceBenchmarkReport(
            timestampISO8601: formatter.string(from: Date()),
            hardware: hardware,
            capabilities: capabilities,
            initialResources: initialResources,
            finalResources: finalResources,
            finalThermalTier: finalThermal,
            peakGPUQueueWaitMS: GPUContentionMonitor.shared.currentQueueWaitMS(),
            microbenchmarks: micro,
            modelMetrics: modelMetrics,
            calibratedPriors: calibrated)
    }

    private static func deriveCalibratedPriors(
        base: SiliconPriors, micro: DeviceBenchmarkReport.Microbenchmarks, capabilities: SiliconCapabilities
    ) -> SiliconPriors {
        // Blend real measured GPU TFLOPS, effective memory bandwidth, and dispatch
        // overhead into `SiliconPriors` while keeping physically bounded floors.
        let measuredGPUTOPS = micro.fp16MatmulTFLOPS > 0.1
            ? max(2.0, micro.fp16MatmulTFLOPS)
            : base.gpuTOPS
        let measuredBW = max(micro.q4GemvBandwidthGBs, micro.q8GemvBandwidthGBs) > 1.0
            ? max(20.0, max(micro.q4GemvBandwidthGBs, micro.q8GemvBandwidthGBs))
            : base.memoryBandwidthGBs
        let measuredDispatch = micro.gpuDispatchOverheadMS > 0.005
            ? min(2.0, max(0.02, micro.gpuDispatchOverheadMS))
            : base.gpuDispatchMS
        return SiliconPriors(
            label: "\(base.label) [Calibrated]",
            cpuTOPS: base.cpuTOPS,
            gpuTOPS: measuredGPUTOPS,
            aneTOPS: base.aneTOPS,
            memoryBandwidthGBs: measuredBW,
            gpuDispatchMS: measuredDispatch,
            aneDispatchMS: base.aneDispatchMS,
            crossBackendFenceMS: base.crossBackendFenceMS,
            cpuWatts: base.cpuWatts,
            gpuWatts: base.gpuWatts,
            aneWatts: base.aneWatts)
    }

    private static func runMicrobenchmarks(
        metal: MetalExecutor, mpp: Metal4MPPExecutor
    ) async throws -> DeviceBenchmarkReport.Microbenchmarks {
        // 1. GPU dispatch overhead (tiny 1x64 FP16 GEMV round-trip median).
        let tinyX = try HalfMatrix(rows: 1, columns: 64, (0..<64).map { Float16(Float($0) * 0.01) })
        let tinyW = try Matrix(rows: 64, columns: 64, (0..<(64 * 64)).map { Float($0 % 13) * 0.01 })
        let tinyQ8 = try PackedWeights(tinyW, bits: 8, groupSize: 64).prepareResident(on: metal)
        _ = try await mpp.projectQuantized(tinyX, weights: tinyQ8)
        var dispatchSamples = [Double]()
        for _ in 0..<10 {
            let t0 = ContinuousClock.now
            _ = try await mpp.projectQuantized(tinyX, weights: tinyQ8)
            dispatchSamples.append(milliseconds(.now - t0))
        }
        let dispatchMS = median(dispatchSamples)

        // 2. Metal 4 MPP FP16 GEMM TFLOPS (1024 x 1024 x 1024, batched in ONE GPU command buffer
        //    so measurement reflects sustained tensor throughput rather than host upload/sync latency).
        var fp16TFLOPS = 0.0
        if mpp.supportsMPPMatMul {
            let m = 1024, n = 1024, k = 1024
            let aPool = try metal.acquirePooledBuffer(bytes: m * k * 2)
            let bPool = try metal.acquirePooledBuffer(bytes: n * k * 2)
            let cPool0 = try metal.acquirePooledBuffer(bytes: m * n * 2)
            let cPool1 = try metal.acquirePooledBuffer(bytes: m * n * 2)
            let aPtr = aPool.buffer.contents().assumingMemoryBound(to: Float16.self)
            let bPtr = bPool.buffer.contents().assumingMemoryBound(to: Float16.self)
            for i in 0..<(m * k) { aPtr[i] = Float16(sinf(Float(i % 251) * 0.01) * 0.25) }
            for i in 0..<(n * k) { bPtr[i] = Float16(cosf(Float(i % 257) * 0.01) * 0.25) }
            let target = Metal4MPPExecutor.BatchTarget.fp16(buffer: bPool.buffer, offset: 0, rows: n, columns: k)

            // Warmup
            do {
                let cmd = try metal.commandBuffer()
                guard let enc = cmd.makeComputeCommandEncoder() else { throw AdaptiveError("no encoder") }
                try mpp.encodeProjection(
                    on: enc, input: aPool.buffer, rows: m, target: target, output: cPool0.buffer)
                enc.endEncoding()
                for p in [aPool, bPool, cPool0] { p.markInFlight(on: cmd) }
                try await metal.finishAsync(cmd)
            }
            let iters = 12
            let t0 = ContinuousClock.now
            do {
                let cmd = try metal.commandBuffer()
                guard let enc = cmd.makeComputeCommandEncoder() else { throw AdaptiveError("no encoder") }
                for iter in 0..<iters {
                    try mpp.encodeProjection(
                        on: enc, input: aPool.buffer, rows: m, target: target,
                        output: (iter & 1) == 0 ? cPool0.buffer : cPool1.buffer)
                }
                enc.endEncoding()
                for p in [aPool, bPool, cPool0, cPool1] { p.markInFlight(on: cmd) }
                try await metal.finishAsync(cmd)
            }
            let elapsedS = max(1e-6, milliseconds(.now - t0) / 1000.0)
            let flops = 2.0 * Double(m) * Double(n) * Double(k) * Double(iters)
            fp16TFLOPS = withExtendedLifetime((aPool, bPool, cPool0, cPool1)) { (flops / elapsedS) / 1e12 }
        }

        // 3. Sustained Q4 & Q8 GEMV effective memory bandwidth (4096 x 4096 single-token decode)
        //    AND tiled W4A16 / W8A16 prefill GEMM throughput (256 x 4096 x 4096) on ONE encoder.
        let cols = 4096, rows = 4096, prefillM = 256
        let xPool = try metal.acquirePooledBuffer(bytes: prefillM * cols * 2)
        let yPool0 = try metal.acquirePooledBuffer(bytes: prefillM * rows * 2)
        let yPool1 = try metal.acquirePooledBuffer(bytes: prefillM * rows * 2)
        let xPtr = xPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<(prefillM * cols) { xPtr[i] = Float16(sinf(Float(i % 1009) * 0.01) * 0.2) }
        let wDense = try Matrix(rows: rows, columns: cols, (0..<(rows * cols)).map { sinf(Float($0 % 1021) * 0.01) * 0.1 })

        func measureSustainedGEMV(_ packed: ResidentPackedWeights, iters: Int) async throws -> Double {
            let target = Metal4MPPExecutor.BatchTarget.packed(packed)
            // Warmup
            do {
                let cmd = try metal.commandBuffer()
                guard let enc = cmd.makeComputeCommandEncoder() else { throw AdaptiveError("no encoder") }
                try mpp.encodeProjection(
                    on: enc, input: xPool.buffer, rows: 1, target: target, output: yPool0.buffer)
                enc.endEncoding()
                for p in [xPool, yPool0] { p.markInFlight(on: cmd) }
                try await metal.finishAsync(cmd)
            }
            let t0 = ContinuousClock.now
            do {
                let cmd = try metal.commandBuffer()
                guard let enc = cmd.makeComputeCommandEncoder() else { throw AdaptiveError("no encoder") }
                for iter in 0..<iters {
                    try mpp.encodeProjection(
                        on: enc, input: xPool.buffer, rows: 1, target: target,
                        output: (iter & 1) == 0 ? yPool0.buffer : yPool1.buffer)
                }
                enc.endEncoding()
                for p in [xPool, yPool0, yPool1] { p.markInFlight(on: cmd) }
                try await metal.finishAsync(cmd)
            }
            let sec = max(1e-6, milliseconds(.now - t0) / 1000.0)
            let bytes = Double(packed.bytesLength + packed.scalesLength + cols * 2 + rows * 2)
            return withExtendedLifetime((xPool, yPool0, yPool1)) { (bytes * Double(iters) / sec) / 1e9 }
        }

        func measureQuantizedPrefillTFLOPS(_ packed: ResidentPackedWeights, iters: Int) async throws -> Double {
            let target = Metal4MPPExecutor.BatchTarget.packed(packed)
            // Warmup
            do {
                let cmd = try metal.commandBuffer()
                guard let enc = cmd.makeComputeCommandEncoder() else { throw AdaptiveError("no encoder") }
                try mpp.encodeProjection(
                    on: enc, input: xPool.buffer, rows: prefillM, target: target, output: yPool0.buffer)
                enc.endEncoding()
                for p in [xPool, yPool0] { p.markInFlight(on: cmd) }
                try await metal.finishAsync(cmd)
            }
            let t0 = ContinuousClock.now
            do {
                let cmd = try metal.commandBuffer()
                guard let enc = cmd.makeComputeCommandEncoder() else { throw AdaptiveError("no encoder") }
                for iter in 0..<iters {
                    try mpp.encodeProjection(
                        on: enc, input: xPool.buffer, rows: prefillM, target: target,
                        output: (iter & 1) == 0 ? yPool0.buffer : yPool1.buffer)
                }
                enc.endEncoding()
                for p in [xPool, yPool0, yPool1] { p.markInFlight(on: cmd) }
                try await metal.finishAsync(cmd)
            }
            let sec = max(1e-6, milliseconds(.now - t0) / 1000.0)
            let flops = 2.0 * Double(prefillM) * Double(rows) * Double(cols) * Double(iters)
            return withExtendedLifetime((xPool, yPool0, yPool1)) { (flops / sec) / 1e12 }
        }

        let packedQ4 = try PackedWeights(wDense, bits: 4, groupSize: 64).prepareResident(on: metal)
        let q4BW = try await measureSustainedGEMV(packedQ4, iters: 16)
        let w4a16TFLOPS = try await measureQuantizedPrefillTFLOPS(packedQ4, iters: 4)

        let packedQ8 = try PackedWeights(wDense, bits: 8, groupSize: 64).prepareResident(on: metal)
        let q8BW = try await measureSustainedGEMV(packedQ8, iters: 16)
        let w8a16TFLOPS = try await measureQuantizedPrefillTFLOPS(packedQ8, iters: 4)

        // 4. Split-K FlashDecoding single-step latency at 512 context (8 heads, 2 kvHeads, headDim 64).
        let splitKMS = try await benchmarkSplitK512(metal: metal)

        return DeviceBenchmarkReport.Microbenchmarks(
            metal4MPPAvailable: mpp.supportsMPPMatMul,
            targetsGPUNeuralAccelerators: mpp.targetsGPUNeuralAccelerators,
            fp16MatmulTFLOPS: fp16TFLOPS,
            w4a16PrefillTFLOPS: w4a16TFLOPS,
            w8a16PrefillTFLOPS: w8a16TFLOPS,
            q4GemvBandwidthGBs: q4BW,
            q8GemvBandwidthGBs: q8BW,
            gpuDispatchOverheadMS: dispatchMS,
            splitKAttention512MS: splitKMS)
    }

    private static func benchmarkSplitK512(metal: MetalExecutor) async throws -> Double {
        let kernels = try CompactGPUKernels(metal)
        let attention = try Attention(heads: 8, kvHeads: 2, width: 64)
        let budget = try MemoryBudget(bytes: 64 << 20)
        let kvLayer = try CompactGPUKVLayer(
            attention: attention, limit: 1024, window: nil, precision: .float16,
            metal: metal, budget: budget, initialCapacity: 600)
        let prefillRows = 520
        let kData = (0..<(prefillRows * attention.kvWidth)).map { sinf(Float($0 % 251) * 0.02) * 0.2 }
        let vData = (0..<(prefillRows * attention.kvWidth)).map { cosf(Float($0 % 257) * 0.02) * 0.2 }
        try kvLayer.importKV(keys: kData, values: vData, rows: prefillRows)

        let qPool = try metal.acquirePooledBuffer(bytes: attention.queryWidth * 2)
        let kPool = try metal.acquirePooledBuffer(bytes: attention.kvWidth * 2)
        let vPool = try metal.acquirePooledBuffer(bytes: attention.kvWidth * 2)
        let outPool = try metal.acquirePooledBuffer(bytes: attention.queryWidth * 2)
        memset(qPool.buffer.contents(), 0, attention.queryWidth * 2)
        memset(kPool.buffer.contents(), 0, attention.kvWidth * 2)
        memset(vPool.buffer.contents(), 0, attention.kvWidth * 2)

        func runOnce(pos: Int) async throws {
            let cmd = try metal.commandBuffer()
            var inFlight = [qPool, kPool, vPool, outPool]
            try kernels.encodeAttentionAndAppend(
                on: cmd, metal: metal, q: qPool.buffer, k: kPool.buffer, v: vPool.buffer,
                out: outPool.buffer, layerKV: kvLayer, attention: attention,
                start: pos, rows: 1, inFlight: &inFlight)
            for p in inFlight { p.markInFlight(on: cmd) }
            try await metal.finishAsync(cmd)
        }
        try await runOnce(pos: prefillRows)
        var samples = [Double]()
        for step in 0..<8 {
            let t0 = ContinuousClock.now
            try await runOnce(pos: prefillRows + step)
            samples.append(milliseconds(.now - t0))
        }
        return withExtendedLifetime((qPool, kPool, vPool, outPool)) { median(samples) }
    }

    private static func benchmarkModelDirectory(
        at directory: URL, sourceLabel: String, metal: MetalExecutor, options: Options
    ) async throws -> DeviceBenchmarkReport.ModelMetrics {
        // Measure cold load (quantization + `.aqpack` creation) and warm zero-copy `.aqpack` reload.
        let benchCacheDir = FileManager.default.temporaryDirectory.appending(
            path: "adaptive-bench-cache-\(UUID().uuidString)", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: benchCacheDir) }
        let benchCache = CompactWeightCache(directory: benchCacheDir)

        let loadStart = ContinuousClock.now
        let coldDecoder = try CompactDenseDecoder(
            at: directory, mode: options.weightMode, metal: metal, weightCache: benchCache)
        let loadMS = milliseconds(.now - loadStart)

        let decoder: CompactDenseDecoder
        let cachedLoadMS: Double?
        let weightCacheSpeedup: Double?
        if options.weightMode != .mappedFP16 {
            let warmStart = ContinuousClock.now
            let warmDecoder = try CompactDenseDecoder(
                at: directory, mode: options.weightMode, metal: metal, weightCache: benchCache)
            let warmMS = milliseconds(.now - warmStart)
            decoder = warmDecoder
            cachedLoadMS = warmMS
            weightCacheSpeedup = warmMS > 0 ? loadMS / warmMS : nil
        } else {
            decoder = coldDecoder
            cachedLoadMS = nil
            weightCacheSpeedup = nil
        }

        let pLen = min(options.promptTokens, max(1, decoder.context - 2))
        let maxNew = min(options.decodeSteps, max(1, decoder.context - pLen))
        let promptIDs = (0..<pLen).map { $0 % decoder.vocabSize }
        let prompt = Prompt(promptIDs, maximum: maxNew)

        // Warmup 1 step before timing.
        _ = try await decoder.generate(Prompt([promptIDs[0]], maximum: 2), kvPrecision: options.kvPrecision, gpuResident: true)

        let gpuSession = try decoder.session(precision: options.kvPrecision, gpuResident: true)
        let prefillStart = ContinuousClock.now
        var (tok, _) = try await gpuSession.prefillNextToken(prompt.tokens)
        let gpuPrefillMS = milliseconds(.now - prefillStart)
        var gpuTokens = [Int]()
        gpuTokens.reserveCapacity(prompt.maximum)
        var gpuDecodeMS = [Double]()
        for step in 0..<prompt.maximum {
            gpuTokens.append(tok)
            if decoder.stopTokens.contains(tok) || step + 1 == prompt.maximum { break }
            let t0 = ContinuousClock.now
            (tok, _) = try await gpuSession.decodeNextToken(tok)
            gpuDecodeMS.append(milliseconds(.now - t0))
        }
        let gpuTotalDecodeMS = gpuDecodeMS.reduce(0, +)
        let gpuTokPerSec = gpuDecodeMS.isEmpty || gpuTotalDecodeMS <= 0
            ? 0 : Double(gpuDecodeMS.count) / (gpuTotalDecodeMS / 1000.0)
        let gpuCBs = await gpuSession.gpuCommandBuffersSubmitted

        // Measure GPU-autonomous multi-token single-CB decode (zero CPU↔GPU round-trips).
        var autoTokPerSec: Double? = nil
        var autoCBs: Int? = nil
        if decoder.supportsAutonomousGPUDecode && prompt.maximum > 1 {
            let autoSession = try decoder.session(precision: options.kvPrecision, gpuResident: true)
            let (firstTok, _) = try await autoSession.prefillNextToken(prompt.tokens)
            var autoTokens = [firstTok]
            if !decoder.stopTokens.contains(firstTok) {
                let t0 = ContinuousClock.now
                let rest = try await autoSession.decodeTokensAutonomous(
                    firstToken: firstTok, maxAdditional: prompt.maximum - 1)
                let ms = milliseconds(.now - t0)
                autoTokens.append(contentsOf: rest)
                if !rest.isEmpty && ms > 0 {
                    autoTokPerSec = Double(rest.count) / (ms / 1000.0)
                }
            }
            autoCBs = await autoSession.gpuCommandBuffersSubmitted
            try require(
                autoTokens == gpuTokens,
                "autonomous GPU decode diverged from step-by-step GPU decode: auto=\(autoTokens) step=\(gpuTokens)")
        }

        // Measure zero-draft lossless suffix n-gram speculative decode (verified bit-exact).
        var specTokPerSec: Double? = nil
        var specTokensPerStep: Double? = nil
        if prompt.maximum > 2 {
            let specRes = try await decoder.generateSpeculativeLookup(
                prompt, maxDraftTokens: 7, kvPrecision: options.kvPrecision)
            try require(specRes.tokens == gpuTokens, "speculative lookup decode diverged from exact greedy decode")
            specTokPerSec = specRes.decodeTokensPerSecond
            specTokensPerStep = specRes.tokensPerTargetStep
        }

        // Measure B=16 multi-sequence batched decode sharing ONE weight read per step.
        var batchB16TPS: Double? = nil
        if options.weightMode != .mappedFP16 && decoder.supportsGPUResidentPipeline && prompt.maximum > 2 {
            let batchSize = 16
            let batchPromptLen = min(16, pLen)
            let batchMaxNew = min(16, maxNew)
            let batchPrompts = (0..<batchSize).map { b in
                (0..<batchPromptLen).map { (b * 7 + $0) % decoder.vocabSize }
            }
            if let batchRes = try? await decoder.generateBatch(
                prompts: batchPrompts, maxTokens: batchMaxNew, maxContext: min(decoder.context, batchPromptLen + batchMaxNew + 16))
            {
                batchB16TPS = batchRes.aggregateDecodeTokPerSec
            }
        }

        var cpuPrefillMS: Double? = nil
        var cpuDecodeMS: Double? = nil
        var cpuTokPerSec: Double? = nil
        var speedup: Double? = nil
        var exactMatch: Bool? = nil

        if options.compareCPUSync {
            let cpuGen = try await decoder.generate(prompt, kvPrecision: options.kvPrecision, gpuResident: false)
            let totalCPU = cpuGen.decodeMS.reduce(0, +)
            cpuPrefillMS = cpuGen.prefillMS
            cpuDecodeMS = totalCPU
            cpuTokPerSec = cpuGen.decodeMS.isEmpty || totalCPU <= 0
                ? 0 : Double(cpuGen.decodeMS.count) / (totalCPU / 1000.0)
            if gpuTotalDecodeMS > 0 && totalCPU > 0 {
                speedup = totalCPU / gpuTotalDecodeMS
            }
            exactMatch = (cpuGen.tokens == gpuTokens)
        }

        let modeString: String
        switch options.weightMode {
        case .mappedFP16: modeString = "mappedFP16"
        case .quantizedQ8(let g): modeString = "Q8(g=\(g))"
        case .quantizedQ4(let g): modeString = "Q4(g=\(g))"
        }

        return DeviceBenchmarkReport.ModelMetrics(
            source: sourceLabel,
            modelIdentity: decoder.identity,
            weightMode: modeString,
            kvPrecision: options.kvPrecision.rawValue,
            layers: decoder.layers,
            width: decoder.width,
            vocabSize: decoder.vocabSize,
            loadMS: loadMS,
            cachedLoadMS: cachedLoadMS,
            weightCacheLoadSpeedup: weightCacheSpeedup,
            residentWeightBytes: decoder.residentWeightBytes,
            mappedWeightBytes: decoder.mappedWeightBytes,
            zeroCopyProjections: decoder.zeroCopyProjectionCount,
            promptTokens: promptIDs.count,
            decodeSteps: gpuDecodeMS.count,
            gpuResidentPrefillMS: gpuPrefillMS,
            gpuResidentDecodeMS: gpuTotalDecodeMS,
            gpuResidentDecodeTokPerSec: gpuTokPerSec,
            gpuResidentCommandBuffers: gpuCBs,
            autonomousDecodeTokPerSec: autoTokPerSec,
            autonomousCommandBuffers: autoCBs,
            speculativeLookupTokPerSec: specTokPerSec,
            speculativeTokensPerStep: specTokensPerStep,
            batchedDecodeB16TokPerSec: batchB16TPS,
            cpuSyncPrefillMS: cpuPrefillMS,
            cpuSyncDecodeMS: cpuDecodeMS,
            cpuSyncDecodeTokPerSec: cpuTokPerSec,
            gpuResidentSpeedup: speedup,
            exactTokenMatch: exactMatch)
    }

    /// Creates a temporary multi-layer FP16 Safetensors Qwen2-architecture decoder
    /// (8 layers, hidden 256, intermediate 512, 8Q/2KV heads, vocab 1024) to
    /// benchmark the full end-to-end `CompactDenseDecoder` pipeline on any Apple
    /// Silicon device without external downloads.
    private static func benchmarkSyntheticTransformer(
        metal: MetalExecutor, options: Options
    ) async throws -> DeviceBenchmarkReport.ModelMetrics {
        let dir = FileManager.default.temporaryDirectory.appending(
            path: "adaptive-bench-synth-\(UUID().uuidString)", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: dir) }
        try writeSyntheticBenchmarkModel(to: dir, layers: 8, width: 256, intermediate: 512, vocab: 1024)
        return try await benchmarkModelDirectory(
            at: dir, sourceLabel: "synthetic-8L-256d-qwen2", metal: metal, options: options)
    }

    /// Writes a self-contained multi-layer FP16 Safetensors Qwen2-architecture
    /// decoder to `directory` so tests, CLI tools, and the iOS SwiftUI app can
    /// exercise the full zero-copy / Q4 / streaming / ChatSession pipeline offline.
    public static func writeSyntheticBenchmarkModel(
        to directory: URL, layers: Int = 8, width: Int = 256, intermediate: Int = 512, vocab: Int = 1024
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let heads = 8, kvHeads = 2, headDim = width / heads
        let kvWidth = kvHeads * headDim
        let config: [String: Any] = [
            "model_type": "qwen2",
            "hidden_act": "silu",
            "hidden_size": width,
            "intermediate_size": intermediate,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "vocab_size": vocab,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
            "eos_token_id": vocab - 1,
        ]
        try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted])
            .write(to: directory.appending(path: "config.json"))

        var vocabMap = [String: Int]()
        for i in 0..<(vocab - 1) { vocabMap["t\(i)"] = i }
        let tokenizer: [String: Any] = [
            "model": ["type": "WordLevel", "vocab": vocabMap],
            "pre_tokenizer": ["type": "Whitespace"],
            "added_tokens": [["id": vocab - 1, "content": "<|endoftext|>", "special": true]],
        ]
        try JSONSerialization.data(withJSONObject: tokenizer, options: [.prettyPrinted])
            .write(to: directory.appending(path: "tokenizer.json"))

        var entries = [(name: String, shape: [Int], data: Data)]()
        func addFP16(_ name: String, _ shape: [Int], scale: Float = 0.04, seed: Int) {
            let count = shape.reduce(1, *)
            var halves = [Float16](repeating: 0, count: count)
            var state = UInt64(bitPattern: Int64(seed)) &* 0x9E37_79B9_7F4A_7C15 ^ 0xBF58_476D_1CE4_E5B9
            for i in 0..<count {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                z = z ^ (z >> 31)
                let u = Float(z >> 40) / Float(1 << 24) * 2.0 - 1.0
                halves[i] = Float16(u * scale)
            }
            let bytes = halves.withUnsafeBytes { Data($0) }
            entries.append((name, shape, bytes))
        }
        func addOnes(_ name: String, _ count: Int) {
            let halves = [Float16](repeating: Float16(1.0), count: count)
            entries.append((name, [count], halves.withUnsafeBytes { Data($0) }))
        }
        func addZeros(_ name: String, _ count: Int) {
            let halves = [Float16](repeating: Float16(0.0), count: count)
            entries.append((name, [count], halves.withUnsafeBytes { Data($0) }))
        }

        addFP16("model.embed_tokens.weight", [vocab, width], scale: 0.12, seed: 1)
        addOnes("model.norm.weight", width)
        for l in 0..<layers {
            let p = "model.layers.\(l)."
            addOnes(p + "input_layernorm.weight", width)
            addOnes(p + "post_attention_layernorm.weight", width)
            addFP16(p + "self_attn.q_proj.weight", [width, width], seed: l * 11 + 2)
            addFP16(p + "self_attn.k_proj.weight", [kvWidth, width], seed: l * 11 + 3)
            addFP16(p + "self_attn.v_proj.weight", [kvWidth, width], seed: l * 11 + 4)
            addZeros(p + "self_attn.q_proj.bias", width)
            addZeros(p + "self_attn.k_proj.bias", kvWidth)
            addZeros(p + "self_attn.v_proj.bias", kvWidth)
            addFP16(p + "self_attn.o_proj.weight", [width, width], seed: l * 11 + 5)
            addFP16(p + "mlp.gate_proj.weight", [intermediate, width], seed: l * 11 + 6)
            addFP16(p + "mlp.up_proj.weight", [intermediate, width], seed: l * 11 + 7)
            addFP16(p + "mlp.down_proj.weight", [width, intermediate], seed: l * 11 + 8)
        }

        var header = [String: Any]()
        var offset = 0
        for item in entries {
            // Keep 4-byte alignment for zero-copy FP16 Metal buffer views.
            let padded = (item.data.count + 3) & ~3
            header[item.name] = [
                "dtype": "F16",
                "shape": item.shape,
                "data_offsets": [offset, offset + item.data.count],
            ]
            offset += padded
        }
        var headerJSON = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        // Pad header length + 8 so payload starts on a 4-byte boundary.
        while (8 + headerJSON.count) % 4 != 0 { headerJSON.append(0x20) }
        var file = Data()
        var headerLen = UInt64(headerJSON.count).littleEndian
        file.append(Data(bytes: &headerLen, count: 8))
        file.append(headerJSON)
        for item in entries {
            file.append(item.data)
            let pad = ((item.data.count + 3) & ~3) - item.data.count
            if pad > 0 { file.append(Data(repeating: 0, count: pad)) }
        }
        try file.write(to: directory.appending(path: "model.safetensors"))
    }
}
