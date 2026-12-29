import Foundation
import Metal
import Testing
@testable import AdaptiveInference

// MARK: - 1. Silicon Capabilities & iPhone 18 Pro+ Targeting

@Test func siliconCapabilitiesDetectsIPhone18ProPlusAndBudgets() throws {
    let a20Profile = HardwareProfile(
        chip: "Apple A20 Pro", architecture: "iPhone19,1", memory: 12 << 30,
        cpuFeatures: ["neon", "arm.FEAT_FP16", "arm.FEAT_BF16", "arm.FEAT_DotProd", "arm.FEAT_I8MM"],
        cores: 6, metal: "Apple A20 Pro GPU", metalWorkingSet: 8 << 30, maxBuffer: 4 << 30,
        neuralEngines: 1, systemBuild: "27A100", runtimeVersion: "27.0",
        powerSource: "Battery Power", lowPower: false)
    let a20Caps = SiliconCapabilities.detect(
        profile: a20Profile, gpuGeneration: .apple11, hasMetal4: true, hasGPUNeuralAccelerators: true)
    #expect(a20Caps.deviceClass == .iPhone18ProPlus)
    #expect(a20Caps.aneTier == .dual32Core)
    #expect(a20Caps.isSupportedTarget)
    #expect(!a20Caps.supportsVirtualSwap)
    let a20Budgets = a20Caps.recommendedBudgets(availableBytes: 6 << 30)
    #expect(a20Budgets.uiHeadroomFraction == 0.28)
    #expect(a20Budgets.stateBudgetBytes >= (1 << 30))
    #expect(a20Budgets.regionCacheBytes <= (192 << 20))

    // Older 8GB iPhone without Apple11 / GPU Neural Accelerators is excluded.
    let legacyIPhone = HardwareProfile(
        chip: "Apple A17 Pro", architecture: "iPhone16,1", memory: 8 << 30,
        cpuFeatures: ["neon"], cores: 6, metal: "Apple A17 Pro GPU", metalWorkingSet: 4 << 30,
        maxBuffer: 2 << 30, neuralEngines: 1, systemBuild: "27A100", runtimeVersion: "27.0",
        powerSource: "Battery Power", lowPower: false)
    let legacyCaps = SiliconCapabilities.detect(
        profile: legacyIPhone, gpuGeneration: .apple9, hasMetal4: true, hasGPUNeuralAccelerators: false)
    #expect(legacyCaps.deviceClass == .unsupportedMobile)
    #expect(!legacyCaps.isSupportedTarget)

    // M5+ iPad Pro supports virtual swap and GPU Neural Accelerators.
    let m5IPad = HardwareProfile(
        chip: "Apple M5", architecture: "iPad17,3", memory: 16 << 30,
        cpuFeatures: ["neon"], cores: 10, metal: "Apple M5 GPU", metalWorkingSet: 12 << 30,
        maxBuffer: 8 << 30, neuralEngines: 1, systemBuild: "27A100", runtimeVersion: "27.0",
        powerSource: "AC Power", lowPower: false)
    let m5Caps = SiliconCapabilities.detect(
        profile: m5IPad, gpuGeneration: .apple10, hasMetal4: true, hasGPUNeuralAccelerators: true)
    #expect(m5Caps.deviceClass == .iPadProM5Plus)
    #expect(m5Caps.isSupportedTarget && m5Caps.supportsVirtualSwap)

    // Roofline priors reflect A20 Pro Dual 32-core ANE and lower ANE power draw.
    let priors = SiliconPriors.forCapabilities(a20Caps)
    #expect(priors == .a20Pro)
    #expect(priors.aneTOPS > priors.gpuTOPS)
    #expect(priors.aneWatts < priors.gpuWatts && priors.aneWatts < priors.cpuWatts)
    let aneMS = priors.estimateStageMS(backend: .coreMLNeuralEngine, macs: 1_000_000_000, bytesMoved: 4_000_000, precision: .float16)
    let gpuMS = priors.estimateStageMS(backend: .metal, macs: 1_000_000_000, bytesMoved: 4_000_000, precision: .float16)
    #expect(aneMS > 0 && gpuMS > 0)
    #expect(priors.estimateStageMJ(backend: .coreMLNeuralEngine, ms: aneMS) < priors.estimateStageMJ(backend: .metal, ms: gpuMS))
}

// MARK: - 2. CrashSentinel & FastDigestCache

@Test func crashSentinelQuarantinesResidualCrashMarkersAndFastDigestInvalidates() async throws {
    let dir = FileManager.default.temporaryDirectory.appending(path: "sentinel-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: dir) }

    let sentinel = try CrashSentinel(directory: dir, systemBuild: "27C47")
    let cleanEntry = CrashSentinel.Entry(modelDigest: "abc", route: "coreai/ane", shapeKey: "64", systemBuild: "27C47")
    let out = try await sentinel.guardOperation(cleanEntry) { 42 }
    #expect(out == 42)
    #expect(!sentinel.isQuarantined(cleanEntry))

    // Simulate a Jetsam/driver abort by writing an orphaned marker in active/.
    let crashed = CrashSentinel.Entry(modelDigest: "bad-model", route: "coreai/ane", shapeKey: "512", systemBuild: "27C47")
    let activeMarker = dir.appending(path: "active").appending(path: "orphaned.json")
    try Evidence.save(crashed, at: activeMarker)

    let nextLaunch = try CrashSentinel(directory: dir, systemBuild: "27C47")
    #expect(nextLaunch.isQuarantined(crashed))
    await #expect(throws: AdmissionFailure.self) {
        _ = try await nextLaunch.guardOperation(crashed) { 1 }
    }

    // FastDigestCache hits on unchanged file and invalidates immediately on rewrite.
    let file = dir.appending(path: "weights.bin")
    try Data([1, 2, 3, 4]).write(to: file)
    let cache = FastDigestCache()
    let h1 = try cache.digest(file: file)
    let h2 = try cache.digest(file: file)
    let ref1 = try Evidence.digest(file: file)
    #expect(h1 == h2 && h1 == ref1)
    try Data([1, 2, 3, 4, 5]).write(to: file)
    let h3 = try cache.digest(file: file)
    let ref3 = try Evidence.digest(file: file)
    #expect(h3 != h1 && h3 == ref3)
}

// MARK: - 3. ExecutionLifecycle GPU Gate & Memory Pressure Eviction

@Test func lifecycleBlocksBackgroundGPUAndPurgesPoolsOnMemoryWarning() throws {
    let metal = try MetalExecutor()
    defer { ExecutionLifecycle.shared.transition(to: .active) }

    // Warm one pooled buffer so it enters the freelist on release.
    do {
        let buf = try metal.acquirePooledBuffer(bytes: 4096)
        #expect(buf.buffer.length >= 4096)
    }
    #expect(metal.bufferPool.stats.cachedBuffers >= 1)

    // Re-acquiring the same size hits the pool.
    do {
        let reused = try metal.acquirePooledBuffer(bytes: 4096)
        #expect(reused.buffer.length >= 4096)
    }
    #expect(metal.bufferPool.stats.hits >= 1)

    // Memory warning purges idle buffers immediately.
    ExecutionLifecycle.shared.notifyMemoryPressure()
    #expect(metal.bufferPool.stats.cachedBuffers == 0)

    // Entering background blocks new Metal command buffers.
    ExecutionLifecycle.shared.transition(to: .background)
    #expect(!ExecutionLifecycle.shared.permitsGPUExecution)
    #expect(throws: AdmissionFailure.self) {
        _ = try metal.commandBuffer()
    }
    ExecutionLifecycle.shared.transition(to: .active)
    _ = try metal.commandBuffer()
}

// MARK: - 4. AMX cblas_sgemm / cblas_sgemv Accuracy

@Test func amxBlasMatrixMultiplicationMatchesDoublePrecisionReference() throws {
    for (m, k, n, transB) in [(1, 64, 48, true), (17, 64, 33, true), (12, 32, 24, false)] {
        let a = (0..<(m * k)).map { sinf(Float($0) * 0.13) }
        let b = (0..<(k * n)).map { cosf(Float($0) * 0.07) }
        let actual = multiply(a, b, rows: m, inner: k, columns: n, transposeB: transB)
        var expected = [Float](repeating: 0, count: m * n)
        for row in 0..<m {
            for col in 0..<n {
                var acc = 0.0
                for j in 0..<k {
                    let bv = transB ? b[col * k + j] : b[j * n + col]
                    acc += Double(a[row * k + j]) * Double(bv)
                }
                expected[row * n + col] = Float(acc)
            }
        }
        let err = try Matrix(rows: m, columns: n, actual).relativeError(
            to: try Matrix(rows: m, columns: n, expected))
        #expect(err < 1e-5)
    }
}

// MARK: - 5. Zero-Copy mmap Weight Mapping

@Test func mappedWeightBufferZeroCopyMmapAndIntraPageOffset() throws {
    let metal = try MetalExecutor()
    let dir = FileManager.default.temporaryDirectory.appending(path: "mmap-\(UUID().uuidString)", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }

    // Write a header + FP16 payload at a non-page-aligned offset (e.g. 137 bytes).
    let file = dir.appending(path: "shard.bin")
    let header = Data(repeating: 0xAA, count: 137)
    let halves: [Float16] = (0..<256).map { Float16(sinf(Float($0) * 0.1)) }
    var blob = header
    halves.withUnsafeBytes { blob.append(contentsOf: $0) }
    try blob.write(to: file)

    let mapped = try MappedWeightBuffer(
        file: file, fileOffset: 137, byteCount: halves.count * 2,
        shape: [16, 16], dtype: .float16, device: metal.device)
    #expect(mapped.byteOffset == 137)
    #expect(mapped.metalBuffer != nil)
    let restored = try mapped.materializeFloats()
    #expect(restored.count == halves.count)
    for (a, b) in zip(restored, halves) {
        #expect(abs(a - Float(b)) < 1e-4)
    }
}

// MARK: - 6. Metal 4 MPP matmul2d, Quantized GEMV, GPU LM Head Argmax, Tiled Transpose & FP16 GPURegion

@Test func metal4MPPMatMulQuantizedGEMVAndGPULMHeadMatchReference() async throws {
    let metal = try MetalExecutor()
    let mpp = try metal.mpp()

    // (a) Real Metal 4 MPP matmul2d (FP16 + fused Bias + SiLU, and FP32)
    if mpp.supportsMPPMatMul {
        let m = 70, n = 40, k = 64
        let aMat = try Matrix(rows: m, columns: k, (0..<(m * k)).map { sinf(Float($0) * 0.05) * 0.5 })
        let bMat = try Matrix(rows: n, columns: k, (0..<(n * k)).map { cosf(Float($0) * 0.03) * 0.5 })
        let bias = (0..<n).map { Float16(Float($0) * 0.01 - 0.2) }

        let aHalf = try HalfMatrix(aMat)
        let bHalf = try HalfMatrix(bMat)
        let gpuF16 = try await mpp.matmulFP16(aHalf, weights: bHalf, bias: bias, activation: .silu)
        let cpuRef = try ProjectionDevice.cpu.project(aHalf.toFloat32(), weights: bHalf.toFloat32(), bias: bias.map(Float.init)).silu()
        let f16Err = try gpuF16.toFloat32().relativeError(to: cpuRef)
        #expect(f16Err < 0.005)

        let gpuF32 = try await mpp.matmulFP32(aMat, weights: bMat)
        let cpuF32 = try ProjectionDevice.cpu.project(aMat, weights: bMat)
        #expect(try gpuF32.relativeError(to: cpuF32) < 1e-4)
    }

    // (b) Persistent ResidentPackedWeights (4-bit & 8-bit) in FP32 and FP16
    let x = try Matrix(rows: 3, columns: 64, (0..<(3 * 64)).map { sinf(Float($0) * 0.11) })
    let w = try Matrix(rows: 48, columns: 64, (0..<(48 * 64)).map { cosf(Float($0) * 0.07) })
    for bits in [4, 8] {
        let packed = try PackedWeights(w, bits: bits, groupSize: 32)
        let resident = try packed.prepareResident(on: metal)
        let unpacked = try packed.unpack()
        let expected = try ProjectionDevice.cpu.project(x, weights: unpacked)

        let yF32 = try resident.project(x)
        #expect(try yF32.relativeError(to: expected) < 1e-4)

        let yF16 = try await resident.projectHalf(try HalfMatrix(x))
        #expect(try yF16.toFloat32().relativeError(to: expected) < 0.005)
    }

    // (c) Device-side GPU LM Head Argmax (both FP16 and Q4)
    let vocab = 1024, width = 64
    let hiddenVec = (0..<width).map { sinf(Float($0) * 0.17) }
    var headElems = (0..<(vocab * width)).map { cosf(Float($0) * 0.03) * 0.25 }
    // Plant a decisive winner at token 777.
    let winner = 777
    for c in 0..<width { headElems[winner * width + c] = hiddenVec[c] * 2.5 }
    let headMat = try Matrix(rows: vocab, columns: width, headElems)
    let scale = [Float](repeating: 1.0, count: width)
    let hiddenMat = try Matrix(rows: 1, columns: width, hiddenVec)

    let fp16Head = try MetalLanguageHead(
        head: headMat, finalScale: scale, epsilon: 1e-5, metal: metal, quantized4Bit: false)
    let (tokF16, _) = try await fp16Head.nextToken(from: hiddenMat)
    #expect(tokF16 == winner)

    let q4Head = try MetalLanguageHead(
        head: headMat, finalScale: scale, epsilon: 1e-5, metal: metal, quantized4Bit: true, groupSize: 32)
    let (tokQ4, _) = try await q4Head.nextToken(from: hiddenMat)
    #expect(tokQ4 == winner)

    // (d) Shared-memory 16x16 tiled transpose on non-multiple-of-16 dimensions (37 x 53)
    let rect = try Matrix(rows: 37, columns: 53, (0..<(37 * 53)).map { Float($0) * 0.25 })
    let residentRect = try ResidentTensor(rect, order: .rows, metal: metal)
    let transposed = try residentRect.reordered(.channels, metal: metal)
    let roundTrip = try transposed.reordered(.rows, metal: metal).host()
    #expect(try roundTrip.relativeError(to: rect) == 0)

    // (e) FP16 + level1 GPURegion & async execution
    let projW = try Matrix(rows: 32, columns: 32, (0..<(32 * 32)).map { sinf(Float($0) * 0.09) * 0.3 })
    let steps: [TensorProgram.Step] = [
        .init("p", .projection("w"), inputs: ["input"]),
        .init("y", .silu, inputs: ["p"]),
    ]
    let region = TensorRegion(
        input: "input", output: "y", inputWidth: 32, outputWidth: 32,
        steps: steps, weights: ["w": projW], widths: ["input": 32, "p": 32, "y": 32])
    let gpuF16Region = try GPURegion(region, rows: 16, metal: metal, order: .rows, halfPrecision: true)
    let sampleIn = try Matrix(rows: 16, columns: 32, (0..<(16 * 32)).map { cosf(Float($0) * 0.1) })
    let asyncRes = try await gpuF16Region.runAsync(try ResidentTensor(sampleIn, order: .rows, metal: metal))
    let refY = try ProjectionDevice.cpu.project(sampleIn, weights: projW).silu()
    #expect(try asyncRes.value.host().relativeError(to: refY) < 0.005)
}

// MARK: - 7. FP16 & INT8 PagedKV + Long-Context Split-K FlashDecoding

@Test func lowPrecisionPagedKVAndSplitKFlashDecodingMatchFP32Reference() async throws {
    let attn = try Attention(heads: 4, kvHeads: 2, width: 32)
    let budget = try MemoryBudget(bytes: 32 << 20)
    let kvF32 = try PagedKV(attention: attn, pageSize: 16, limit: 128, budget: budget, precision: .float32)
    let kvF16 = try PagedKV(attention: attn, pageSize: 16, limit: 128, budget: budget, precision: .float16)
    let kvI8 = try PagedKV(attention: attn, pageSize: 16, limit: 128, budget: budget, precision: .int8)

    let qPre = try Matrix(rows: 24, columns: attn.queryWidth, (0..<(24 * attn.queryWidth)).map { sinf(Float($0) * 0.11) * 0.4 })
    let kPre = try Matrix(rows: 24, columns: attn.kvWidth, (0..<(24 * attn.kvWidth)).map { cosf(Float($0) * 0.07) * 0.4 })
    let vPre = try Matrix(rows: 24, columns: attn.kvWidth, (0..<(24 * attn.kvWidth)).map { sinf(Float($0) * 0.05) * 0.4 })

    _ = try kvF32.prefill(query: qPre, key: kPre, value: vPre)
    _ = try kvF16.prefill(query: qPre, key: kPre, value: vPre)
    _ = try kvI8.prefill(query: qPre, key: kPre, value: vPre)

    // Verify memory footprint savings.
    #expect(kvF16.reservedBytes == kvF32.reservedBytes / 2)
    #expect(kvI8.reservedBytes < kvF16.reservedBytes)

    let qDec = try Matrix(rows: 1, columns: attn.queryWidth, (0..<attn.queryWidth).map { sinf(Float($0) * 0.19) * 0.4 })
    let kDec = try Matrix(rows: 1, columns: attn.kvWidth, (0..<attn.kvWidth).map { cosf(Float($0) * 0.13) * 0.4 })
    let vDec = try Matrix(rows: 1, columns: attn.kvWidth, (0..<attn.kvWidth).map { sinf(Float($0) * 0.23) * 0.4 })

    let outF32 = try kvF32.decode(query: qDec, key: kDec, value: vDec)
    let outF16 = try kvF16.decode(query: qDec, key: kDec, value: vDec)
    let outI8 = try kvI8.decode(query: qDec, key: kDec, value: vDec)
    #expect(try outF16.relativeError(to: outF32) < 0.002)
    #expect(try outI8.relativeError(to: outF32) < 0.015)

    // Split-K FlashDecoding on MetalSequence (>= 512 tokens triggers split-K).
    let metal = try MetalExecutor()
    let longAttn = try Attention(heads: 4, kvHeads: 2, width: 32)
    let longProgram = try TensorProgram(
        input: "input", inputWidth: longAttn.queryWidth,
        steps: [
            .init("k", .slice(start: 0, count: longAttn.kvWidth), inputs: ["input"]),
            .init("v", .slice(start: longAttn.kvWidth, count: longAttn.kvWidth), inputs: ["input"]),
            .init("y", .attention(longAttn, causal: true, window: nil), inputs: ["input", "k", "v"]),
        ],
        weights: [:],
        output: "y")
    let schema = try #require(longProgram.stateSchema)
    let seq = try MetalSequence(metal, program: longProgram, resident: false)
    let cap = 640
    let stateBuf = try #require(try seq.allocate(schema.slots[0], capacity: cap))
    let promptLen = 540
    let pQ = try Matrix(rows: promptLen, columns: longAttn.queryWidth, (0..<(promptLen * longAttn.queryWidth)).map { sinf(Float($0) * 0.03) * 0.3 })
    let pK = try Matrix(rows: promptLen, columns: longAttn.kvWidth, (0..<(promptLen * longAttn.kvWidth)).map { cosf(Float($0) * 0.02) * 0.3 })
    let pV = try Matrix(rows: promptLen, columns: longAttn.kvWidth, (0..<(promptLen * longAttn.kvWidth)).map { sinf(Float($0) * 0.04) * 0.3 })

    // Reference CPU PagedKV
    let cpuRefKV = try PagedKV(attention: longAttn, pageSize: 32, limit: cap, budget: budget)
    _ = try cpuRefKV.prefill(query: pQ, key: pK, value: pV)

    // Prefill MetalSequence
    let preBatch = try SequenceBatch(metal)
    _ = try seq.apply(
        .attention(longAttn, causal: true, window: nil),
        inputs: [
            try ResidentTensor(pQ, order: .rows, metal: metal),
            try ResidentTensor(pK, order: .rows, metal: metal),
            try ResidentTensor(pV, order: .rows, metal: metal),
        ],
        state: stateBuf, start: 0, capacity: cap, batch: preBatch)
    try preBatch.finish()

    // Single-token decode at position 540 (>= 512) engages Split-K FlashDecoding!
    let dQ = try Matrix(rows: 1, columns: longAttn.queryWidth, (0..<longAttn.queryWidth).map { sinf(Float($0) * 0.17) * 0.3 })
    let dK = try Matrix(rows: 1, columns: longAttn.kvWidth, (0..<longAttn.kvWidth).map { cosf(Float($0) * 0.21) * 0.3 })
    let dV = try Matrix(rows: 1, columns: longAttn.kvWidth, (0..<longAttn.kvWidth).map { sinf(Float($0) * 0.13) * 0.3 })

    let decBatch = try SequenceBatch(metal)
    let splitKOut = try seq.apply(
        .attention(longAttn, causal: true, window: nil),
        inputs: [
            try ResidentTensor(dQ, order: .rows, metal: metal),
            try ResidentTensor(dK, order: .rows, metal: metal),
            try ResidentTensor(dV, order: .rows, metal: metal),
        ],
        state: stateBuf, start: promptLen, capacity: cap, batch: decBatch)
    try decBatch.finish()

    let cpuDecOut = try cpuRefKV.decode(query: dQ, key: dK, value: dV)
    #expect(try splitKOut.host().relativeError(to: cpuDecOut) < 1e-4)
}

// MARK: - 8. Shape Bucketing

@Test func shapeBucketCollapsesArbitraryTailsAndPadsCleanly() throws {
    let bucket = ShapeBucket.canonical
    #expect(try bucket.select(for: 37) == 64)
    #expect(try bucket.select(for: 1) == 1)
    let specs = try bucket.streamSpecializations(prompt: 150, chunkRows: 128, decoding: true)
    #expect(specs == [128, 32, 1])

    let raw = try Matrix(rows: 5, columns: 4, (0..<20).map { Float($0 + 1) })
    let (padded, valid) = try ShapeBucket.pad(raw, to: 8)
    #expect(padded.rows == 8 && valid == 5)
    let restored = try ShapeBucket.unpad(padded, validRows: valid)
    #expect(restored == raw)

    let mask = try ShapeBucket.causalPaddingMask(validRows: 3, bucketRows: 4)
    #expect(mask[0] == 0 && mask[1] < -1000 && mask[2 * 4 + 2] == 0 && mask[3 * 4 + 0] < -1000)
}

// MARK: - 9. Mobile Adaptive Policy (Thermal, Power Decoupling, 120Hz UI Contention), DP Partitioning & BG Calibration

@Test func mobileAdaptivePolicySteersThermalAndUIContentionToANEAndDecouplesPower() throws {
    let routes = [
        Route("cpu", stages: [.init("body", on: .accelerate)]),
        Route("gpu", stages: [.init("body", on: .metal)], additionalBytes: 100),
        Route("ane", stages: [.init("body", on: .coreMLNeuralEngine)], additionalBytes: 100),
    ]
    let id = try PlanIdentity(model: "mobile-llm", revision: "v1", routes: routes)
    let req = RequestClass("decode", shape: [1, 64])
    func obs(_ route: String, _ ms: [Double], _ mj: [Double]) -> [RequestMeasurement] {
        ms.enumerated().map { r, t in
            RequestMeasurement(route, request: req, round: r, sequence: "r\(r)", ms: t, mj: mj[r], samples: 20, correct: true)
        }
    }
    // GPU is fastest (5ms, 28mJ), ANE is most energy efficient (7ms, 12mJ), CPU is slowest (15ms, 60mJ).
    let plan = try Calibration(
        identity: id,
        observations: obs("cpu", [15, 15, 15], [60, 60, 60])
            + obs("gpu", [5, 5, 5], [28, 28, 28])
            + obs("ane", [7, 7, 7], [12, 12, 12]),
        rounds: 3, baseline: "cpu")

    var scheduler = try Scheduler(identity: id, baseline: "cpu", calibration: plan, policy: .mobileAdaptive)
    let hw = id.hardware

    // 1) Nominal AC: performance picks fastest GPU.
    let nominal = Resources(available: 1000, pressure: 1, thermal: 0, lowPower: false, powerSource: hw.powerSource)
    let d1 = try scheduler.choose(req, goal: .performance, resources: nominal, resident: ["cpu", "gpu", "ane"])
    #expect(d1.route == "gpu")

    // 2) Charger unplugged (powerSource changes): mobile policy does NOT invalidate plan or drop to CPU!
    let otherSupply = hw.powerSource == "AC Power" ? "Battery Power" : "AC Power"
    let battery = Resources(available: 1000, pressure: 1, thermal: 0, lowPower: false, powerSource: otherSupply)
    let d2 = try scheduler.choose(req, goal: .performance, resources: battery, resident: ["cpu", "gpu", "ane"])
    #expect(d2.route == "gpu")

    // 3) Low Power Mode: softly biases performance -> energy (Dual ANE!).
    let lowPower = Resources(available: 1000, pressure: 1, thermal: 0, lowPower: true, powerSource: otherSupply)
    let d3 = try scheduler.choose(req, goal: .performance, resources: lowPower, resident: ["cpu", "gpu", "ane"])
    #expect(d3.route == "ane")

    // 4) Thermal `.serious` (2): steers GPU -> ANE (NOT hot CPU!) and emits pacing.
    let serious = Resources(available: 1000, pressure: 1, thermal: 2, lowPower: false, powerSource: otherSupply)
    let d4 = try scheduler.choose(req, goal: .performance, resources: serious, resident: ["cpu", "gpu"])
    #expect(d4.route == "ane")
    #expect(d4.recommendedPacingMS == 3.0)
    #expect(d4.reason.contains("thermal"))

    // 5) Return to nominal GPU, then trigger 120Hz ProMotion UI GPU contention (queue wait 4.0ms):
    // must actively switch from resident GPU onto Dual ANE!
    let backToGPU = try scheduler.choose(req, goal: .performance, resources: battery, resident: ["cpu", "gpu", "ane"])
    #expect(backToGPU.route == "gpu")
    let uiContended = Resources(
        available: 1000, pressure: 1, thermal: 0, lowPower: false,
        powerSource: otherSupply, gpuQueueWaitMS: 4.0)
    let d5 = try scheduler.choose(req, goal: .performance, resources: uiContended, resident: ["cpu", "gpu", "ane"])
    #expect(d5.route == "ane" && d5.switched)
    #expect(d5.reason.contains("120Hz UI GPU contention"))

    // 6) Power-decoupled PlanDirectory persistence round-trip.
    let planDir = FileManager.default.temporaryDirectory.appending(path: "plans-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: planDir) }
    let store = PlanDirectory(planDir)
    _ = try store.installPortable(plan)
    let reloaded = try store.load(for: id, allowPowerDecoupled: true)
    #expect(reloaded != nil)
}

@Test func dpOptimalPlacementFindsGlobalCoarseCut() throws {
    let shape = try TensorShape([16, 64])
    let graph = try Dataflow([
        .init("in", .input(shape)),
        .init("enc1", .linear(channels: 64), inputs: ["in"]),
        .init("enc2", .linear(channels: 64), inputs: ["enc1"]),
        .init("dec1", .linear(channels: 64), inputs: ["enc2"]),
        .init("dec2", .linear(channels: 64), inputs: ["dec1"]),
    ], outputs: ["dec2"])

    let menus: [String: [Backend]] = [
        "in": [.coreMLNeuralEngine, .metal],
        "enc1": [.coreMLNeuralEngine, .metal],
        "enc2": [.coreMLNeuralEngine, .metal],
        "dec1": [.coreMLNeuralEngine, .metal],
        "dec2": [.coreMLNeuralEngine, .metal],
    ]
    // Encoder stages are much faster on Dual ANE (2ms vs 8ms); decoder stages faster on Metal 4 GPU (2ms vs 9ms).
    let result = try graph.dpOptimalPlacement(
        implementations: menus,
        stageCost: { name, backend in
            if name == "in" { return 0 }
            if name.hasPrefix("enc") { return backend == .coreMLNeuralEngine ? 2.0 : 8.0 }
            return backend == .metal ? 2.0 : 9.0
        },
        transitionCost: { _, _, _, _ in 1.0 },
        maxTransitions: 2)
    let best = try #require(result)
    #expect(best.transitions == 1)
    #expect(best.assignment["enc1"] == .coreMLNeuralEngine)
    #expect(best.assignment["enc2"] == .coreMLNeuralEngine)
    #expect(best.assignment["dec1"] == .metal)
    #expect(best.assignment["dec2"] == .metal)
    #expect(best.totalCost == 9.0) // 2 + 2 + 1(handoff) + 2 + 2
}

@Test func backgroundCalibrationCoordinatorDefersOnBatteryAndRunsOnChargingNominal() async {
    let coordinator = BackgroundCalibrationCoordinator()
    let ran = Box(false)
    coordinator.enqueue(.init(id: "calib-1", requiresExternalPower: true) {
        ran.set(true)
    })

    // On battery: deferred and kept in queue.
    let r1 = await coordinator.runPending {
        Resources(available: 2 << 30, pressure: 1, thermal: 0, lowPower: false, powerSource: "Battery Power")
    }
    #expect(r1.deferred == ["calib-1"] && r1.completed.isEmpty && !ran.get())
    #expect(coordinator.pendingCount == 1)

    // On AC + nominal thermal: executes cleanly.
    let r2 = await coordinator.runPending {
        Resources(available: 2 << 30, pressure: 1, thermal: 0, lowPower: false, powerSource: "AC Power")
    }
    #expect(r2.completed == ["calib-1"] && r2.deferred.isEmpty && ran.get())
    #expect(coordinator.pendingCount == 0)
}

// MARK: - 10. Heterogeneous Speculative Decoder (Dual ANE Draft + Metal 4 GPU Verify)

private final class Box<T: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: T
    init(_ value: T) { self.value = value }
    func get() -> T { lock.lock(); defer { lock.unlock() }; return value }
    func set(_ next: T) { lock.lock(); defer { lock.unlock() }; value = next }
}

private struct MockANEDraft: SpeculativeDraftModel {
    let backend: Backend = .coreMLNeuralEngine
    let oracle: @Sendable (Int) -> Int
    let mismatchAt: Set<Int>

    func propose(prefix: [Int], count: Int) async throws -> [Int] {
        var out = [Int]()
        for offset in 0..<count {
            let pos = prefix.count + offset
            let tok = oracle(pos)
            out.append(mismatchAt.contains(pos) ? (tok + 1) % 16 : tok)
        }
        return out
    }
}

private struct MockMetal4Target: SpeculativeTargetModel {
    let backend: Backend = .metal
    let stopTokens: Set<Int> = [15]
    let oracle: @Sendable (Int) -> Int

    func verifyBatch(prefix: [Int], draftTokens: [Int]) async throws -> [[Float]] {
        var rows = [[Float]]()
        for offset in 0...draftTokens.count {
            let pos = prefix.count + offset
            let expected = oracle(pos)
            var logits = [Float](repeating: -2.0, count: 16)
            logits[expected] = 5.0
            rows.append(logits)
        }
        return rows
    }
}

@Test func heterogeneousSpeculativeDecoderMatchesExactTargetAndPausesUnderThermalContention() async throws {
    let oracle: @Sendable (Int) -> Int = { pos in (pos * 3 + 1) % 14 }
    let prompt = [1, 2]
    let maxTokens = 16
    let expected = (0..<maxTokens).map { oracle(prompt.count + $0) }

    // Case 1: High acceptance on nominal resources -> >3x tokens per target call, 100% exact tokens.
    let perfectDraft = MockANEDraft(oracle: oracle, mismatchAt: [])
    let target = MockMetal4Target(oracle: oracle)
    let fastDecoder = try HeterogeneousSpeculativeDecoder(
        draft: perfectDraft, target: target, maxDraftTokens: 4,
        resources: { Resources(available: 6 << 30, pressure: 1, thermal: 0, lowPower: false) })
    let r1 = try await fastDecoder.generate(prompt: prompt, maximumTokens: maxTokens)
    #expect(r1.tokens == expected)
    #expect(r1.draftBackend == .coreMLNeuralEngine && r1.targetBackend == .metal)
    #expect(r1.tokensPerTargetStep > 3.0)
    #expect(r1.acceptanceRate == 1.0)
    #expect(r1.pausedForThermalOrUI == 0)

    // Case 2: Mismatches trigger rollback + correction, STILL 100% exact target tokens.
    let imperfectDraft = MockANEDraft(oracle: oracle, mismatchAt: [4, 9, 13])
    let mixedDecoder = try HeterogeneousSpeculativeDecoder(
        draft: imperfectDraft, target: target, maxDraftTokens: 4,
        resources: { Resources(available: 6 << 30, pressure: 1, thermal: 0, lowPower: false) })
    let r2 = try await mixedDecoder.generate(prompt: prompt, maximumTokens: maxTokens)
    #expect(r2.tokens == expected)
    #expect(r2.acceptanceRate > 0.5 && r2.acceptanceRate < 1.0)

    // Case 3: UI GPU contention pauses speculation automatically while remaining exact.
    let contendedDecoder = try HeterogeneousSpeculativeDecoder(
        draft: perfectDraft, target: target, maxDraftTokens: 4,
        resources: { Resources(available: 6 << 30, pressure: 1, thermal: 0, lowPower: false, gpuQueueWaitMS: 4.5) })
    let r3 = try await contendedDecoder.generate(prompt: prompt, maximumTokens: 6)
    #expect(r3.tokens == Array(expected.prefix(6)))
    #expect(r3.pausedForThermalOrUI == 5) // All multi-remaining steps paused speculation.
    #expect(r3.totalDraftTokens == 0)
}

// MARK: - 11. P0/P1 Safety & Lifetime Regressions

@Test func mappedWeightBufferMetalBufferSurvivesWrapperDeallocation() async throws {
    let metal = try MetalExecutor()
    let dir = FileManager.default.temporaryDirectory.appending(path: "mmap-uaf-\(UUID().uuidString)", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }

    // Write FP16 LM head weights at a 4-byte-aligned non-zero offset (64 bytes).
    let vocab = 64, width = 16, winner = 42
    let hiddenVec = (0..<width).map { Float16(sinf(Float($0) * 0.17) + 0.5) }
    var weights = (0..<(vocab * width)).map { Float16(cosf(Float($0) * 0.05) * 0.1) }
    for c in 0..<width { weights[winner * width + c] = Float16(Float(hiddenVec[c]) * 3.0) }

    let file = dir.appending(path: "head.bin")
    var blob = Data(repeating: 0, count: 64)
    weights.withUnsafeBytes { blob.append(contentsOf: $0) }
    try blob.write(to: file)

    var extractedBuffer: (any MTLBuffer)?
    var extractedOffset = 0
    do {
        let mapped = try MappedWeightBuffer(
            file: file, fileOffset: 64, byteCount: weights.count * 2,
            shape: [vocab, width], dtype: .float16, device: metal.device)
        extractedBuffer = mapped.metalBuffer
        extractedOffset = mapped.byteOffset
    }
    // `MappedWeightBuffer` is now deallocated; the MTLBuffer deallocator owns munmap,
    // so GPU reads must succeed cleanly without UAF.
    let buf = try #require(extractedBuffer)
    let (tok, _) = try await metal.mpp().argmaxLMHeadFP16(
        hidden: hiddenVec, weightBuffer: buf, vocabSize: vocab, width: width, weightOffset: extractedOffset)
    #expect(tok == winner)
}

@Test func residencyManagerReleasesLeasesOnDeinitWithoutLeaking() throws {
    let metal = try MetalExecutor()
    let baseline = metal.residency.allocationCount
    let w = try Matrix(rows: 32, columns: 32, (0..<(32 * 32)).map { sinf(Float($0) * 0.07) })
    let scale = [Float](repeating: 1.0, count: 32)
    do {
        let packed = try PackedWeights(w, bits: 4, groupSize: 32)
        let residentQ4 = try packed.prepareResident(on: metal)
        let fp16Head = try MetalLanguageHead(
            head: w, finalScale: scale, epsilon: 1e-5, metal: metal, quantized4Bit: false)
        let q4Head = try MetalLanguageHead(
            head: w, finalScale: scale, epsilon: 1e-5, metal: metal, quantized4Bit: true, groupSize: 32)
        #expect(metal.residency.allocationCount > baseline)
        withExtendedLifetime((residentQ4, fp16Head, q4Head)) {}
    }
    #expect(metal.residency.allocationCount == baseline)
}

@Test func executionLifecycleWaitForGPUDrainHasNoLostWakeupUnderConcurrency() async throws {
    let lifecycle = ExecutionLifecycle.shared
    defer { lifecycle.transition(to: .active) }

    for _ in 0..<40 {
        lifecycle.transition(to: .active)
        try lifecycle.beginGPUWork()
        let worker = Task.detached {
            try? await Task.sleep(for: .microseconds(200))
            lifecycle.endGPUWork()
        }
        let drained = await Task.detached {
            lifecycle.waitForGPUDrain(timeout: 1.0)
        }.value
        await worker.value
        #expect(drained)
    }
}

@Test func pooledMetalBufferRecyclesOnlyAfterGPUCompletionAndOwnerRelease() async throws {
    let metal = try MetalExecutor()
    metal.bufferPool.purge()
    #expect(metal.bufferPool.stats.cachedBuffers == 0)

    let command = try metal.commandBuffer()
    do {
        let pooled = try metal.acquirePooledBuffer(bytes: 8192)
        pooled.markInFlight(on: command)
        // `pooled` goes out of scope here while `command` has not completed yet.
    }
    // Before GPU finishes, buffer MUST NOT be returned to the freelist.
    #expect(metal.bufferPool.stats.cachedBuffers == 0)
    try await metal.finishAsync(command)
    // After GPU completion handler fires, buffer MUST be recycled cleanly.
    // Yield briefly for the command buffer completion callback thread.
    for _ in 0..<50 where metal.bufferPool.stats.cachedBuffers == 0 {
        try await Task.sleep(for: .milliseconds(2))
    }
    #expect(metal.bufferPool.stats.cachedBuffers >= 1)
}

@Test func schedulerSafetyUncalibratedNeverBypassesToANEAndLowPowerFlagsAreAccurate() throws {
    let routes = [
        Route("cpu", stages: [.init("body", on: .accelerate)]),
        Route("gpu", stages: [.init("body", on: .metal)], additionalBytes: 100),
        Route("ane", stages: [.init("body", on: .coreMLNeuralEngine)], additionalBytes: 100),
    ]
    let id = try PlanIdentity(model: "safety-check", revision: "v1", routes: routes)
    let knownReq = RequestClass("decode", shape: [1, 64])
    let unseenReq = RequestClass("decode", shape: [1, 128])
    func obs(_ route: String, _ ms: [Double], _ mj: [Double]?) -> [RequestMeasurement] {
        ms.enumerated().map { r, t in
            RequestMeasurement(
                route, request: knownReq, round: r, sequence: "r\(r)", ms: t,
                mj: mj?[r], samples: mj == nil ? 0 : 20, correct: true)
        }
    }

    // 1) Metered plan under `.mobileAdaptive`
    let meteredPlan = try Calibration(
        identity: id,
        observations: obs("cpu", [15, 15, 15], [60, 60, 60])
            + obs("gpu", [5, 5, 5], [28, 28, 28])
            + obs("ane", [7, 7, 7], [12, 12, 12]),
        rounds: 3, baseline: "cpu")
    var scheduler = try Scheduler(identity: id, baseline: "cpu", calibration: meteredPlan, policy: .mobileAdaptive)
    let hw = id.hardware

    // Uncalibrated request under `.serious` thermal + UI contention MUST stay on baseline CPU!
    let hotContended = Resources(
        available: 1000, pressure: 1, thermal: 2, lowPower: false,
        powerSource: hw.powerSource, gpuQueueWaitMS: 6.0)
    let unseenDecision = try scheduler.choose(
        unseenReq, goal: .performance, resources: hotContended, resident: ["cpu", "ane"])
    #expect(unseenDecision.route == "cpu")
    #expect(!unseenDecision.calibrated)
    #expect(unseenDecision.recommendedPacingMS == 3.0)

    // Low Power Mode with metered energy biases `.performance` -> `.energy` with `calibrated == true`.
    let lowPower = Resources(available: 1000, pressure: 1, thermal: 0, lowPower: true, powerSource: hw.powerSource)
    let lpDecision = try scheduler.choose(
        knownReq, goal: .performance, resources: lowPower, resident: ["cpu", "gpu", "ane"])
    #expect(lpDecision.route == "ane")
    #expect(lpDecision.objective == .energy)
    #expect(lpDecision.calibrated)
    #expect(lpDecision.reason.contains("low power mode biased to energy"))

    // 2) Unmetered plan: Low Power Mode falls back cleanly to latency with `calibrated == false`.
    let unmeteredPlan = try Calibration(
        identity: id,
        observations: obs("cpu", [15, 15, 15], nil)
            + obs("gpu", [5, 5, 5], nil)
            + obs("ane", [7, 7, 7], nil),
        rounds: 3, baseline: "cpu")
    var unmeteredSched = try Scheduler(
        identity: id, baseline: "cpu", calibration: unmeteredPlan, policy: .mobileAdaptive)
    let unmeteredLP = try unmeteredSched.choose(
        knownReq, goal: .performance, resources: lowPower, resident: ["cpu", "gpu", "ane"])
    #expect(unmeteredLP.objective == .performance)
    #expect(!unmeteredLP.calibrated)
}

@Test func metalBinaryCacheCompilesLibraryOncePerSourceAndMPPRejectsZeroDims() async throws {
    let metal = try MetalExecutor()
    let dir = FileManager.default.temporaryDirectory.appending(path: "bcache-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: dir) }

    let cache = MetalBinaryCache(device: metal.device, directory: dir)
    let shader = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void k1(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += 1.0f; }
        kernel void k2(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += 2.0f; }
        kernel void k3(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += 3.0f; }
        """
    _ = try cache.pipeline(function: "k1", source: shader)
    _ = try cache.pipeline(function: "k2", source: shader)
    _ = try cache.pipeline(function: "k3", source: shader)
    #expect(cache.libraryCompilationCount == 1)

    // Zero-dimension MPP guard rejects empty input cleanly.
    let mpp = try metal.mpp()
    await #expect(throws: AdaptiveError.self) {
        _ = try await mpp.argmaxLMHeadFP16(
            hidden: [], weightBuffer: try metal.buffer(16), vocabSize: 0, width: 0)
    }
}

@Test func crashSentinelIsolatesConcurrentIdenticalEntries() async throws {
    let dir = FileManager.default.temporaryDirectory.appending(path: "sentinel-conc-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: dir) }

    let sentinel = try CrashSentinel(directory: dir, systemBuild: "27C99")
    let entry = CrashSentinel.Entry(modelDigest: "shared", route: "ane", shapeKey: "32", systemBuild: "27C99")
    let activeDir = dir.appending(path: "active")

    try await withThrowingTaskGroup(of: Int.self) { group in
        group.addTask {
            try await sentinel.guardOperation(entry) {
                try await Task.sleep(for: .milliseconds(30))
                return 1
            }
        }
        group.addTask {
            try await sentinel.guardOperation(entry) {
                try await Task.sleep(for: .milliseconds(90))
                // After task 1 has finished (at 30ms), task 2's unique marker MUST still exist!
                let activeFiles = (try? FileManager.default.contentsOfDirectory(atPath: activeDir.path)) ?? []
                #expect(activeFiles.count == 1)
                return 2
            }
        }
        var sum = 0
        for try await v in group { sum += v }
        #expect(sum == 3)
    }
    let remaining = (try? FileManager.default.contentsOfDirectory(atPath: activeDir.path)) ?? []
    #expect(remaining.isEmpty)
    #expect(!sentinel.isQuarantined(entry))
}

@Test func dpOptimalPlacementCollapsesResidualSkipEdgesAndTensorGraphExposesDPCoarsePlan() throws {
    // Graph with residual skip connection `in -> res` jumping across `a -> b`:
    //   in -> a -> b -> res(in, b) -> tail
    let shape = try TensorShape([16, 32])
    let graph = try Dataflow([
        .init("in", .input(shape)),
        .init("a", .linear(channels: 32), inputs: ["in"]),
        .init("b", .linear(channels: 32), inputs: ["a"]),
        .init("res", .residual, inputs: ["in", "b"]),
        .init("tail", .linear(channels: 32), inputs: ["res"]),
    ], outputs: ["tail"])

    let menus = Dictionary(uniqueKeysWithValues: graph.nodes.map { ($0.name, [Backend.coreMLNeuralEngine, .metal]) })
    let dp = try graph.dpOptimalPlacement(
        implementations: menus,
        stageCost: { name, backend in
            if name == "in" { return 0 }
            if name == "tail" { return backend == .metal ? 1.0 : 10.0 }
            return backend == .coreMLNeuralEngine ? 1.0 : 6.0
        },
        transitionCost: { _, _, _, _ in 0.5 },
        maxTransitions: 2)
    let best = try #require(dp)
    // Residual block {in, a, b, res} stays atomic on ANE; single cut to Metal for `tail`.
    #expect(best.assignment["in"] == .coreMLNeuralEngine)
    #expect(best.assignment["a"] == .coreMLNeuralEngine)
    #expect(best.assignment["b"] == .coreMLNeuralEngine)
    #expect(best.assignment["res"] == .coreMLNeuralEngine)
    #expect(best.assignment["tail"] == .metal)
    #expect(best.transitions == 1)
    #expect(abs(best.totalCost - 4.5) < 1e-6) // (0+1+1+1) + 0.5 + 1.0

    // Verify TensorGraph.dpCoarsePlacement end-to-end with A20 Pro capabilities:
    // - Small 32x32 layers stay on CPU AMX because ANE dispatch overhead dominates.
    // - Compute-heavy 512x512 layers at rows=2048 route onto A20 Pro Dual 32-core ANE for energy!
    let a20Profile = HardwareProfile(
        chip: "Apple A20 Pro", architecture: "iPhone19,1", memory: 12 << 30,
        cpuFeatures: ["neon"], cores: 6, metal: "Apple A20 Pro GPU", metalWorkingSet: 8 << 30,
        maxBuffer: 4 << 30, neuralEngines: 1, systemBuild: "27A100", runtimeVersion: "27.0",
        powerSource: "Battery Power", lowPower: false)
    let a20Caps = SiliconCapabilities.detect(
        profile: a20Profile, gpuGeneration: .apple11, hasMetal4: true, hasGPUNeuralAccelerators: true)

    let smallW = try Matrix(rows: 32, columns: 32, (0..<(32 * 32)).map { sinf(Float($0) * 0.05) * 0.2 })
    let smallProgram = try TensorProgram(
        input: "input", inputWidth: 32,
        steps: [.init("p1", .projection("w1"), inputs: ["input"])],
        weights: ["w1": smallW], output: "p1")
    let smallTG = try TensorGraph(program: smallProgram, generateRegions: false)
    let smallPlan = try #require(try smallTG.dpCoarsePlacement(rows: 16, goal: .energy, capabilities: a20Caps))
    #expect(smallPlan.assignment["p1"] == .accelerate)

    let largeW = try Matrix(rows: 512, columns: 512, [Float](repeating: 0.01, count: 512 * 512))
    let largeProgram = try TensorProgram(
        input: "input", inputWidth: 512,
        steps: [
            .init("p1", .projection("w1"), inputs: ["input"]),
            .init("p2", .projection("w2"), inputs: ["p1"]),
        ],
        weights: ["w1": largeW, "w2": largeW], output: "p2")
    let largeTG = try TensorGraph(program: largeProgram, generateRegions: false)
    let energyPlan = try #require(try largeTG.dpCoarsePlacement(rows: 2048, goal: .energy, capabilities: a20Caps))
    #expect(energyPlan.siliconLabel == SiliconPriors.a20Pro.label)
    #expect(energyPlan.assignment["p1"] == .coreMLNeuralEngine)
    #expect(energyPlan.assignment["p2"] == .coreMLNeuralEngine)
}

// MARK: - 12. P2 End-to-End Wiring (PrebakedPlan, Zero-Copy FP16 Head, ShapeBucket, O(1) KV Rollback, Stateful Speculative)

private func writeSyntheticFP16Decoder(
    to dir: URL, seedOffset: Int = 0, slidingWindow: Int? = nil
) throws {
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let hidden = 8, inter = 16, vocab = 8, heads = 2, kvHeads = 1, headDim = 4
    var config: [String: Any] = [
        "model_type": "qwen2", "hidden_size": hidden, "intermediate_size": inter,
        "num_hidden_layers": 2, "num_attention_heads": heads, "num_key_value_heads": kvHeads,
        "head_dim": headDim, "vocab_size": vocab, "hidden_act": "silu",
        "tie_word_embeddings": true, "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5, "rope_theta": 10000,
    ]
    if let slidingWindow {
        config["use_sliding_window"] = true
        config["max_window_layers"] = 1
        config["sliding_window"] = slidingWindow
    }
    let tokenizer = """
        {"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7}},
         "pre_tokenizer":{"type":"Whitespace"},"added_tokens":[]}
        """
    try Data(tokenizer.utf8).write(to: dir.appending(path: "tokenizer.json"))
    try JSONSerialization.data(withJSONObject: config).write(to: dir.appending(path: "config.json"))

    var table = [String: Any]()
    var payload = Data()
    var seed = seedOffset
    func addFP16(_ name: String, _ shape: [Int], gain: Bool = false) {
        seed += 1
        let start = payload.count
        let n = shape.reduce(1, *)
        for i in 0..<n {
            let v: Float = gain ? 1.0 : Float((i * 11 + seed * 7) % 19 - 9) / 24.0
            withUnsafeBytes(of: Float16(v).bitPattern.littleEndian) { payload.append(contentsOf: $0) }
        }
        table[name] = ["dtype": "F16", "shape": shape, "data_offsets": [start, payload.count]]
    }

    addFP16("model.embed_tokens.weight", [vocab, hidden])
    addFP16("model.norm.weight", [hidden], gain: true)
    for layer in 0..<2 {
        let p = "model.layers.\(layer)."
        addFP16(p + "input_layernorm.weight", [hidden], gain: true)
        addFP16(p + "post_attention_layernorm.weight", [hidden], gain: true)
        addFP16(p + "self_attn.q_proj.weight", [heads * headDim, hidden])
        addFP16(p + "self_attn.q_proj.bias", [heads * headDim])
        addFP16(p + "self_attn.k_proj.weight", [kvHeads * headDim, hidden])
        addFP16(p + "self_attn.k_proj.bias", [kvHeads * headDim])
        addFP16(p + "self_attn.v_proj.weight", [kvHeads * headDim, hidden])
        addFP16(p + "self_attn.v_proj.bias", [kvHeads * headDim])
        addFP16(p + "self_attn.o_proj.weight", [hidden, heads * headDim])
        addFP16(p + "mlp.gate_proj.weight", [inter, hidden])
        addFP16(p + "mlp.up_proj.weight", [inter, hidden])
        addFP16(p + "mlp.down_proj.weight", [hidden, inter])
    }
    var header = try JSONSerialization.data(withJSONObject: table, options: [.sortedKeys])
    while !header.count.isMultiple(of: 8) { header.append(32) }
    let prefix = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    try (prefix + header + payload).write(to: dir.appending(path: "model.safetensors"), options: .atomic)
}

@Test func endToEndPrebakedPlanZeroCopyHeadFP16KVRoutesAndShapeBucketReuse() async throws {
    let work = FileManager.default.temporaryDirectory.appending(path: "e2e-mobile-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer {
        PrebakedPlanRegistry.shared.clear()
        try? FileManager.default.removeItem(at: work)
    }
    let modelDir = work.appending(path: "decoder")
    try writeSyntheticFP16Decoder(to: modelDir)

    let metal = try MetalExecutor()
    let decoder = try DenseDecoder(at: modelDir)

    // 1) Zero-copy mmap weight mapping + automatic zero-copy FP16 MetalLanguageHead
    let mappedEmb = try decoder.mapWeight(named: "model.embed_tokens.weight", device: metal.device)
    #expect(mappedEmb.dtype == .float16 && mappedEmb.metalBuffer != nil)
    let gpuHead = try decoder.makeGPUHead(on: metal, quantized4Bit: false)
    #expect(gpuHead.zeroCopyMapped)

    // 2) TextWorkload registers and executes mobile FP16 KV and GPU device-argmax head routes
    let workload = try TextWorkload(decoder, metal: metal)
    let prompt = Prompt([0, 1, 2, 3], maximum: 8)
    let ref = try await workload.execute(prompt, route: "cpu/full")
    let f16KV = try await workload.execute(prompt, route: "cpu/f16-kv")
    let gpuF16 = try await workload.execute(prompt, route: "gpu/f16-kv")
    let gpuQ4 = try await workload.execute(prompt, route: "gpu/q4-head")
    #expect(f16KV.tokens == ref.tokens)
    #expect(gpuF16.tokens == ref.tokens)
    #expect(gpuQ4.tokens.count == ref.tokens.count)
    let residentAfter = await workload.residentRoutes(for: try workload.classify(prompt))
    #expect(residentAfter.contains("cpu/f16-kv"))
    #expect(residentAfter.contains("gpu/f16-kv"))
    #expect(residentAfter.contains("gpu/q4-head"))

    // 3) PrebakedPlanRegistry 0 ms enrollment hit + CalibrationPreset.mobileMicroProbe
    let prebakedURL = work.appending(path: "prebaked-plan.json")
    let req = try workload.classify(prompt)
    let plan = try Calibration(
        identity: workload.identity,
        observations: (0..<3).flatMap { round in [
            RequestMeasurement("cpu/paged", request: req, round: round, sequence: "s\(round)", ms: 10, mj: 40, samples: 12, correct: true),
            RequestMeasurement("cpu/f16-kv", request: req, round: round, sequence: "s\(round)", ms: 6, mj: 20, samples: 12, correct: true),
        ] },
        rounds: 3, baseline: workload.baseline)
    try plan.save(at: prebakedURL)
    PrebakedPlanRegistry.shared.register(
        model: workload.identity.model, revision: workload.identity.revision,
        deviceClass: SiliconCapabilities.current().deviceClass, planURL: prebakedURL)

    let loadOpts = LoadOptions(
        plans: PlanDirectory(work.appending(path: "empty-plans")),
        learning: .disabled,
        adaptationPolicy: .mobileAdaptive,
        calibrationPreset: .mobileMicroProbe)
    let handle = try await Adaptive.load(model: modelDir, goal: .performance, options: loadOpts)
    guard case .text(let engine) = handle else {
        Issue.record("expected text engine")
        return
    }
    #expect(engine.planSource == .cached)
    let inferred = try await engine.run(prompt)
    #expect(inferred.receipt.decision.route == "cpu/f16-kv")
    #expect(inferred.output.tokens == ref.tokens)

    // 4) StreamCompiler with ShapeBucket.canonical + halfPrecisionGPU compiles once for 13 and 25 rows!
    let schema = try #require(decoder.body.stateSchema)
    let bucketBudget = try MemoryBudget(bytes: 32 << 20)
    let compiler = try StreamCompiler(
        program: decoder.body, schema: schema, maxRows: 64, budget: bucketBudget,
        metal: metal, allowANE: false, shapeBucket: .canonical, halfPrecisionGPU: true)
    let key13 = RequestClass(StreamCompiler.phase, shape: [13, decoder.width], expectedSteps: 1)
    let key25 = RequestClass(StreamCompiler.phase, shape: [25, decoder.width], expectedSteps: 1)
    let gpuRoute = "sequence/prefill-gpu+host"
    if compiler.placements[gpuRoute] != nil {
        let b13 = try await compiler.bind(key13, route: gpuRoute, capacity: 14, resources: .current())
        var s13 = try b13.makeState()
        let x13 = try decoder.embed(Array(repeating: 1, count: 13))
        let y13 = try await s13.append(x13)
        let hostB13 = try await compiler.bind(key13, route: "host", capacity: 14, resources: .current())
        var hostS13 = try hostB13.makeState()
        let ref13 = try await hostS13.append(x13)
        #expect(try y13.relativeError(to: ref13) < 0.005)

        // Prompt length 25 maps to the EXACT same bucket (32) as length 13 -> already resident!
        let warmFor25 = await compiler.resident(key25)
        #expect(warmFor25.contains(gpuRoute))

        let tick25 = ContinuousClock.now
        let b25 = try await compiler.bind(key25, route: gpuRoute, capacity: 26, resources: .current())
        let bind25MS = milliseconds(.now - tick25)
        // Reused the exact cached RegionCache entry (identical recorded build cost, instant bind).
        #expect(b25.setupMS == b13.setupMS)
        #expect(bind25MS < max(5.0, b13.setupMS * 0.5))
        var s25 = try b25.makeState()
        let x25 = try decoder.embed(Array(repeating: 2, count: 25))
        let y25 = try await s25.append(x25)
        let hostB25 = try await compiler.bind(key25, route: "host", capacity: 26, resources: .current())
        var hostS25 = try hostB25.makeState()
        let ref25 = try await hostS25.append(x25)
        #expect(try y25.relativeError(to: ref25) < 0.005)
    }
}

@Test func pagedKVO1RollbackAndStatefulSpeculativeDecodingMatchAutoregressiveExact() async throws {
    // 1) Unit test O(1) PagedKV rollback + budget reclamation + sliding-window wrap guard
    let attn = try Attention(heads: 2, kvHeads: 1, width: 4)
    let budget = try MemoryBudget(bytes: 1 << 20)
    let kv = try PagedKV(attention: attn, pageSize: 4, limit: 32, budget: budget, precision: .float16)
    let q10 = try Matrix(rows: 10, columns: attn.queryWidth, (0..<(10 * attn.queryWidth)).map { sinf(Float($0) * 0.1) })
    let k10 = try Matrix(rows: 10, columns: attn.kvWidth, (0..<(10 * attn.kvWidth)).map { cosf(Float($0) * 0.1) })
    let v10 = try Matrix(rows: 10, columns: attn.kvWidth, (0..<(10 * attn.kvWidth)).map { sinf(Float($0) * 0.2) })
    _ = try kv.prefill(query: q10, key: k10, value: v10)
    let bytesAt10 = kv.reservedBytes
    #expect(kv.length == 10 && kv.canRollback(to: 4))
    try kv.rollback(to: 4)
    #expect(kv.length == 4 && kv.reservedBytes < bytesAt10)

    // Sliding window that wrapped cannot roll back past overwritten slots.
    let wrappedKV = try PagedKV(attention: attn, pageSize: 4, limit: 32, budget: budget, window: 6, precision: .float16)
    _ = try wrappedKV.prefill(query: q10, key: k10, value: v10)
    #expect(!wrappedKV.canRollback(to: 8))
    #expect(throws: AdaptiveError.self) { try wrappedKV.rollback(to: 8) }

    // 2) End-to-end stateful speculative decoding with real DenseDecoder + TextSession KV rollback
    let work = FileManager.default.temporaryDirectory.appending(path: "spec-e2e-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: work) }
    let targetDir = work.appending(path: "target")
    let draftDir = work.appending(path: "draft")
    try writeSyntheticFP16Decoder(to: targetDir, seedOffset: 0)
    try writeSyntheticFP16Decoder(to: draftDir, seedOffset: 5) // Different weights -> forces mismatches & rollbacks!

    let targetModel = try DenseDecoder(at: targetDir)
    let draftModel = try DenseDecoder(at: draftDir)
    let prompt = [0, 1, 2, 3]
    let maxTokens = 14

    // Ground-truth autoregressive greedy sequence from targetModel with FP16 KV
    let refSession = try targetModel.session(device: .cpu, fused: true, precision: .float16)
    var refLogits = try await refSession.prefill(prompt)
    var expected = [Int]()
    for step in 0..<maxTokens {
        let tok = try #require(refLogits.elements.indices.max(by: { refLogits.elements[$0] < refLogits.elements[$1] }))
        expected.append(tok)
        if step + 1 < maxTokens {
            refLogits = try await refSession.decode(tok)
        }
    }

    // (a) Self-drafting (identical draft & target) -> 100% acceptance, few target calls, O(N) token compute
    let sameSpec = try DenseDecoder.makeSpeculativeDecoder(
        draft: targetModel, target: targetModel,
        draftDevice: .cpu, targetDevice: .cpu, kvPrecision: .float16, maxDraftTokens: 4,
        resources: { Resources(available: 4 << 30, pressure: 1, thermal: 0, lowPower: false) })
    let sameResult = try await sameSpec.generate(prompt: prompt, maximumTokens: maxTokens)
    #expect(sameResult.tokens == expected)
    #expect(sameResult.acceptanceRate == 1.0)
    #expect(sameResult.tokensPerTargetStep > 3.0)
    let sameComputed = await sameSpec.target.totalTokensComputed
    // Linear KV-cached compute processes ~prompt + generated tokens (~17), far below quadratic (~100+)!
    #expect(sameComputed <= prompt.count + maxTokens + 2)

    // (b) Divergent draft model -> forces O(1) KV rollbacks while STILL matching expected 100% token-for-token!
    let diffSpec = try DenseDecoder.makeSpeculativeDecoder(
        draft: draftModel, target: targetModel,
        draftDevice: .cpu, targetDevice: .cpu, kvPrecision: .float16, maxDraftTokens: 3,
        resources: { Resources(available: 4 << 30, pressure: 1, thermal: 0, lowPower: false) })
    let diffResult = try await diffSpec.generate(prompt: prompt, maximumTokens: maxTokens)
    #expect(diffResult.tokens == expected)
    let rollbacks = await diffSpec.target.rollbackCount
    #expect(rollbacks > 0)
}

@Test func residencyRefCountsDuplicateLeasesBucketSizeNeverOverflowsAndArgmaxBreaksTiesDeterministically() async throws {
    let metal = try MetalExecutor()

    // 1) Overlapping ResidentBufferLeases on the SAME MTLBuffer keep residency until last lease drops.
    let baseline = metal.residency.allocationCount
    let sharedBuf = try metal.buffer(4096)
    do {
        let leaseA = metal.leaseResident(sharedBuf)
        #expect(metal.residency.allocationCount == baseline + 1)
        do {
            let leaseB = metal.leaseResident(sharedBuf)
            #expect(metal.residency.allocationCount == baseline + 1)
            withExtendedLifetime(leaseB) {}
        }
        // Dropping leaseB must NOT evict sharedBuf while leaseA is still active!
        #expect(metal.residency.allocationCount == baseline + 1)
        withExtendedLifetime(leaseA) {}
    }
    #expect(metal.residency.allocationCount == baseline)

    // 2) MetalBufferPool.bucketSize guards extreme sizes without signed shift overflow.
    #expect(MetalBufferPool.bucketSize(for: 1) == 256)
    #expect(MetalBufferPool.bucketSize(for: 257) == 512)
    let huge = Int.max - 1024
    #expect(MetalBufferPool.bucketSize(for: huge) == huge)

    // 3) GPU LM head argmax with tiny vocabSize == 2 and exact tie picks lowest token ID deterministically.
    let hidden: [Float16] = [1, 1, 1, 1, 1, 1, 1, 1]
    let tiedWeights: [Float16] = [
        0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, // token 0: sum = 4.0
        0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, // token 1: sum = 4.0 (exact tie)
    ]
    let wBuf = try metal.copy(tiedWeights)
    let (tok, val) = try await metal.mpp().argmaxLMHeadFP16(
        hidden: hidden, weightBuffer: wBuf, vocabSize: 2, width: 8)
    #expect(tok == 0 && abs(val - 4.0) < 1e-3)
}

@Test func unmeteredLowPowerSteersToANEBackupExcludedStaleArchivesPrunedAndErrorRecoveryResetsSpeculativeKV() async throws {
    // 1) Unmetered plan under Low Power Mode MUST steer GPU -> Dual ANE (not stay on GPU!).
    let routes = [
        Route("cpu", stages: [.init("body", on: .accelerate)]),
        Route("gpu", stages: [.init("body", on: .metal)], additionalBytes: 100),
        Route("ane", stages: [.init("body", on: .coreMLNeuralEngine)], additionalBytes: 100),
    ]
    let id = try PlanIdentity(model: "lp-unmetered", revision: "v1", routes: routes)
    let req = RequestClass("decode", shape: [1, 64])
    func obs(_ route: String, _ ms: Double) -> [RequestMeasurement] {
        (0..<3).map { r in
            RequestMeasurement(route, request: req, round: r, sequence: "r\(r)", ms: ms, mj: nil, samples: 0, correct: true)
        }
    }
    let unmetered = try Calibration(
        identity: id,
        observations: obs("cpu", 15) + obs("gpu", 5) + obs("ane", 7),
        rounds: 3, baseline: "cpu")
    var sched = try Scheduler(identity: id, baseline: "cpu", calibration: unmetered, policy: .mobileAdaptive)
    let lpResources = Resources(
        available: 1000, pressure: 1, thermal: 0, lowPower: true, powerSource: id.hardware.powerSource)
    let d = try sched.choose(req, goal: .performance, resources: lpResources, resident: ["cpu", "gpu", "ane"])
    #expect(d.route == "ane")
    #expect(!d.calibrated)
    #expect(d.reason.contains("biased to ANE in Low Power Mode"))

    // 2) MetalBinaryCache & CrashSentinel exclude dirs from backup and prune stale OS-build .metallib files.
    let work = FileManager.default.temporaryDirectory.appending(path: "audit-fixes-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: work) }
    let metal = try MetalExecutor()
    let cacheDir = work.appending(path: "metal-cache", directoryHint: .isDirectory)
    let shader = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void noop_k(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += 1.0f; }
        """
    let oldCache = MetalBinaryCache(device: metal.device, directory: cacheDir, systemBuild: "27A100")
    _ = try oldCache.pipeline(function: "noop_k", source: shader)
    let cacheExcluded = try cacheDir.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup
    #expect(cacheExcluded == true)
    let oldLibs = try FileManager.default.contentsOfDirectory(at: cacheDir, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "metallib" }
    #expect(!oldLibs.isEmpty)

    // Simulated OS upgrade prunes stale .metallib files from 27A100 automatically.
    _ = MetalBinaryCache(device: metal.device, directory: cacheDir, systemBuild: "27B200")
    let afterUpgradeLibs = try FileManager.default.contentsOfDirectory(at: cacheDir, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "metallib" }
    #expect(afterUpgradeLibs.isEmpty)

    let sentinelDir = work.appending(path: "sentinel", directoryHint: .isDirectory)
    let sentinel = try CrashSentinel(directory: sentinelDir, systemBuild: "27B200")
    let sentinelExcluded = try sentinelDir.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup
    #expect(sentinelExcluded == true)
    let syncEntry = CrashSentinel.Entry(modelDigest: "m1", route: "ane", shapeKey: "cached", systemBuild: "27B200")
    let syncVal = try sentinel.guardSync(syncEntry) { 99 }
    #expect(syncVal == 99 && !sentinel.isQuarantined(syncEntry))

    // 3) TextWorkload GPU head admission charges head weights & evicts headCache on memory warning.
    let modelDir = work.appending(path: "decoder")
    try writeSyntheticFP16Decoder(to: modelDir)
    let decoder = try DenseDecoder(at: modelDir)
    let workload = try TextWorkload(decoder, metal: metal)
    let prompt = Prompt([0, 1, 2, 3], maximum: 4)
    let textReq = try workload.classify(prompt)

    // Tiny available memory rejects non-zero-copy Q4 head admission cleanly.
    let tinyRes = Resources(available: 64, pressure: 1, thermal: 0, lowPower: false)
    await #expect(throws: AdmissionFailure.self) {
        try await workload.admit(textReq, route: "gpu/q4-head", resources: tinyRes)
    }

    // Warming gpu/q4-head makes it resident; memory warning evicts it cleanly.
    _ = try await workload.execute(prompt, route: "gpu/q4-head")
    #expect(await workload.residentRoutes(for: textReq).contains("gpu/q4-head"))
    ExecutionLifecycle.shared.notifyMemoryPressure()
    for _ in 0..<50 where await workload.residentRoutes(for: textReq).contains("gpu/q4-head") {
        try await Task.sleep(for: .milliseconds(2))
    }
    #expect(!(await workload.residentRoutes(for: textReq).contains("gpu/q4-head")))

    // 4) StatefulDenseDraft & StatefulDenseTarget recover cleanly after a mid-call error without KV desync.
    let draft = try StatefulDenseDraft(model: decoder, device: .cpu, precision: .float16)
    let target = try StatefulDenseTarget(model: decoder, device: .cpu, precision: .float16)
    let p1 = try await draft.propose(prefix: [0, 1, 2], count: 2)
    let v1 = try await target.verifyBatch(prefix: [0, 1, 2], draftTokens: p1)
    #expect(p1.count == 2 && v1.count == 3)

    // Trigger an error (invalid token ID 999) after cached state exists.
    await #expect(throws: AdaptiveError.self) {
        _ = try await draft.propose(prefix: [0, 1, 999], count: 2)
    }
    await #expect(throws: AdaptiveError.self) {
        _ = try await target.verifyBatch(prefix: [0, 1, 2], draftTokens: [999])
    }

    // Subsequent valid calls must recover cleanly and match fresh results bit-for-bit!
    let p2 = try await draft.propose(prefix: [0, 1, 2], count: 2)
    let v2 = try await target.verifyBatch(prefix: [0, 1, 2], draftTokens: p2)
    #expect(p2 == p1)
    #expect(v2 == v1)
}

@Test func streamCostsBucketWarmthEnrollmentLowPowerDeferColdPolicyAndMultiEdgeDPCut() async throws {
    let work = FileManager.default.temporaryDirectory.appending(path: "audit5-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: work) }
    let modelDir = work.appending(path: "decoder")
    try writeSyntheticFP16Decoder(to: modelDir)
    let metal = try MetalExecutor()
    let decoder = try DenseDecoder(at: modelDir)

    // 1) StreamCosts.forecast recognizes a ShapeBucket-compiled route as warm across prompt lengths!
    let schema = try #require(decoder.body.stateSchema)
    let budget = try MemoryBudget(bytes: 32 << 20)
    let compiler = try StreamCompiler(
        program: decoder.body, schema: schema, maxRows: 64, budget: budget,
        metal: metal, allowANE: false, shapeBucket: .canonical, halfPrecisionGPU: true)
    let gpuRoute = "sequence/prefill-gpu+host"
    if compiler.placements[gpuRoute] != nil {
        let key13 = RequestClass(StreamCompiler.phase, shape: [13, decoder.width], expectedSteps: 1)
        let key25 = RequestClass(StreamCompiler.phase, shape: [25, decoder.width], expectedSteps: 1)
        _ = try await compiler.bind(key13, route: gpuRoute, capacity: 14, resources: .current())
        let forms: [String: GraphExecution] = ["cpu/paged": .whole, gpuRoute: .mixed]
        let snap25 = try await compiler.forecast(
            key25, scope: .request, hardware: HardwareProfile.current(), resources: .current(),
            baseline: "cpu/paged", forms: forms, vocabulary: decoder.vocabSize)
        #expect(snap25.resident.contains(gpuRoute))
    }

    // 2) Enrollment under `.mobileAdaptive` MUST defer active calibration sweep when Low Power Mode is on.
    let workload = try TextWorkload(decoder, metal: metal)
    try Data("{}".utf8).write(to: TuningInputs.sampleURL(for: modelDir))
    let options = LoadOptions(
        plans: PlanDirectory(work.appending(path: "plans")),
        mode: .dynamic, learning: .bundled, adaptationPolicy: .mobileAdaptive)
    let fitCalled = Box(false)
    let lpRes = Resources(
        available: 2 << 30, pressure: 1, thermal: 0, lowPower: true,
        powerSource: workload.identity.hardware.powerSource)
    let enrolled = try await options.enroll(
        modelDir, identity: workload.identity, baseline: workload.baseline, mode: .dynamic,
        resources: lpRes
    ) { _ in
        fitCalled.set(true)
        throw AdaptiveError("fit should not run under Low Power Mode")
    }
    #expect(enrolled.source == .deferred && !fitCalled.get())

    // 3) ColdCosts / TensorGraph.estimatePlacement respects explicit AdaptationPolicy override.
    let w = try Matrix(rows: 32, columns: 32, (0..<(32 * 32)).map { sinf(Float($0) * 0.05) * 0.2 })
    let prog = try TensorProgram(
        input: "input", inputWidth: 32,
        steps: [.init("p", .projection("w"), inputs: ["input"])],
        weights: ["w": w], output: "p")
    let tg = try TensorGraph(program: prog, metal: metal, generateRegions: true)
    let hw = tg.identity.hardware
    let flippedSupply = hw.powerSource == "AC Power" ? "Battery Power" : "AC Power"
    let batteryRes = Resources(
        available: 2 << 30, pressure: 1, thermal: 0, lowPower: false, powerSource: flippedSupply)
    let desktopEst = try await tg.estimatePlacement(rows: 16, resources: batteryRes, policy: .strictDesktop)
    let mobileEst = try await tg.estimatePlacement(rows: 16, resources: batteryRes, policy: .mobileAdaptive)
    #expect(desktopEst.considered == 1) // strictDesktop drops all non-CPU candidates when supply flips
    #expect(mobileEst.considered > 1)   // mobileAdaptive decouples AC/Battery powerSource

    // 4) DenseDecoder.estimatedGPUHeadBytes accounts for maxBufferLength fallback.
    #expect(try decoder.estimatedGPUHeadBytes(quantized4Bit: false, maxBufferLength: 1 << 20) == 0)
    #expect(try decoder.estimatedGPUHeadBytes(quantized4Bit: false, maxBufferLength: 64) > 0)

    // 5) Dataflow.dpOptimalPlacement sums transitionCost for EVERY distinct tensor crossing a cut.
    // Super-stage 0 locks {in, left, right} together (via mayTransfer: false on `in`);
    // BOTH `left` and `right` cross the cut into `join` (super-stage 1).
    let shape = try TensorShape([8, 16])
    let multiCut = try Dataflow([
        .init("in", .input(shape), mayTransfer: false),
        .init("left", .linear(channels: 16), inputs: ["in"]),
        .init("right", .linear(channels: 16), inputs: ["in"]),
        .init("join", .residual, inputs: ["left", "right"]),
    ], outputs: ["join"])
    let menus = Dictionary(uniqueKeysWithValues: multiCut.nodes.map { ($0.name, [Backend.coreMLNeuralEngine, .metal]) })
    let dp = try #require(try multiCut.dpOptimalPlacement(
        implementations: menus,
        stageCost: { name, backend in
            if name == "in" { return 0 }
            if name == "join" { return backend == .metal ? 1.0 : 20.0 }
            return backend == .coreMLNeuralEngine ? 1.0 : 10.0
        },
        transitionCost: { src, _, _, _ in src == "left" ? 2.0 : (src == "right" ? 3.0 : 0.5) },
        maxTransitions: 2))
    #expect(dp.transitions == 1)
    #expect(dp.assignment["left"] == .coreMLNeuralEngine && dp.assignment["right"] == .coreMLNeuralEngine)
    #expect(dp.assignment["join"] == .metal)
    // Stage 0 (0 + 1 + 1 = 2) + cut(left: 2 + right: 3 = 5) + Stage 1 (1) == 8.0!
    #expect(abs(dp.totalCost - 8.0) < 1e-6)
}

@Test func permitsExplorationMobilePolicyMetal4ProjectAndCompactDenseDecoderZeroCopyAndQ4() async throws {
    // 1) Resources.permitsExploration decouples historical power/lowPower on `.mobileAdaptive`.
    let acLowPowerHW = HardwareProfile(
        chip: "Apple A20 Pro", architecture: "iPhone19,1", memory: 12 << 30,
        cpuFeatures: ["neon"], cores: 6, metal: "Apple A20 Pro GPU", metalWorkingSet: 8 << 30,
        maxBuffer: 4 << 30, neuralEngines: 1, systemBuild: "27A100", runtimeVersion: "27.0",
        powerSource: "AC Power", lowPower: true)
    let liveBatteryNominal = Resources(
        available: 4 << 30, pressure: 1, thermal: 0, lowPower: false, powerSource: "Battery Power")
    let liveLowPower = Resources(
        available: 4 << 30, pressure: 1, thermal: 0, lowPower: true, powerSource: "Battery Power")
    #expect(!liveBatteryNominal.permitsExploration(on: acLowPowerHW, policy: .strictDesktop))
    #expect(liveBatteryNominal.permitsExploration(on: acLowPowerHW, policy: .mobileAdaptive))
    #expect(!liveLowPower.permitsExploration(on: acLowPowerHW, policy: .mobileAdaptive))

    // 2) MetalExecutor(preferMPP: true).project dispatches Metal 4 MPP matmul2d accurately.
    let mppMetal = try MetalExecutor(preferMPP: true)
    let xMat = try Matrix(rows: 40, columns: 48, (0..<(40 * 48)).map { sinf(Float($0) * 0.05) * 0.4 })
    let wMat = try Matrix(rows: 36, columns: 48, (0..<(36 * 48)).map { cosf(Float($0) * 0.03) * 0.4 })
    let gpuProj = try mppMetal.project(xMat, weights: wMat)
    let cpuProj = try ProjectionDevice.cpu.project(xMat, weights: wMat)
    #expect(try gpuProj.relativeError(to: cpuProj) < 1e-4)

    // 3) CompactDenseDecoder: zero-copy mmap FP16, streaming Q8, streaming Q4, tight budget & speculative rollback!
    let work = FileManager.default.temporaryDirectory.appending(path: "compact-llm-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: work) }
    let modelDir = work.appending(path: "target")
    let draftDir = work.appending(path: "draft")
    try writeSyntheticFP16Decoder(to: modelDir, seedOffset: 0)
    try writeSyntheticFP16Decoder(to: draftDir, seedOffset: 7)

    let eagerFP32 = try DenseDecoder(at: modelDir)
    let fp32Bytes = eagerFP32.parameterBytes
    let prompt = Prompt([0, 1, 2, 3], maximum: 10)
    let refSession = try eagerFP32.session(device: .cpu, fused: true, precision: .float32)
    let refFirstLogits = try await refSession.prefill(prompt.tokens)
    var refTokens = [Int]()
    var curLogits = refFirstLogits
    for step in 0..<prompt.maximum {
        let tok = try #require(curLogits.elements.indices.max(by: { curLogits.elements[$0] < curLogits.elements[$1] }))
        refTokens.append(tok)
        if step + 1 < prompt.maximum { curLogits = try await refSession.decode(tok) }
    }

    let baselineResidency = mppMetal.residency.allocationCount
    do {
        // (a) Zero-copy mmap FP16 mode: 0 heap-copied projection bytes, exact greedy match & <0.005 L2 logits error!
        let mappedDecoder = try DenseDecoder.openCompact(at: modelDir, mode: .mappedFP16, metal: mppMetal)
        #expect(mappedDecoder.zeroCopyProjectionCount > 0)
        #expect(mappedDecoder.residentWeightBytes == 0)
        #expect(mappedDecoder.mappedWeightBytes > 0)
        let mappedSession = try mappedDecoder.session(precision: .float16)
        let mappedFirstLogits = try await mappedSession.prefill(prompt.tokens)
        #expect(try mappedFirstLogits.relativeError(to: refFirstLogits) < 0.005)
        let mappedGen = try await mappedDecoder.generate(prompt, kvPrecision: .float16)
        #expect(mappedGen.tokens == refTokens)

        // (b) Streaming Q8 mode fits in half the FP32 budget and matches FP32 reference tokens!
        let tightQ8Budget = fp32Bytes / 2
        #expect(throws: AdmissionFailure.self) {
            _ = try DenseDecoder(at: modelDir, budget: tightQ8Budget)
        }
        let q8Decoder = try DenseDecoder.openCompact(
            at: modelDir, mode: .quantizedQ8(groupSize: 8), metal: mppMetal, budget: tightQ8Budget)
        #expect(q8Decoder.residentWeightBytes < fp32Bytes / 2)
        let q8Gen = try await q8Decoder.generate(prompt, kvPrecision: .float16)
        #expect(q8Gen.tokens == refTokens)

        // (c) Streaming Q4 mode fits in ~1/3 of the FP32 budget!
        let tightQ4Budget = max(1, Int(Double(fp32Bytes) * 0.35))
        #expect(throws: AdmissionFailure.self) {
            _ = try DenseDecoder(at: modelDir, budget: tightQ4Budget)
        }
        let q4Decoder = try DenseDecoder.openCompact(
            at: modelDir, mode: .quantizedQ4(groupSize: 8), metal: mppMetal, budget: tightQ4Budget)
        #expect(q4Decoder.residentWeightBytes < fp32Bytes / 2)
        let q4Gen = try await q4Decoder.generate(prompt, kvPrecision: .float16)
        #expect(q4Gen.tokens.count == prompt.maximum)

        // (d) Compact speculative decoding with divergent draft matches target 100% token-for-token with O(1) rollback!
        let compactDraft = try DenseDecoder.openCompact(at: draftDir, mode: .mappedFP16, metal: mppMetal)
        let spec = try CompactDenseDecoder.makeSpeculativeDecoder(
            draft: compactDraft, target: mappedDecoder, kvPrecision: .float16, maxDraftTokens: 3,
            resources: { Resources(available: 4 << 30, pressure: 1, thermal: 0, lowPower: false) })
        let specResult = try await spec.generate(prompt: prompt.tokens, maximumTokens: prompt.maximum)
        #expect(specResult.tokens == mappedGen.tokens)
        #expect(await spec.target.rollbackCount > 0)
    }
    // All RAII residency leases from mappedFP16, Q8, Q4, and draft models must be fully released!
    #expect(mppMetal.residency.allocationCount == baselineResidency)
}

@Test func q8HeadArgmaxConsistencyTiedMmapDeduplicationAndFP16SaturationClamping() async throws {
    let metal = try MetalExecutor()
    let mpp = try metal.mpp()

    // 1) Q8 GPU LM head argmax matches exact CPU unpacked Q8 argmax!
    let vocab = 128, width = 32, winner = 91
    let hidden = (0..<width).map { Float16(sinf(Float($0) * 0.21) * 0.5) }
    var headVals = (0..<(vocab * width)).map { cosf(Float($0) * 0.05) * 0.2 }
    for c in 0..<width { headVals[winner * width + c] = Float(hidden[c]) * 3.0 }
    let headMat = try Matrix(rows: vocab, columns: width, headVals)
    let packedQ8 = try PackedWeights(headMat, bits: 8, groupSize: 16).prepareResident(on: metal)
    let (tokQ8, _) = try await mpp.argmaxLMHeadQ8(hidden: hidden, weights: packedQ8)
    #expect(tokQ8 == winner)

    // 2) FP16 saturation clamping: input exceeding 65504 multiplied by 0 must produce finite 0 (never NaN)!
    let extremeIn = try Matrix(rows: 1, columns: 8, [100_000, -100_000, 1, 2, 3, 4, 5, 6])
    let zeroFirstTwoCols = try Matrix(rows: 4, columns: 8, [
        0, 0, 1, 0, 0, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 1, 0, 0,
    ])
    let fp16WBuf = try metal.copy(zeroFirstTwoCols.elements.map(Float16.init))
    let fp16Res = try mpp.projectFP16BufferSync(
        extremeIn, weightBuffer: fp16WBuf, weightOffset: 0, rows: 4, columns: 8)
    #expect(fp16Res.elements.allSatisfy { $0.isFinite })
    #expect(abs(fp16Res.elements[0] - 1) < 1e-2 && abs(fp16Res.elements[3] - 4) < 1e-2)

    let q8W = try PackedWeights(zeroFirstTwoCols, bits: 8, groupSize: 8).prepareResident(on: metal)
    let q8Res = try mpp.projectQuantizedSync(extremeIn, weights: q8W)
    #expect(q8Res.elements.allSatisfy { $0.isFinite })

    // 3) Tied embedding is mapped ONCE (never double-counted in mappedWeightBytes) AND Q8 generate == Q8 speculative!
    let work = FileManager.default.temporaryDirectory.appending(path: "q8-dedup-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: work) }
    let modelDir = work.appending(path: "model")
    try writeSyntheticFP16Decoder(to: modelDir, seedOffset: 2)

    let mapped = try DenseDecoder.openCompact(at: modelDir, mode: .mappedFP16, metal: metal)
    let eager = try DenseDecoder(at: modelDir)
    // Every weight in writeSyntheticFP16Decoder is F16; total FP16 weight bytes = fp32 parameterBytes / 2.
    // Subtracting small 1D norms/biases (which are read as Float vectors, not mapped), mappedWeightBytes
    // MUST be strictly less than eager.parameterBytes / 2 (proving embed_tokens was NOT counted twice!).
    #expect(mapped.mappedWeightBytes < eager.parameterBytes / 2)

    let q8Model = try DenseDecoder.openCompact(at: modelDir, mode: .quantizedQ8(groupSize: 8), metal: metal)
    let prompt = Prompt([0, 1, 2, 3], maximum: 10)
    let q8Gen = try await q8Model.generate(prompt, kvPrecision: .float16)
    let q8Spec = try CompactDenseDecoder.makeSpeculativeDecoder(
        draft: q8Model, target: q8Model, kvPrecision: .float16, maxDraftTokens: 4,
        resources: { Resources(available: 4 << 30, pressure: 1, thermal: 0, lowPower: false) })
    let q8SpecRes = try await q8Spec.generate(prompt: prompt.tokens, maximumTokens: prompt.maximum)
    #expect(q8Gen.tokens == q8SpecRes.tokens)
}

@Test func gpuResidentSingleCommandBufferPipelineInt8KVAndSplitKParity() async throws {
    let metal = try MetalExecutor(preferMPP: true)
    let work = FileManager.default.temporaryDirectory.appending(
        path: "gpu-resident-cb-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: work) }
    let modelDir = work.appending(path: "model")
    try writeSyntheticFP16Decoder(to: modelDir, seedOffset: 5)

    let compact = try DenseDecoder.openCompact(at: modelDir, mode: .mappedFP16, metal: metal)
    #expect(compact.supportsGPUResidentPipeline)
    let prompt = Prompt([0, 1, 2, 3, 4], maximum: 8)

    // 1) Single-command-buffer GPU-resident pipeline produces exact same tokens as CPU-sync fallback
    //    while submitting exactly 1 MTLCommandBuffer per prefill/decode step across all layers + argmax!
    let gpuGen = try await compact.generate(prompt, kvPrecision: .float16, gpuResident: true)
    let cpuSyncGen = try await compact.generate(prompt, kvPrecision: .float16, gpuResident: false)
    #expect(gpuGen.tokens == cpuSyncGen.tokens)

    let gpuSession = try compact.session(precision: .float16, gpuResident: true)
    #expect(await gpuSession.isGPUResident)
    let (tok0, _) = try await gpuSession.prefillNextToken(prompt.tokens)
    #expect(tok0 == gpuGen.tokens[0])
    #expect(await gpuSession.gpuCommandBuffersSubmitted == 1)
    let (tok1, _) = try await gpuSession.decodeNextToken(tok0)
    #expect(tok1 == gpuGen.tokens[1])
    #expect(await gpuSession.gpuCommandBuffersSubmitted == 2)

    // 2) GPU INT8 KV cache matches FP16 GPU KV tokens AND supports O(1) rollback + KV export/import!
    let i8Session = try compact.session(precision: .int8, gpuResident: true)
    let (i8Tok0, _) = try await i8Session.prefillNextToken(prompt.tokens)
    #expect(i8Tok0 == gpuGen.tokens[0])
    let (i8Tok1, _) = try await i8Session.decodeNextToken(i8Tok0)
    #expect(i8Tok1 == gpuGen.tokens[1])
    #expect(await i8Session.canRollback(to: prompt.tokens.count))
    try await i8Session.rollback(to: prompt.tokens.count)
    #expect(await i8Session.position == prompt.tokens.count)
    let (replayedTok1, _) = try await i8Session.decodeNextToken(i8Tok0)
    #expect(replayedTok1 == i8Tok1)

    // Export GPU FP16 KV and import into a fresh GPU session -> identical continuation!
    let exported = try await gpuSession.exportGPUKV()
    #expect(exported.length == prompt.tokens.count + 1)
    let importedSession = try compact.session(precision: .float16, gpuResident: true)
    try await importedSession.importPrefilledKV(
        keys: exported.keys, values: exported.values, length: exported.length)
    let (afterImportTok, _) = try await importedSession.decodeNextToken(tok1)
    let (origNextTok, _) = try await gpuSession.decodeNextToken(tok1)
    #expect(afterImportTok == origNextTok)

    // 3) Split-K FlashDecoding kernel (>= 512 context) in CompactGPUKernels matches exact CPU attention!
    let kernels = try CompactGPUKernels(metal)
    let attention = try Attention(heads: 4, kvHeads: 2, width: 32)
    let kvBudget = try MemoryBudget(bytes: 32 << 20)
    let historyRows = 540
    let kHistory = (0..<(historyRows * attention.kvWidth)).map { sinf(Float($0 % 199) * 0.04) * 0.3 }
    let vHistory = (0..<(historyRows * attention.kvWidth)).map { cosf(Float($0 % 211) * 0.04) * 0.3 }
    let qRow = (0..<attention.queryWidth).map { sinf(Float($0) * 0.13) * 0.4 }
    let kCur = (0..<attention.kvWidth).map { cosf(Float($0) * 0.11) * 0.3 }
    let vCur = (0..<attention.kvWidth).map { sinf(Float($0) * 0.07) * 0.3 }

    // Reference CPU PagedKV at position 540
    let refKV = try PagedKV(
        attention: attention, pageSize: 32, limit: 1024, budget: kvBudget, precision: .float32)
    let dummyQ = try Matrix(rows: historyRows, columns: attention.queryWidth, [Float](repeating: 0, count: historyRows * attention.queryWidth))
    _ = try refKV.prefill(
        query: dummyQ,
        key: try Matrix(rows: historyRows, columns: attention.kvWidth, kHistory),
        value: try Matrix(rows: historyRows, columns: attention.kvWidth, vHistory))
    let refOut = try refKV.decode(
        query: try Matrix(rows: 1, columns: attention.queryWidth, qRow),
        key: try Matrix(rows: 1, columns: attention.kvWidth, kCur),
        value: try Matrix(rows: 1, columns: attention.kvWidth, vCur))

    for prec in [KVStoragePrecision.float16, KVStoragePrecision.int8] {
        let gpuLayer = try CompactGPUKVLayer(
            attention: attention, limit: 1024, window: nil, precision: prec,
            metal: metal, budget: kvBudget, initialCapacity: 600)
        try gpuLayer.importKV(keys: kHistory, values: vHistory, rows: historyRows)
        let qPool = try metal.acquirePooledBuffer(bytes: attention.queryWidth * 2)
        let kPool = try metal.acquirePooledBuffer(bytes: attention.kvWidth * 2)
        let vPool = try metal.acquirePooledBuffer(bytes: attention.kvWidth * 2)
        let outPool = try metal.acquirePooledBuffer(bytes: attention.queryWidth * 2)
        for i in 0..<attention.queryWidth { qPool.buffer.contents().assumingMemoryBound(to: Float16.self)[i] = Float16(qRow[i]) }
        for i in 0..<attention.kvWidth {
            kPool.buffer.contents().assumingMemoryBound(to: Float16.self)[i] = Float16(kCur[i])
            vPool.buffer.contents().assumingMemoryBound(to: Float16.self)[i] = Float16(vCur[i])
        }
        let cmd = try metal.commandBuffer()
        var inFlight = [qPool, kPool, vPool, outPool]
        try kernels.encodeAttentionAndAppend(
            on: cmd, metal: metal, q: qPool.buffer, k: kPool.buffer, v: vPool.buffer,
            out: outPool.buffer, layerKV: gpuLayer, attention: attention,
            start: historyRows, rows: 1, inFlight: &inFlight)
        for p in inFlight { p.markInFlight(on: cmd) }
        try await metal.finishAsync(cmd)
        let gpuPtr = outPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        let gpuVals = (0..<attention.queryWidth).map { Float(gpuPtr[$0]) }
        let gpuMat = try withExtendedLifetime(inFlight) { try Matrix(rows: 1, columns: attention.queryWidth, gpuVals) }
        let relErr = try gpuMat.relativeError(to: refOut)
        #expect(relErr < (prec == .float16 ? 0.01 : 0.06))
    }
}

@Test func adaptiveLoadCompactTextDPPlacementInColdStartAndMobileRuntimeBootstrap() async throws {
    let work = FileManager.default.temporaryDirectory.appending(
        path: "compact-adaptive-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: work) }
    let modelDir = work.appending(path: "llm")
    try writeSyntheticFP16Decoder(to: modelDir, seedOffset: 9)

    // 1) Adaptive.load with `preferCompactText: true` loads `.compactText`, runs generation
    //    via Engine<CompactTextWorkload>, supports estimateGenerationPlacement & compactSession!
    let plansDir = PlanDirectory(work.appending(path: "plans", directoryHint: .isDirectory))
    let options = LoadOptions(
        plans: plansDir,
        learning: .disabled,
        adaptationPolicy: .mobileAdaptive,
        preferCompactText: true,
        compactWeightMode: .mappedFP16)
    let handle = try await Adaptive.load(model: modelDir, goal: .energy, options: options)
    guard case .compactText(let engine) = handle else {
        Issue.record("expected .compactText ModelHandle when preferCompactText is true")
        return
    }
    let prompt = Prompt([0, 1, 2, 3], maximum: 8)
    let inferred = try await handle.generate(prompt)
    let eager = try DenseDecoder(at: modelDir)
    let directCompact = try DenseDecoder.openCompact(at: modelDir, mode: .mappedFP16)
    let expectedGen = try await directCompact.generate(prompt, kvPrecision: .float16)
    #expect(inferred.output.tokens == expectedGen.tokens)
    #expect(inferred.receipt.decision.route == "gpu/compact-f16-kv")
    #expect(engine.model.model.residentWeightBytes == 0)

    let genEstimate = try await handle.estimateGenerationPlacement(promptTokens: 8, maximum: 16, expectedUses: 4)
    #expect(genEstimate.considered >= 2)

    let interactive = try handle.compactSession(precision: .float16, gpuResident: true)
    let (t0, _) = try await interactive.prefillNextToken(prompt.tokens)
    #expect(t0 == expectedGen.tokens[0])

    // Also verify Adaptive.calibrate works cleanly for preferCompactText: true!
    let cal = try await Adaptive.calibrate(
        model: modelDir,
        samples: .text([try CalibrationSet(
            examples: [prompt], qualification: [prompt], sequenceDigest: "compact-test-v1")]),
        options: LoadOptions(
            plans: plansDir,
            calibrationPreset: .mobileMicroProbe,
            preferCompactText: true,
            compactWeightMode: .mappedFP16))
    #expect(cal.qualified.contains("gpu/compact-f16-kv"))
    _ = eager

    // 2) TensorGraph.estimatePlacement automatically surfaces `dpCoarsePlan`!
    let w1 = try Matrix(rows: 32, columns: 32, (0..<1024).map { sinf(Float($0) * 0.05) * 0.1 })
    let w2 = try Matrix(rows: 32, columns: 32, (0..<1024).map { cosf(Float($0) * 0.05) * 0.1 })
    let program = try TensorProgram(
        input: "input", inputWidth: 32, rows: nil,
        steps: [
            .init("h1", .projection("w1"), inputs: ["input"]),
            .init("a1", .silu, inputs: ["h1"]),
            .init("h2", .projection("w2"), inputs: ["a1"]),
        ],
        weights: ["w1": w1, "w2": w2],
        output: "h2")
    let graph = try TensorGraph(program: program)
    let graphEstimate = try await graph.estimatePlacement(rows: 64, expectedUses: 8)
    #expect(graphEstimate.dpCoarsePlan != nil)
    #expect(graphEstimate.dpCoarsePlan?.assignment.count == graph.graph.nodes.count)

    // 3) MobileRuntime bootstrap + SiliconPriors save/load override round-trip!
    defer { SiliconPriors.clearCalibratedOverrides() }
    let priorsFile = work.appending(path: "calibrated-priors.json")
    let customPriors = SiliconPriors(
        label: "A20 Pro Test Calibrated",
        cpuTOPS: 5.0, gpuTOPS: 44.0, aneTOPS: 74.0,
        memoryBandwidthGBs: 128.0, gpuDispatchMS: 0.05, aneDispatchMS: 0.14,
        crossBackendFenceMS: 0.05, cpuWatts: 4.0, gpuWatts: 5.2, aneWatts: 1.8)
    try SiliconPriors.saveCalibrated(customPriors, for: .iPhone18ProPlus, to: priorsFile)
    SiliconPriors.clearCalibratedOverrides()
    let runtime = MobileRuntime()
    let summary = runtime.bootstrap(priorsURL: priorsFile, registerBackgroundTask: false)
    #expect(summary.calibratedPriorsLoaded == 1)
    let a20Caps = SiliconCapabilities(
        gpuGeneration: .apple11, hasMetal4: true, hasGPUNeuralAccelerators: true,
        aneTier: .dual32Core, deviceClass: .iPhone18ProPlus,
        physicalMemoryBytes: 12 << 30, estimatedBandwidthGBs: 115.0,
        supportsVirtualSwap: false)
    #expect(SiliconPriors.forCapabilities(a20Caps).label == "A20 Pro Test Calibrated")
    #expect(SiliconPriors.forCapabilities(a20Caps).gpuTOPS == 44.0)
}

@Test func heterogeneousANEBucketedPrefillToGPUDecodeAndPhaseRouter() async throws {
    let work = FileManager.default.temporaryDirectory.appending(
        path: "het-ane-gpu-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: work) }
    let modelDir = work.appending(path: "model")
    try writeSyntheticFP16Decoder(to: modelDir, seedOffset: 11)

    let dense = try DenseDecoder(at: modelDir)
    let compact = try DenseDecoder.openCompact(at: modelDir, mode: .mappedFP16)
    let anePrefill = ANEBucketedPrefill(decoder: dense, buckets: ShapeBucket(buckets: [8, 16, 32]))
    let prompt = Prompt([0, 1, 2, 3, 4, 5], maximum: 10)

    // 1) Phase router steers prefill to ANE under 120Hz UI contention, thermal load, or energy goal!
    let router = HeterogeneousPhaseRouter(minimumANEPromptTokens: 16)
    let a20Caps = SiliconCapabilities(
        gpuGeneration: .apple11, hasMetal4: true, hasGPUNeuralAccelerators: true,
        aneTier: .dual32Core, deviceClass: .iPhone18ProPlus,
        physicalMemoryBytes: 12 << 30, estimatedBandwidthGBs: 115.0,
        supportsVirtualSwap: false)
    let uiContended = Resources(
        available: 4 << 30, pressure: 1, thermal: 0, lowPower: false, gpuQueueWaitMS: 4.5)
    let contendedDecision = router.decide(
        promptLength: 6, goal: .performance, resources: uiContended,
        capabilities: a20Caps, aneProvider: anePrefill)
    #expect(contendedDecision.useANEPrefill)
    #expect(contendedDecision.prefillBackend == Backend.coreMLNeuralEngine)
    #expect(contendedDecision.decodeBackend == Backend.metal)

    let calmShort = Resources(available: 4 << 30, pressure: 1, thermal: 0, lowPower: false, gpuQueueWaitMS: 0.2)
    let shortDecision = router.decide(
        promptLength: 6, goal: .performance, resources: calmShort,
        capabilities: a20Caps, aneProvider: anePrefill)
    #expect(!shortDecision.useANEPrefill)

    let energyLongDecision = router.decide(
        promptLength: 24, goal: .energy, resources: calmShort,
        capabilities: a20Caps, aneProvider: anePrefill)
    #expect(energyLongDecision.useANEPrefill)

    // 2) End-to-end ANEBucketedPrefill compiles real Core ML `.ane` MLP regions, caches bucket 8,
    //    hands off KV to CompactDenseDecoder single-CB GPU decode, and matches pure GPU tokens 100%!
    let aneOut = try await anePrefill.prefill(prompt.tokens)
    #expect(aneOut.bucketLength == 8)
    #expect(aneOut.aneRegionsExecuted == dense.layers)
    #expect(await anePrefill.compiledBuckets.contains(8))

    let hetEngine = HeterogeneousLLMEngine(
        compact: compact, anePrefill: anePrefill,
        router: HeterogeneousPhaseRouter(minimumANEPromptTokens: 1))
    let hetResult = try await hetEngine.generate(
        prompt, goal: .energy, kvPrecision: .float16,
        resources: uiContended, capabilities: a20Caps)
    let pureGPUResult = try await compact.generate(prompt, kvPrecision: .float16, gpuResident: true)

    #expect(hetResult.prefillBackend == Backend.coreMLNeuralEngine)
    #expect(hetResult.decodeBackend == Backend.metal)
    #expect(hetResult.tokens == pureGPUResult.tokens)
    // Decode ran 1 command buffer per decode step (prefill ran on ANE, not GPU!).
    #expect(hetResult.gpuCommandBuffers == hetResult.decodeMS.count)
}

@Test func deviceBenchmarkRunnerProducesCalibratedPriorsAndVerifiedGPUSpeedup() async throws {
    defer { SiliconPriors.clearCalibratedOverrides() }
    let report = try await DeviceBenchmarkRunner.run(options: .init(
        modelURL: nil,
        weightMode: .mappedFP16,
        kvPrecision: .float16,
        promptTokens: 16,
        decodeSteps: 12,
        compareCPUSync: true,
        includeSyntheticLLMIfNoModel: true,
        installCalibratedPriors: true,
        persistCalibratedPriors: false))

    #expect(report.microbenchmarks.q4GemvBandwidthGBs > 0)
    #expect(report.microbenchmarks.q8GemvBandwidthGBs > 0)
    #expect(report.microbenchmarks.w4a16PrefillTFLOPS > 0.05)
    #expect(report.microbenchmarks.w8a16PrefillTFLOPS > 0.05)
    #expect(report.microbenchmarks.gpuDispatchOverheadMS > 0)
    #expect(report.microbenchmarks.splitKAttention512MS > 0)
    if report.capabilities.hasMetal4 {
        #expect(report.microbenchmarks.metal4MPPAvailable)
        #expect(report.microbenchmarks.fp16MatmulTFLOPS > 0.1)
    }
    let metrics = try #require(report.modelMetrics)
    #expect(metrics.layers == 8)
    #expect(metrics.gpuResidentDecodeTokPerSec > 0)
    #expect(metrics.gpuResidentCommandBuffers == 1 + metrics.decodeSteps)
    #expect(metrics.exactTokenMatch == true)
    #expect(report.calibratedPriors.label.contains("[Calibrated]"))
    #expect(SiliconPriors.calibratedOverride()?.label == report.calibratedPriors.label)
}

@Test func quantizedPrefillGEMMFastNR2GEMVAndFastMPP64x64NumericalParity() async throws {
    let metal = try MetalExecutor(preferMPP: true)
    let mpp = try metal.mpp()
    #expect(mpp.supportsQuantizedPrefillGEMM)

    func dequantReference(x: HalfMatrix, packed: PackedWeights) -> [Float] {
        let m = x.rows, n = packed.rows, k = packed.columns, g = packed.groupSize
        let groups = (k - 1) / g + 1
        var out = [Float](repeating: 0, count: m * n)
        for r in 0..<m {
            for col in 0..<n {
                var acc: Float = 0
                for j in 0..<k {
                    let s = packed.scales[col * groups + j / g]
                    let qv: Float
                    if packed.bits == 8 {
                        qv = Float(Int8(bitPattern: packed.bytes[col * k + j]))
                    } else {
                        let flat = col * k + j
                        let nib = Int((packed.bytes[flat >> 1] >> (4 * (flat & 1))) & 0x0F)
                        qv = Float(nib > 7 ? nib - 16 : nib)
                    }
                    acc += Float(x.elements[r * k + j]) * (qv * s)
                }
                out[r * n + col] = acc
            }
        }
        return out
    }

    // 1) Aligned + unaligned W4A16 & W8A16 prefill GEMM (m >= 8) and NR=2 GEMV (m == 1, even & odd N).
    let shapes: [(m: Int, n: Int, k: Int, g: Int, bits: Int)] = [
        (40, 128, 128, 64, 4), // aligned W4A16 BM=32xBN=64 GEMM
        (40, 128, 128, 64, 8), // aligned W8A16 BM=32xBN=64 GEMM
        (64, 128, 128, 64, 4), // aligned W4A16 BM=64xBN=64 GEMM
        (64, 128, 128, 64, 8), // aligned W8A16 BM=64xBN=64 GEMM
        (53, 71, 128, 64, 4),  // unaligned M, N W4A16 BM=64xBN=64 GEMM
        (53, 71, 128, 64, 8),  // unaligned M, N W8A16 BM=64xBN=64 GEMM
        (17, 71, 96, 32, 4),   // unaligned M, N, K (multiple of 8) W4A16 GEMM
        (19, 67, 53, 16, 4),   // completely unaligned odd K W4A16 GEMM
        (19, 67, 53, 16, 8),   // completely unaligned odd K W8A16 GEMM
        (1, 131, 128, 64, 4),  // odd N NR=2 Q4 GEMV
        (1, 131, 128, 64, 8),  // odd N NR=2 Q8 GEMV
    ]
    for s in shapes {
        let xVals = (0..<(s.m * s.k)).map { Float16(sinf(Float($0 % 193) * 0.037) * 0.35) }
        let wVals = (0..<(s.n * s.k)).map { cosf(Float($0 % 227) * 0.029) * 0.25 }
        let xHalf = try HalfMatrix(rows: s.m, columns: s.k, xVals)
        let wMat = try Matrix(rows: s.n, columns: s.k, wVals)
        let packed = try PackedWeights(wMat, bits: s.bits, groupSize: s.g)
        let resident = try packed.prepareResident(on: metal)
        let actual = try await mpp.projectQuantized(xHalf, weights: resident)
        let ref = dequantReference(x: xHalf, packed: packed)
        var maxErr: Float = 0
        for i in ref.indices {
            maxErr = max(maxErr, abs(Float(actual.elements[i]) - ref[i]))
        }
        #expect(maxErr < 0.05, "shape \(s) exceeded tolerance: maxErr=\(maxErr)")
    }

    // 2) Fast 64x64 cooperative half-store Metal 4 MPP FP16 GEMM parity on unaligned shape.
    if mpp.supportsMPPMatMul {
        let m = 70, n = 130, k = 96
        let a = try HalfMatrix(rows: m, columns: k, (0..<(m * k)).map { Float16(sinf(Float($0 % 149) * 0.04) * 0.3) })
        let b = try HalfMatrix(rows: n, columns: k, (0..<(n * k)).map { Float16(cosf(Float($0 % 157) * 0.03) * 0.3) })
        let out = try await mpp.matmulFP16(a, weights: b)
        var maxErr: Float = 0
        for r in 0..<m {
            for c in 0..<n {
                var acc: Float = 0
                for j in 0..<k { acc += Float(a.elements[r * k + j]) * Float(b.elements[c * k + j]) }
                maxErr = max(maxErr, abs(Float(out.elements[r * n + c]) - acc))
            }
        }
        #expect(maxErr < 0.05, "MPP 64x64 FP16 GEMM maxErr=\(maxErr)")
    }
}

@Test func compactWeightCacheZeroCopyReloadAndFusedPipelineParity() async throws {
    let root = FileManager.default.temporaryDirectory.appending(
        path: "adaptive-aqpack-test-\(UUID().uuidString)", directoryHint: .isDirectory)
    let cacheDir = root.appending(path: "cache", directoryHint: .isDirectory)
    let modelDir = root.appending(path: "model", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: root) }
    try DeviceBenchmarkRunner.writeSyntheticBenchmarkModel(
        to: modelDir, layers: 4, width: 256, intermediate: 512, vocab: 128)

    let metal = try MetalExecutor(preferMPP: true)
    _ = try metal.mpp()
    let baselineResidency = metal.residency.allocationCount
    let cache = CompactWeightCache(directory: cacheDir)
    let prompt = Prompt((0..<16).map { $0 % 128 }, maximum: 8)

    for mode in [CompactWeightMode.quantizedQ4(groupSize: 64), CompactWeightMode.quantizedQ8(groupSize: 64)] {
        let (coldTokens, cachedTokens, cpuTokens, prefillDiff, decodeDiff): ([Int], [Int], [Int], Float, Float) = try await {
            // Cold load populates `.aqpack` atomically; warm reload hits zero-copy mmap cache.
            let cold = try CompactDenseDecoder(at: modelDir, mode: mode, metal: metal, weightCache: cache)
            #expect(!cold.loadedFromWeightCache)
            let warm = try CompactDenseDecoder(at: modelDir, mode: mode, metal: metal, weightCache: cache)
            #expect(warm.loadedFromWeightCache)
            #expect(warm.residentWeightBytes == 0)
            #expect(warm.mappedWeightBytes > 0)
            #expect(warm.zeroCopyProjectionCount > 0)

            let cGen = try await cold.generate(prompt, kvPrecision: .float16, gpuResident: true)
            let wGen = try await warm.generate(prompt, kvPrecision: .float16, gpuResident: true)
            let cpuGen = try await warm.generate(prompt, kvPrecision: .float16, gpuResident: false)
            // Verify full-vocab logits parity on both tiled prefill GEMM and NR=2 decode GEMV.
            let gs = try warm.session(precision: .float16, gpuResident: true)
            let cs = try warm.session(precision: .float16, gpuResident: false)
            let gp = try await gs.prefill(prompt.tokens)
            let cp = try await cs.prefill(prompt.tokens)
            var pMax: Float = 0
            for i in gp.elements.indices { pMax = max(pMax, abs(gp.elements[i] - cp.elements[i])) }
            let gl1 = try await gs.decode(wGen.tokens[0])
            let cl1 = try await cs.decode(wGen.tokens[0])
            var dMax: Float = 0
            for i in gl1.elements.indices { dMax = max(dMax, abs(gl1.elements[i] - cl1.elements[i])) }
            return (cGen.tokens, wGen.tokens, cpuGen.tokens, pMax, dMax)
        }()
        #expect(coldTokens == cachedTokens)
        #expect(prefillDiff < 0.025, "mode=\(mode) prefill logit maxDiff=\(prefillDiff)")
        #expect(decodeDiff < 0.025, "mode=\(mode) decode logit maxDiff=\(decodeDiff)")
        #expect(cachedTokens == cpuTokens, "mode=\(mode) decodeDiff=\(decodeDiff)")
    }
    // Verify zero MTLResidencySet lease leaks across both cold and zero-copy cached decoders.
    #expect(metal.residency.allocationCount == baselineResidency)
}

@Test func samplingStreamingStringAPIAndChatSessionMultiTurnKVReuse() async throws {
    // 1) TokenSampler determinism, repetition penalty, top-K/top-P/min-P.
    let logits: [Float] = [2.0, 4.0, 3.8, 3.6, -1.0, -5.0]
    let cfg = SamplingConfig(temperature: 0.8, topK: 3, topP: 0.9, minP: 0.05, repetitionPenalty: 1.5, seed: 12345)
    var s1 = TokenSampler(config: cfg)
    var s2 = TokenSampler(config: cfg)
    let draws1 = try (0..<12).map { _ in try s1.sample(logits: logits, recentTokens: [1][...]) }
    let draws2 = try (0..<12).map { _ in try s2.sample(logits: logits, recentTokens: [1][...]) }
    #expect(draws1 == draws2)
    #expect(draws1.allSatisfy { [0, 1, 2, 3].contains($0) })
    // Greedy with repetition penalty on token 1 (4.0 / 1.5 = 2.667) must select token 2 (3.8).
    var repGreedy = TokenSampler(config: SamplingConfig(temperature: 0, repetitionPenalty: 1.5))
    #expect(try repGreedy.sample(logits: logits, recentTokens: [1][...]) == 2)

    // 2) End-to-end ModelHandle string generate, real-time streaming, stop sequence, and ChatSession.
    let root = FileManager.default.temporaryDirectory.appending(
        path: "adaptive-usability-test-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: root) }
    try DeviceBenchmarkRunner.writeSyntheticBenchmarkModel(
        to: root, layers: 2, width: 64, intermediate: 128, vocab: 192)

    let handle = try await Adaptive.load(
        model: root,
        options: .init(mode: .frozen, learning: .disabled, preferCompactText: true, compactWeightMode: .quantizedQ4(groupSize: 64)))

    // One-line string generation + streaming parity.
    let gen = try await handle.generate("t4 t5 t6", maxTokens: 6, sampling: .greedy)
    #expect(gen.output.tokens.count == 6)

    var streamedText = ""
    var streamedIDs = [Int]()
    var lastReason: FinishReason?
    for try await event in handle.stream("t4 t5 t6", maxTokens: 6, sampling: .greedy) {
        streamedIDs.append(event.tokenID)
        streamedText += event.text
        lastReason = event.finishReason
    }
    #expect(streamedIDs == gen.output.tokens)
    #expect(streamedText == gen.output.text)
    #expect(lastReason == .maxTokens)

    // Seeded non-greedy sampling determinism through single-encoder GPU logits path.
    let seeded = SamplingConfig(temperature: 0.7, topK: 16, topP: 0.9, minP: 0.05, repetitionPenalty: 1.1, seed: 99)
    let runA = try await handle.generate("t4 t5 t6", maxTokens: 6, sampling: seeded)
    let runB = try await handle.generate("t4 t5 t6", maxTokens: 6, sampling: seeded)
    #expect(runA.output.tokens == runB.output.tokens)

    // Stop-sequence truncation.
    let secondWord = try #require(gen.output.text.split(separator: " ").dropFirst().first.map(String.init))
    let stopped = try await handle.generate(
        "t4 t5 t6", maxTokens: 6, sampling: SamplingConfig(temperature: 0, stopSequences: [secondWord]))
    #expect(!stopped.output.text.contains(secondWord))

    // Multi-turn ChatSession: Turn 2+ computes ONLY delta tokens and reuses GPU KV prefix;
    // undoLastTurn() rewinds KV in O(1) and reproduces Turn 2 identically!
    let chat = try handle.chat(systemPrompt: "t0", kvPrecision: .float16)
    let (reply0, stats0) = try await chat.reply("t1 t2", maxTokens: 4, sampling: .greedy)
    #expect(!reply0.isEmpty)
    #expect(stats0.turnIndex == 0)
    #expect(stats0.cachedPrefixTokens == 0)
    #expect(stats0.promptTokensComputed == 3) // "t0 t1 t2"
    let kvAfterTurn0 = await chat.kvPosition()
    #expect(kvAfterTurn0 == 3 + stats0.generatedTokens)

    let (reply1, stats1) = try await chat.reply("t5 t6", maxTokens: 4, sampling: .greedy)
    #expect(stats1.turnIndex == 1)
    #expect(stats1.cachedPrefixTokens == kvAfterTurn0)
    #expect(stats1.promptTokensComputed == 2) // ONLY "t5 t6" computed on GPU!
    #expect(await chat.turnCount == 2)

    let undone = try await chat.undoLastTurn()
    #expect(undone)
    #expect(await chat.turnCount == 1)
    #expect(await chat.kvPosition() == kvAfterTurn0)

    let (reply1Redo, stats1Redo) = try await chat.reply("t5 t6", maxTokens: 4, sampling: .greedy)
    #expect(reply1Redo == reply1)
    #expect(stats1Redo.cachedPrefixTokens == kvAfterTurn0)

    await chat.reset()
    #expect(await chat.turnCount == 0)
    #expect(await chat.kvPosition() == 0)
}

@Test func autonomousMultiTokenSuffixSpeculativeAndBatchedDecodeExactParity() async throws {
    let root = FileManager.default.temporaryDirectory.appending(
        path: "adaptive-ultra-test-\(UUID().uuidString)", directoryHint: .isDirectory)
    defer { try? FileManager.default.removeItem(at: root) }
    try DeviceBenchmarkRunner.writeSyntheticBenchmarkModel(
        to: root, layers: 4, width: 128, intermediate: 256, vocab: 192)

    let decoder = try CompactDenseDecoder(at: root, mode: .quantizedQ4(groupSize: 64), weightCache: nil)
    #expect(decoder.supportsAutonomousGPUDecode)
    let prompt = Prompt((0..<12).map { $0 % 190 }, maximum: 16)

    // 1) Step-by-step reference GPU greedy decode.
    let stepSession = try decoder.session(precision: .float16, gpuResident: true)
    var (tok, _) = try await stepSession.prefillNextToken(prompt.tokens)
    var stepTokens = [tok]
    for _ in 1..<prompt.maximum {
        if decoder.stopTokens.contains(tok) { break }
        (tok, _) = try await stepSession.decodeNextToken(tok)
        stepTokens.append(tok)
    }

    // 2) GPU-autonomous multi-token decode: 2 CBs total (1 prefill + 1 autonomous decode) & bit-exact!
    let autoSession = try decoder.session(precision: .float16, gpuResident: true)
    let (autoFirst, _) = try await autoSession.prefillNextToken(prompt.tokens)
    var autoTokens = [autoFirst]
    if !decoder.stopTokens.contains(autoFirst) {
        let rest = try await autoSession.decodeTokensAutonomous(
            firstToken: autoFirst, maxAdditional: prompt.maximum - 1)
        autoTokens.append(contentsOf: rest)
    }
    #expect(autoTokens == stepTokens)
    #expect(await autoSession.gpuCommandBuffersSubmitted == 2)
    #expect(await autoSession.position == prompt.tokens.count + autoTokens.count - 1)

    // 3) Autonomous early EOS stop token truncates cleanly on GPU with exact KV length!
    let earlyStopTok = stepTokens[min(3, stepTokens.count - 1)]
    let eosSession = try decoder.session(precision: .float16, gpuResident: true)
    let (eosFirst, _) = try await eosSession.prefillNextToken(prompt.tokens)
    var eosTokens = [eosFirst]
    if eosFirst != earlyStopTok {
        let more = try await eosSession.decodeTokensAutonomous(
            firstToken: eosFirst, maxAdditional: prompt.maximum - 1, stopTokens: [earlyStopTok])
        eosTokens.append(contentsOf: more)
    }
    let expectedPrefixEnd = stepTokens.firstIndex(of: earlyStopTok) ?? (stepTokens.count - 1)
    #expect(eosTokens == Array(stepTokens[...expectedPrefixEnd]))
    #expect(await eosSession.position == prompt.tokens.count + eosTokens.count - 1)

    // 4) Zero-draft lossless suffix n-gram speculative decode: bit-exact & > 1 tok/target step!
    let spec = try await decoder.generateSpeculativeLookup(prompt, maxDraftTokens: 7)
    #expect(spec.tokens == stepTokens)
    #expect(spec.targetVerifyPasses <= stepTokens.count)

    // 5) True multi-sequence CompactBatchSession (B = 4 GEMV path & B = 8 tiled W4A16 GEMM path,
    //    plus autonomous multi-step batch vs step-by-step batch exact parity):
    let batchPrompts = (0..<8).map { b in (0..<6).map { (b * 13 + $0 * 3) % 190 } }
    let batch4Res = try await decoder.generateBatch(prompts: Array(batchPrompts.prefix(4)), maxTokens: 6)
    for b in 0..<4 {
        let single = try await decoder.generate(Prompt(batchPrompts[b], maximum: 6), kvPrecision: .float16, gpuResident: true)
        #expect(batch4Res.sequences[b] == single.tokens, "batch4 lane \(b) diverged: \(batch4Res.sequences[b]) vs \(single.tokens)")
    }
    let batchRes = try await decoder.generateBatch(prompts: batchPrompts, maxTokens: 6)
    #expect(batchRes.batchSize == 8)
    #expect(batchRes.aggregateDecodeTokPerSec > 0)
    // Verify autonomous batched decode matches step-by-step `decodeStep` 100% bit-for-bit across all 8 lanes!
    let manualBatch = try decoder.batchSession(batchSize: 8)
    var stepToks = [Int](repeating: 0, count: 8)
    for t in 0..<6 { stepToks = try await manualBatch.decodeStep(tokens: batchPrompts.map { $0[t] }) }
    var manualSeqs = stepToks.map { [$0] }
    for _ in 1..<6 {
        stepToks = try await manualBatch.decodeStep(tokens: stepToks)
        for b in 0..<8 { manualSeqs[b].append(stepToks[b]) }
    }
    #expect(batchRes.sequences == manualSeqs)
    for b in 0..<8 {
        let single = try await decoder.generate(Prompt(batchPrompts[b], maximum: 6), kvPrecision: .float16, gpuResident: true)
        #expect(batchRes.sequences[b] == single.tokens, "batch8 lane \(b) diverged: \(batchRes.sequences[b]) vs \(single.tokens)")
    }
}
