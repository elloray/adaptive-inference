import Foundation
import Metal
import Synchronization

/// Persistent on-disk `MTLBinaryArchive` cache keyed by OS build, GPU name,
/// MSL language version, and shader source SHA-256. Caches compiled `MTLLibrary`
/// per source so multi-kernel shaders compile once (never N times), and publishes
/// `.metallib` archives via atomic `rename` to avoid concurrent write corruption.
final class MetalBinaryCache: @unchecked Sendable {
    private struct LibraryBox: @unchecked Sendable {
        let library: any MTLLibrary
    }

    private let device: any MTLDevice
    private let root: URL
    private let systemBuild: String
    private let pipelineLock = Mutex<[String: any MTLComputePipelineState]>([:])
    private let libraryLock = Mutex<[String: LibraryBox]>([:])
    private let compileCounter = Mutex<Int>(0)

    var libraryCompilationCount: Int { compileCounter.withLock { $0 } }

    init(device: any MTLDevice, directory: URL? = nil, systemBuild: String = HardwareProfile.current().systemBuild) {
        self.device = device
        #if os(iOS)
        let base = URL.applicationSupportDirectory
        #else
        let base = URL.cachesDirectory
        #endif
        var cacheRoot = directory ?? base.appending(path: "AdaptiveInference/metal-cache", directoryHint: .isDirectory)
        self.root = cacheRoot
        self.systemBuild = systemBuild
        try? FileManager.default.createDirectory(at: cacheRoot, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? cacheRoot.setResourceValues(values)
        Self.pruneStaleArchivesIfBuildChanged(in: cacheRoot, currentBuild: systemBuild)
    }

    /// Removes stale `.metallib` archives left behind by previous OS builds
    /// after an iOS/macOS OTA update so disk usage does not grow unbounded.
    private static func pruneStaleArchivesIfBuildChanged(in root: URL, currentBuild: String) {
        let fm = FileManager.default
        let stampURL = root.appending(path: "build-stamp.txt")
        let previous = try? String(contentsOf: stampURL, encoding: .utf8)
        guard previous != currentBuild else { return }
        if let files = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) {
            for file in files where file.pathExtension == "metallib" {
                try? fm.removeItem(at: file)
            }
        }
        try? Data(currentBuild.utf8).write(to: stampURL, options: .atomic)
    }

    private func archiveURL(for key: String) -> URL {
        let safe = Evidence.digest(Data("\(device.name)\t\(systemBuild)\t\(key)".utf8))
        return root.appending(path: safe + ".metallib")
    }

    private func compiledLibrary(
        source: String, sourceHash: String, languageVersion: MTLLanguageVersion?, mathMode: MTLMathMode
    ) throws -> any MTLLibrary {
        let versionTag = languageVersion.map { "\($0.rawValue)" } ?? "default"
        let libKey = "\(versionTag):\(mathMode.rawValue):\(sourceHash)"
        if let cached = libraryLock.withLock({ $0[libKey]?.library }) {
            return cached
        }
        let compileOptions = MTLCompileOptions()
        compileOptions.mathMode = mathMode
        if mathMode == .safe { compileOptions.mathFloatingPointFunctions = .precise }
        if let languageVersion { compileOptions.languageVersion = languageVersion }
        let built = try device.makeLibrary(source: source, options: compileOptions)
        compileCounter.withLock { $0 += 1 }
        return libraryLock.withLock { cache in
            if let existing = cache[libKey]?.library { return existing }
            cache[libKey] = LibraryBox(library: built)
            return built
        }
    }

    func pipeline(
        function name: String, source: String, languageVersion: MTLLanguageVersion? = nil,
        mathMode: MTLMathMode = .safe
    ) throws -> any MTLComputePipelineState {
        let versionTag = languageVersion.map { "\($0.rawValue)" } ?? "default"
        let sourceHash = Evidence.digest(Data(source.utf8))
        let cacheKey = "\(name):\(versionTag):\(mathMode.rawValue):\(sourceHash)"
        if let existing = pipelineLock.withLock({ $0[cacheKey] }) { return existing }

        let url = archiveURL(for: cacheKey)
        let archiveDesc = MTLBinaryArchiveDescriptor()
        if FileManager.default.fileExists(atPath: url.path) {
            archiveDesc.url = url
        }
        let archive = try? device.makeBinaryArchive(descriptor: archiveDesc)
        let library = try compiledLibrary(
            source: source, sourceHash: sourceHash, languageVersion: languageVersion, mathMode: mathMode)
        guard let fn = library.makeFunction(name: name) else {
            throw AdaptiveError("missing Metal function \(name)")
        }
        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = fn
        if let archive { desc.binaryArchives = [archive] }

        let pipeline = try device.makeComputePipelineState(
            descriptor: desc, options: [], reflection: nil)

        if let archive, !FileManager.default.fileExists(atPath: url.path) {
            let tmpURL = root.appending(path: ".tmp-\(UUID().uuidString).metallib")
            if (try? archive.addComputePipelineFunctions(descriptor: desc)) != nil,
                (try? archive.serialize(to: tmpURL)) != nil
            {
                if rename(tmpURL.path, url.path) != 0 {
                    try? FileManager.default.removeItem(at: tmpURL)
                }
            } else {
                try? FileManager.default.removeItem(at: tmpURL)
            }
        }
        return pipelineLock.withLock { cache in
            if let existing = cache[cacheKey] { return existing }
            cache[cacheKey] = pipeline
            return pipeline
        }
    }
}

/// Metal 4 + Metal Performance Primitives (`mpp::tensor_ops::matmul2d`) compute
/// engine targeting Apple Silicon GPU Neural Accelerators (iPhone 18 Pro A20 Pro /
/// Apple11, M5+ iPad Pro / Apple10) and Metal 4 on M4 macOS 27.
public final class Metal4MPPExecutor: Sendable {
    public enum FusedActivation: UInt32, Codable, Sendable {
        case none = 0
        case relu = 1
        case silu = 2
        case geluTanh = 3
    }

    private let metal: MetalExecutor
    private let capabilities: SiliconCapabilities
    private let matmulF16Pipeline: (any MTLComputePipelineState)?
    private let matmulF32Pipeline: (any MTLComputePipelineState)?
    private let gemvF16Pipeline: any MTLComputePipelineState
    private let gemvQ4F16Pipeline: any MTLComputePipelineState
    private let gemvQ8F16Pipeline: any MTLComputePipelineState
    private let lmHeadArgmaxF16Pipeline: any MTLComputePipelineState
    private let lmHeadArgmaxQ4Pipeline: any MTLComputePipelineState
    private let lmHeadArgmaxQ8Pipeline: any MTLComputePipelineState
    private let argmaxReducePipeline: any MTLComputePipelineState

    public var supportsMPPMatMul: Bool { matmulF16Pipeline != nil }
    public var targetsGPUNeuralAccelerators: Bool { capabilities.hasGPUNeuralAccelerators && supportsMPPMatMul }

    public init(_ metal: MetalExecutor) throws {
        self.metal = metal
        self.capabilities = SiliconCapabilities.current(device: metal.device)
        // Compile Metal 4 MPP matmul2d shaders using MSL 4.0 when Metal 4 is supported.
        if capabilities.hasMetal4 {
            self.matmulF16Pipeline = try? metal.binaryCache.pipeline(
                function: "adaptive_mpp_matmul_f16_nt", source: Self.mppSource,
                languageVersion: .version4_0, mathMode: .relaxed)
            self.matmulF32Pipeline = try? metal.binaryCache.pipeline(
                function: "adaptive_mpp_matmul_f32_nt", source: Self.mppSource,
                languageVersion: .version4_0, mathMode: .safe)
        } else {
            self.matmulF16Pipeline = nil
            self.matmulF32Pipeline = nil
        }
        self.gemvF16Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_gemv_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemvQ4F16Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_gemv_q4_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemvQ8F16Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_gemv_q8_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxF16Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxQ4Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_q4", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxQ8Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_q8", source: Self.quantizedSource, mathMode: .relaxed)
        self.argmaxReducePipeline = try metal.binaryCache.pipeline(
            function: "adaptive_argmax_reduce", source: Self.quantizedSource, mathMode: .safe)
    }

    /// Computes `C[M, N] = act(A[M, K] @ B[N, K]^T + bias)` in FP16 with FP32
    /// cooperative-tensor accumulation using Metal 4 `mpp::tensor_ops::matmul2d`.
    public func matmulFP16(
        _ a: HalfMatrix, weights b: HalfMatrix, bias: [Float16]? = nil,
        activation: FusedActivation = .none
    ) async throws -> HalfMatrix {
        try require(a.columns == b.columns, "MPP matmulFP16 dimension mismatch")
        if let bias { try require(bias.count == b.rows, "MPP matmulFP16 bias dimension mismatch") }
        guard let pipeline = matmulF16Pipeline else { throw AdmissionFailure.unavailable }

        let m = a.rows, n = b.rows, k = a.columns
        try require(m > 0 && n > 0 && k > 0, "empty MPP matmulFP16 tensor")
        let outElems = try product([m, n])
        try require(max(outElems, m * k, n * k) <= Int(UInt32.max), "MPP matmulFP16 index overflow")

        let aPool = try metal.acquirePooledBuffer(bytes: try product([m, k, 2]))
        _ = a.elements.withUnsafeBytes { memcpy(aPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let bPool = try metal.acquirePooledBuffer(bytes: try product([n, k, 2]))
        _ = b.elements.withUnsafeBytes { memcpy(bPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let cPool = try metal.acquirePooledBuffer(bytes: try product([m, n, 2]))
        let biasPool = try metal.acquirePooledBuffer(bytes: max(2, (bias?.count ?? 1) * 2))
        if let bias {
            _ = bias.withUnsafeBytes { memcpy(biasPool.buffer.contents(), $0.baseAddress!, $0.count) }
        } else {
            biasPool.buffer.contents().storeBytes(of: Float16(0), as: Float16.self)
        }

        let simdWidth = pipeline.threadExecutionWidth
        try require(pipeline.maxTotalThreadsPerThreadgroup >= simdWidth * 4, "MPP FP16 threadgroup too small")
        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no Metal 4 MPP compute encoder")
        }
        var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), activation.rawValue)
        var hasBias: UInt32 = bias == nil ? 0 : 1
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(aPool.buffer, offset: 0, index: 0)
        encoder.setBuffer(bPool.buffer, offset: 0, index: 1)
        encoder.setBuffer(cPool.buffer, offset: 0, index: 2)
        encoder.setBuffer(biasPool.buffer, offset: 0, index: 3)
        encoder.setBytes(&spec, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 4)
        encoder.setBytes(&hasBias, length: MemoryLayout<UInt32>.stride, index: 5)

        let tilesX = (n + 31) / 32
        let tilesY = (m + 63) / 64
        encoder.dispatchThreadgroups(
            MTLSize(width: tilesX, height: tilesY, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdWidth * 4, height: 1, depth: 1))
        encoder.endEncoding()
        for pool in [aPool, bPool, cPool, biasPool] { pool.markInFlight(on: command) }
        try await metal.finishAsync(command)

        let ptr = cPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        let out = Array(UnsafeBufferPointer(start: ptr, count: outElems))
        return try withExtendedLifetime((aPool, bPool, cPool, biasPool)) { try HalfMatrix(rows: m, columns: n, out) }
    }

    /// Synchronous Metal 4 `mpp::tensor_ops::matmul2d` FP32 GEMM used by
    /// `MetalExecutor.project` on Apple Silicon GPUs with Neural Accelerators.
    public func matmulFP32Sync(_ a: Matrix, weights b: Matrix) throws -> Matrix {
        try require(a.columns == b.columns, "MPP matmulFP32 dimension mismatch")
        guard let pipeline = matmulF32Pipeline else { throw AdmissionFailure.unavailable }

        let m = a.rows, n = b.rows, k = a.columns
        try require(m > 0 && n > 0 && k > 0, "empty MPP matmulFP32 tensor")
        let outElems = try product([m, n])
        let aElems = try product([m, k])
        let bElems = try product([n, k])
        try require(max(outElems, aElems, bElems) <= Int(UInt32.max), "MPP matmulFP32 index overflow")

        let aPool = try metal.acquirePooledBuffer(bytes: try product([aElems, 4]))
        _ = a.elements.withUnsafeBytes { memcpy(aPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let bPool = try metal.acquirePooledBuffer(bytes: try product([bElems, 4]))
        _ = b.elements.withUnsafeBytes { memcpy(bPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let cPool = try metal.acquirePooledBuffer(bytes: try product([outElems, 4]))

        let simdWidth = pipeline.threadExecutionWidth
        try require(pipeline.maxTotalThreadsPerThreadgroup >= simdWidth * 4, "MPP FP32 threadgroup too small")
        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no Metal 4 MPP FP32 compute encoder")
        }
        var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), 0)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(aPool.buffer, offset: 0, index: 0)
        encoder.setBuffer(bPool.buffer, offset: 0, index: 1)
        encoder.setBuffer(cPool.buffer, offset: 0, index: 2)
        encoder.setBytes(&spec, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 3)

        let tilesX = (n + 31) / 32
        let tilesY = (m + 31) / 32
        encoder.dispatchThreadgroups(
            MTLSize(width: tilesX, height: tilesY, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdWidth * 4, height: 1, depth: 1))
        encoder.endEncoding()
        for pool in [aPool, bPool, cPool] { pool.markInFlight(on: command) }
        try metal.finish(command)

        let ptr = cPool.buffer.contents().assumingMemoryBound(to: Float.self)
        let out = Array(UnsafeBufferPointer(start: ptr, count: outElems))
        return try withExtendedLifetime((aPool, bPool, cPool)) { try Matrix(rows: m, columns: n, out) }
    }

    @inline(__always)
    static func clampHalf(_ x: Float) -> Float16 {
        let limit = Float(Float16.greatestFiniteMagnitude)
        return Float16(min(limit, max(-limit, x)))
    }

    /// Encodes a single FP16-activation projection directly onto a caller-owned
    /// `MTLCommandBuffer` without committing or reading back to CPU. Uses Metal 4
    /// `mpp::tensor_ops::matmul2d` for multi-row FP16 projections and vectorized
    /// multi-row SIMD GEMV for single/few-token decode or Q4/Q8 weights.
    func encodeProjection(
        on command: any MTLCommandBuffer,
        input: any MTLBuffer,
        inputOffset: Int = 0,
        rows m: Int,
        target: BatchTarget,
        output: any MTLBuffer,
        outputOffset: Int = 0,
        inFlight: inout [PooledMetalBuffer]
    ) throws {
        let k = target.columns, n = target.rows
        try require(m > 0 && k > 0 && n > 0, "empty GPU-resident projection shape")
        let inElems = try product([m, k])
        let outElems = try product([m, n])
        let wElems = try product([n, k])
        try require(max(inElems, outElems, wElems) <= Int(UInt32.max), "GPU-resident projection index overflow")
        let inBytes = try product([inElems, 2])
        let outBytes = try product([outElems, 2])
        try require(
            inputOffset >= 0 && inputOffset.isMultiple(of: 2) && inputOffset + inBytes <= input.length
                && outputOffset >= 0 && outputOffset.isMultiple(of: 2) && outputOffset + outBytes <= output.length,
            "GPU-resident projection buffer out of bounds")

        var useMPPFP16 = false
        var dummyBiasPool: PooledMetalBuffer?
        if case .fp16(let weightBuffer, let weightOffset, _, _) = target {
            let wBytes = try product([wElems, 2])
            try require(
                weightOffset >= 0 && weightOffset.isMultiple(of: 2)
                    && weightOffset + wBytes <= weightBuffer.length,
                "GPU-resident FP16 weight buffer out of bounds")
            if m >= 8, let pipeline = matmulF16Pipeline,
                pipeline.maxTotalThreadsPerThreadgroup >= pipeline.threadExecutionWidth * 4
            {
                useMPPFP16 = true
                let biasPool = try metal.acquirePooledBuffer(bytes: 2)
                biasPool.buffer.contents().storeBytes(of: Float16(0), as: Float16.self)
                dummyBiasPool = biasPool
                inFlight.append(biasPool)
            }
        }

        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no GPU-resident projection encoder")
        }
        defer { encoder.endEncoding() }

        switch target {
        case .fp16(let weightBuffer, let weightOffset, _, _):
            if useMPPFP16, let pipeline = matmulF16Pipeline, let biasPool = dummyBiasPool {
                var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), 0)
                var hasBias: UInt32 = 0
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weightBuffer, offset: weightOffset, index: 1)
                encoder.setBuffer(output, offset: outputOffset, index: 2)
                encoder.setBuffer(biasPool.buffer, offset: 0, index: 3)
                encoder.setBytes(&spec, length: 16, index: 4)
                encoder.setBytes(&hasBias, length: 4, index: 5)
                let simdWidth = pipeline.threadExecutionWidth
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + 31) / 32, height: (m + 63) / 64, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: simdWidth * 4, height: 1, depth: 1))
            } else {
                let simdWidth = gemvF16Pipeline.threadExecutionWidth
                let simdGroups = min(4, max(1, gemvF16Pipeline.maxTotalThreadsPerThreadgroup / max(1, simdWidth)))
                var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(simdGroups), UInt32(m))
                encoder.setComputePipelineState(gemvF16Pipeline)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weightBuffer, offset: weightOffset, index: 1)
                encoder.setBuffer(output, offset: outputOffset, index: 2)
                encoder.setBytes(&spec, length: 16, index: 3)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + simdGroups - 1) / simdGroups, height: m, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: simdWidth * simdGroups, height: 1, depth: 1))
            }
        case .packed(let weights):
            let pipeline = weights.bits == 4 ? gemvQ4F16Pipeline : gemvQ8F16Pipeline
            let simdWidth = pipeline.threadExecutionWidth
            let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, simdWidth)))
            var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(weights.groupSize), UInt32(simdGroups))
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(input, offset: inputOffset, index: 0)
            encoder.setBuffer(weights.bytesBuffer, offset: 0, index: 1)
            encoder.setBuffer(weights.scalesBuffer, offset: 0, index: 2)
            encoder.setBuffer(output, offset: outputOffset, index: 3)
            encoder.setBytes(&spec, length: 16, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: (n + simdGroups - 1) / simdGroups, height: m, depth: 1),
                threadsPerThreadgroup: MTLSize(width: simdWidth * simdGroups, height: 1, depth: 1))
        }
    }

    /// Encodes `lm_head` vocabulary projection + parallel device-side argmax directly
    /// onto a caller-owned `MTLCommandBuffer` reading an FP16 hidden row already on GPU.
    func encodeLMHeadArgmax(
        on command: any MTLCommandBuffer,
        hidden: any MTLBuffer,
        hiddenOffset: Int = 0,
        target: BatchTarget,
        outVal: any MTLBuffer,
        outId: any MTLBuffer,
        inFlight: inout [PooledMetalBuffer]
    ) throws {
        let width = target.columns, vocabSize = target.rows
        try require(width > 0 && vocabSize > 0, "empty GPU-resident lm_head shape")
        let weightElems = try product([vocabSize, width])
        try require(weightElems <= Int(UInt32.max), "GPU-resident lm_head index overflow")
        let inBytes = try product([width, 2])
        try require(
            hiddenOffset >= 0 && hiddenOffset.isMultiple(of: 2) && hiddenOffset + inBytes <= hidden.length
                && outVal.length >= 4 && outId.length >= 4,
            "GPU-resident lm_head buffer out of bounds")

        let pipeline: any MTLComputePipelineState
        switch target {
        case .fp16(let weightBuffer, let weightOffset, _, _):
            let wBytes = try product([weightElems, 2])
            try require(
                weightOffset >= 0 && weightOffset.isMultiple(of: 2)
                    && weightOffset + wBytes <= weightBuffer.length,
                "GPU-resident FP16 lm_head buffer out of bounds")
            pipeline = lmHeadArgmaxF16Pipeline
        case .packed(let weights):
            try require(weights.bits == 4 || weights.bits == 8, "unsupported quantized lm_head bits")
            pipeline = weights.bits == 4 ? lmHeadArgmaxQ4Pipeline : lmHeadArgmaxQ8Pipeline
        }

        let w1 = pipeline.threadExecutionWidth
        let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, w1)))
        let groups = (vocabSize + simdGroups - 1) / simdGroups
        let partialVals = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        let partialIds = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        inFlight.append(partialVals)
        inFlight.append(partialIds)

        do {
            guard let enc1 = command.makeComputeCommandEncoder() else {
                throw AdaptiveError("no GPU-resident lm_head encoder")
            }
            defer { enc1.endEncoding() }
            enc1.setComputePipelineState(pipeline)
            switch target {
            case .fp16(let weightBuffer, let weightOffset, _, _):
                var spec = SIMD4<UInt32>(UInt32(width), UInt32(vocabSize), UInt32(groups), UInt32(simdGroups))
                enc1.setBuffer(hidden, offset: hiddenOffset, index: 0)
                enc1.setBuffer(weightBuffer, offset: weightOffset, index: 1)
                enc1.setBuffer(partialVals.buffer, offset: 0, index: 2)
                enc1.setBuffer(partialIds.buffer, offset: 0, index: 3)
                enc1.setBytes(&spec, length: 16, index: 4)
            case .packed(let weights):
                var spec = SIMD4<UInt32>(UInt32(width), UInt32(vocabSize), UInt32(weights.groupSize), UInt32(simdGroups))
                enc1.setBuffer(hidden, offset: hiddenOffset, index: 0)
                enc1.setBuffer(weights.bytesBuffer, offset: 0, index: 1)
                enc1.setBuffer(weights.scalesBuffer, offset: 0, index: 2)
                enc1.setBuffer(partialVals.buffer, offset: 0, index: 3)
                enc1.setBuffer(partialIds.buffer, offset: 0, index: 4)
                enc1.setBytes(&spec, length: 16, index: 5)
            }
            enc1.dispatchThreadgroups(
                MTLSize(width: groups, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: w1 * simdGroups, height: 1, depth: 1))
        }

        do {
            guard let enc2 = command.makeComputeCommandEncoder() else {
                throw AdaptiveError("no GPU-resident argmax reduce encoder")
            }
            defer { enc2.endEncoding() }
            var count = UInt32(groups)
            enc2.setComputePipelineState(argmaxReducePipeline)
            enc2.setBuffer(partialVals.buffer, offset: 0, index: 0)
            enc2.setBuffer(partialIds.buffer, offset: 0, index: 1)
            enc2.setBuffer(outVal, offset: 0, index: 2)
            enc2.setBuffer(outId, offset: 0, index: 3)
            enc2.setBytes(&count, length: 4, index: 4)
            let w2 = argmaxReducePipeline.threadExecutionWidth
            enc2.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: w2, height: 1, depth: 1))
        }
    }

    enum BatchTarget {
        case fp16(buffer: any MTLBuffer, offset: Int, rows: Int, columns: Int)
        case packed(ResidentPackedWeights)

        var rows: Int {
            switch self {
            case .fp16(_, _, let rows, _): return rows
            case .packed(let w): return w.rows
            }
        }

        var columns: Int {
            switch self {
            case .fp16(_, _, _, let columns): return columns
            case .packed(let w): return w.columns
            }
        }
    }

    /// Batches multiple projections sharing the exact same `input` matrix (e.g.,
    /// `Q/K/V` or `gate/up`) into ONE FP16 input upload and ONE GPU command buffer.
    func projectBatchSync(_ input: Matrix, targets: [BatchTarget]) throws -> [Matrix] {
        guard !targets.isEmpty else { return [] }
        let m = input.rows, k = input.columns
        try require(m > 0 && k > 0, "empty batched projection input")
        let inElems = try product([m, k])
        try require(inElems <= Int(UInt32.max), "batched projection input overflow")

        let xPool = try metal.acquirePooledBuffer(bytes: try product([inElems, 2]))
        let xHalfPtr = xPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<inElems { xHalfPtr[i] = Self.clampHalf(input.elements[i]) }

        let command = try metal.commandBuffer()
        var outputPools = [(pool: PooledMetalBuffer, rows: Int, cols: Int, count: Int)]()
        outputPools.reserveCapacity(targets.count)
        var dummyBiasPool: PooledMetalBuffer?

        for target in targets {
            let n = target.rows
            try require(target.columns == k && n > 0, "batched projection target mismatch")
            let outElems = try product([m, n])
            let wElems = try product([n, k])
            try require(max(outElems, wElems) <= Int(UInt32.max), "batched projection index overflow")
            // Validate bounds and allocate any bias buffer BEFORE opening the compute encoder
            // so a thrown error can never leave an active MTLComputeCommandEncoder unended.
            var useMPPFP16 = false
            if case .fp16(let weightBuffer, let weightOffset, _, _) = target {
                let wBytes = try product([wElems, 2])
                try require(
                    weightOffset >= 0 && weightOffset.isMultiple(of: 2)
                        && weightOffset + wBytes <= weightBuffer.length,
                    "batched FP16 weight buffer out of bounds")
                if m >= 8, let pipeline = matmulF16Pipeline,
                    pipeline.maxTotalThreadsPerThreadgroup >= pipeline.threadExecutionWidth * 4
                {
                    useMPPFP16 = true
                    if dummyBiasPool == nil {
                        let created = try metal.acquirePooledBuffer(bytes: 2)
                        created.buffer.contents().storeBytes(of: Float16(0), as: Float16.self)
                        dummyBiasPool = created
                    }
                }
            }
            let yPool = try metal.acquirePooledBuffer(bytes: try product([outElems, 2]))
            outputPools.append((yPool, m, n, outElems))

            guard let encoder = command.makeComputeCommandEncoder() else {
                throw AdaptiveError("no batched projection encoder")
            }
            defer { encoder.endEncoding() }
            switch target {
            case .fp16(let weightBuffer, let weightOffset, _, _):
                if useMPPFP16, let pipeline = matmulF16Pipeline, let biasPool = dummyBiasPool {
                    var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), 0)
                    var hasBias: UInt32 = 0
                    encoder.setComputePipelineState(pipeline)
                    encoder.setBuffer(xPool.buffer, offset: 0, index: 0)
                    encoder.setBuffer(weightBuffer, offset: weightOffset, index: 1)
                    encoder.setBuffer(yPool.buffer, offset: 0, index: 2)
                    encoder.setBuffer(biasPool.buffer, offset: 0, index: 3)
                    encoder.setBytes(&spec, length: 16, index: 4)
                    encoder.setBytes(&hasBias, length: 4, index: 5)
                    let simdWidth = pipeline.threadExecutionWidth
                    encoder.dispatchThreadgroups(
                        MTLSize(width: (n + 31) / 32, height: (m + 63) / 64, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: simdWidth * 4, height: 1, depth: 1))
                } else {
                    let simdWidth = gemvF16Pipeline.threadExecutionWidth
                    let simdGroups = min(4, max(1, gemvF16Pipeline.maxTotalThreadsPerThreadgroup / max(1, simdWidth)))
                    var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(simdGroups), UInt32(m))
                    encoder.setComputePipelineState(gemvF16Pipeline)
                    encoder.setBuffer(xPool.buffer, offset: 0, index: 0)
                    encoder.setBuffer(weightBuffer, offset: weightOffset, index: 1)
                    encoder.setBuffer(yPool.buffer, offset: 0, index: 2)
                    encoder.setBytes(&spec, length: 16, index: 3)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: (n + simdGroups - 1) / simdGroups, height: m, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: simdWidth * simdGroups, height: 1, depth: 1))
                }
            case .packed(let weights):
                let pipeline = weights.bits == 4 ? gemvQ4F16Pipeline : gemvQ8F16Pipeline
                let simdWidth = pipeline.threadExecutionWidth
                let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, simdWidth)))
                var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(weights.groupSize), UInt32(simdGroups))
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(xPool.buffer, offset: 0, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: 0, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: 0, index: 2)
                encoder.setBuffer(yPool.buffer, offset: 0, index: 3)
                encoder.setBytes(&spec, length: 16, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + simdGroups - 1) / simdGroups, height: m, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: simdWidth * simdGroups, height: 1, depth: 1))
            }
            yPool.markInFlight(on: command)
        }
        xPool.markInFlight(on: command)
        dummyBiasPool?.markInFlight(on: command)
        try metal.finish(command)

        return try withExtendedLifetime((xPool, dummyBiasPool, outputPools)) {
            try outputPools.map { item in
                let ptr = item.pool.buffer.contents().assumingMemoryBound(to: Float16.self)
                var out = [Float](repeating: 0, count: item.count)
                for i in 0..<item.count { out[i] = Float(ptr[i]) }
                return try Matrix(rows: item.rows, columns: item.cols, out)
            }
        }
    }

    /// Zero-copy FP16 weight projection directly reading an `mmap`-aliased or
    /// GPU-resident FP16 `MTLBuffer` at `weightOffset` without inflating to FP32.
    /// Dispatches Metal 4 `mpp::tensor_ops::matmul2d` for multi-row prefill and
    /// vectorized multi-row SIMD FP16 GEMV for single/few-token decode.
    public func projectFP16BufferSync(
        _ input: Matrix, weightBuffer: any MTLBuffer, weightOffset: Int,
        rows n: Int, columns k: Int
    ) throws -> Matrix {
        try require(input.columns == k && input.rows > 0 && n > 0 && k > 0, "invalid FP16 projection shape")
        let m = input.rows
        let outElems = try product([m, n])
        let inElems = try product([m, k])
        let wElems = try product([n, k])
        try require(max(outElems, inElems, wElems) <= Int(UInt32.max), "FP16 projection index overflow")
        let wBytes = try product([wElems, 2])
        try require(
            weightOffset >= 0 && weightOffset.isMultiple(of: 2) && weightOffset + wBytes <= weightBuffer.length,
            "FP16 weight buffer out of bounds")

        let xPool = try metal.acquirePooledBuffer(bytes: try product([inElems, 2]))
        let xHalfPtr = xPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<inElems { xHalfPtr[i] = Self.clampHalf(input.elements[i]) }
        let yPool = try metal.acquirePooledBuffer(bytes: try product([outElems, 2]))

        let useMPP = m >= 8
            && (matmulF16Pipeline.map { $0.maxTotalThreadsPerThreadgroup >= $0.threadExecutionWidth * 4 } ?? false)
        var dummyBiasPool: PooledMetalBuffer?
        if useMPP {
            let biasPool = try metal.acquirePooledBuffer(bytes: 2)
            biasPool.buffer.contents().storeBytes(of: Float16(0), as: Float16.self)
            dummyBiasPool = biasPool
        }
        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no FP16 projection encoder")
        }
        if useMPP, let pipeline = matmulF16Pipeline, let biasPool = dummyBiasPool {
            var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), 0)
            var hasBias: UInt32 = 0
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(xPool.buffer, offset: 0, index: 0)
            encoder.setBuffer(weightBuffer, offset: weightOffset, index: 1)
            encoder.setBuffer(yPool.buffer, offset: 0, index: 2)
            encoder.setBuffer(biasPool.buffer, offset: 0, index: 3)
            encoder.setBytes(&spec, length: 16, index: 4)
            encoder.setBytes(&hasBias, length: 4, index: 5)
            let simdWidth = pipeline.threadExecutionWidth
            encoder.dispatchThreadgroups(
                MTLSize(width: (n + 31) / 32, height: (m + 63) / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: simdWidth * 4, height: 1, depth: 1))
        } else {
            let simdWidth = gemvF16Pipeline.threadExecutionWidth
            let simdGroups = min(4, max(1, gemvF16Pipeline.maxTotalThreadsPerThreadgroup / max(1, simdWidth)))
            var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(simdGroups), UInt32(m))
            encoder.setComputePipelineState(gemvF16Pipeline)
            encoder.setBuffer(xPool.buffer, offset: 0, index: 0)
            encoder.setBuffer(weightBuffer, offset: weightOffset, index: 1)
            encoder.setBuffer(yPool.buffer, offset: 0, index: 2)
            encoder.setBytes(&spec, length: 16, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: (n + simdGroups - 1) / simdGroups, height: m, depth: 1),
                threadsPerThreadgroup: MTLSize(width: simdWidth * simdGroups, height: 1, depth: 1))
        }
        encoder.endEncoding()
        xPool.markInFlight(on: command)
        yPool.markInFlight(on: command)
        dummyBiasPool?.markInFlight(on: command)
        try metal.finish(command)

        let yHalfPtr = yPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        var out = [Float](repeating: 0, count: outElems)
        for i in 0..<outElems { out[i] = Float(yHalfPtr[i]) }
        return try withExtendedLifetime((xPool, yPool, dummyBiasPool)) {
            try Matrix(rows: m, columns: n, out)
        }
    }

    /// Synchronous Q4/Q8 quantized projection using FP16 activations and
    /// GPU-resident `ResidentPackedWeights`.
    public func projectQuantizedSync(
        _ input: Matrix, weights: ResidentPackedWeights
    ) throws -> Matrix {
        try require(input.columns == weights.columns, "quantized GEMV dimension mismatch")
        let rows = input.rows, n = weights.rows, k = weights.columns
        try require(rows > 0 && n > 0 && k > 0, "empty quantized GEMV tensor")
        let outElems = try product([rows, n])
        let inElems = try product([rows, k])
        let wElems = try product([n, k])
        try require(max(outElems, inElems, wElems) <= Int(UInt32.max), "quantized GEMV index overflow")

        let pipeline = weights.bits == 4 ? gemvQ4F16Pipeline : gemvQ8F16Pipeline
        let xPool = try metal.acquirePooledBuffer(bytes: try product([inElems, 2]))
        let xPtr = xPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<inElems { xPtr[i] = Self.clampHalf(input.elements[i]) }
        let yPool = try metal.acquirePooledBuffer(bytes: try product([outElems, 2]))

        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no quantized GEMV encoder")
        }
        let simdWidth = pipeline.threadExecutionWidth
        let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, simdWidth)))
        var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(weights.groupSize), UInt32(simdGroups))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(xPool.buffer, offset: 0, index: 0)
        encoder.setBuffer(weights.bytesBuffer, offset: 0, index: 1)
        encoder.setBuffer(weights.scalesBuffer, offset: 0, index: 2)
        encoder.setBuffer(yPool.buffer, offset: 0, index: 3)
        encoder.setBytes(&spec, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: (n + simdGroups - 1) / simdGroups, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdWidth * simdGroups, height: 1, depth: 1))
        encoder.endEncoding()
        xPool.markInFlight(on: command)
        yPool.markInFlight(on: command)
        try metal.finish(command)

        let yPtr = yPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        var out = [Float](repeating: 0, count: outElems)
        for i in 0..<outElems { out[i] = Float(yPtr[i]) }
        return try withExtendedLifetime((xPool, yPool)) { try Matrix(rows: rows, columns: n, out) }
    }

    /// Computes `C[M, N] = A[M, K] @ B[N, K]^T` in FP32 using Metal 4 `mpp::tensor_ops::matmul2d`.
    public func matmulFP32(_ a: Matrix, weights b: Matrix) async throws -> Matrix {
        try require(a.columns == b.columns, "MPP matmulFP32 dimension mismatch")
        guard let pipeline = matmulF32Pipeline else { throw AdmissionFailure.unavailable }

        let m = a.rows, n = b.rows, k = a.columns
        try require(m > 0 && n > 0 && k > 0, "empty MPP matmulFP32 tensor")
        let outElems = try product([m, n])
        try require(max(outElems, m * k, n * k) <= Int(UInt32.max), "MPP matmulFP32 index overflow")

        let aPool = try metal.acquirePooledBuffer(bytes: try product([m, k, 4]))
        _ = a.elements.withUnsafeBytes { memcpy(aPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let bPool = try metal.acquirePooledBuffer(bytes: try product([n, k, 4]))
        _ = b.elements.withUnsafeBytes { memcpy(bPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let cPool = try metal.acquirePooledBuffer(bytes: try product([m, n, 4]))

        let simdWidth = pipeline.threadExecutionWidth
        try require(pipeline.maxTotalThreadsPerThreadgroup >= simdWidth * 4, "MPP FP32 threadgroup too small")
        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no Metal 4 MPP FP32 compute encoder")
        }
        var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), 0)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(aPool.buffer, offset: 0, index: 0)
        encoder.setBuffer(bPool.buffer, offset: 0, index: 1)
        encoder.setBuffer(cPool.buffer, offset: 0, index: 2)
        encoder.setBytes(&spec, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 3)

        let tilesX = (n + 31) / 32
        let tilesY = (m + 31) / 32
        encoder.dispatchThreadgroups(
            MTLSize(width: tilesX, height: tilesY, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdWidth * 4, height: 1, depth: 1))
        encoder.endEncoding()
        for pool in [aPool, bPool, cPool] { pool.markInFlight(on: command) }
        try await metal.finishAsync(command)

        let ptr = cPool.buffer.contents().assumingMemoryBound(to: Float.self)
        let out = Array(UnsafeBufferPointer(start: ptr, count: outElems))
        return try withExtendedLifetime((aPool, bPool, cPool)) { try Matrix(rows: m, columns: n, out) }
    }

    /// High-throughput multi-row SIMD quantized GEMV (`bits == 4` or `8`) using
    /// persistent GPU-resident weights and FP16 activations with FP32 accumulation.
    public func projectQuantized(
        _ input: HalfMatrix, weights: ResidentPackedWeights
    ) async throws -> HalfMatrix {
        try require(input.columns == weights.columns, "quantized GEMV dimension mismatch")
        let rows = input.rows, n = weights.rows, k = weights.columns
        try require(rows > 0 && n > 0 && k > 0, "empty quantized GEMV tensor")
        let outElems = try product([rows, n])
        let inElems = try product([rows, k])
        let wElems = try product([n, k])
        try require(max(outElems, inElems, wElems) <= Int(UInt32.max), "quantized GEMV index overflow")
        let pipeline = weights.bits == 4 ? gemvQ4F16Pipeline : gemvQ8F16Pipeline
        let xPool = try metal.acquirePooledBuffer(bytes: try product([rows, k, 2]))
        _ = input.elements.withUnsafeBytes { memcpy(xPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let yPool = try metal.acquirePooledBuffer(bytes: try product([outElems, 2]))

        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no quantized GEMV encoder")
        }
        let simdWidth = pipeline.threadExecutionWidth
        let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, simdWidth)))
        var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(weights.groupSize), UInt32(simdGroups))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(xPool.buffer, offset: 0, index: 0)
        encoder.setBuffer(weights.bytesBuffer, offset: 0, index: 1)
        encoder.setBuffer(weights.scalesBuffer, offset: 0, index: 2)
        encoder.setBuffer(yPool.buffer, offset: 0, index: 3)
        encoder.setBytes(&spec, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 4)

        let groupsN = (n + simdGroups - 1) / simdGroups
        encoder.dispatchThreadgroups(
            MTLSize(width: groupsN, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: simdWidth * simdGroups, height: 1, depth: 1))
        encoder.endEncoding()
        xPool.markInFlight(on: command)
        yPool.markInFlight(on: command)
        try await metal.finishAsync(command)

        let ptr = yPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        let out = Array(UnsafeBufferPointer(start: ptr, count: outElems))
        return try withExtendedLifetime((xPool, yPool)) { try HalfMatrix(rows: rows, columns: n, out) }
    }

    /// Computes vocabulary logits on GPU in FP16 and performs device-side parallel
    /// argmax, returning only the winning token ID and logit value (eliminating
    /// 150K-vocab logit readbacks to CPU).
    public func argmaxLMHeadFP16(
        hidden: [Float16], weightBuffer: any MTLBuffer, vocabSize: Int, width: Int, weightOffset: Int = 0
    ) async throws -> (token: Int, logit: Float) {
        try require(hidden.count == width && vocabSize > 0 && width > 0, "invalid FP16 lm_head shape")
        let weightElems = try product([vocabSize, width])
        try require(weightElems <= Int(UInt32.max), "FP16 lm_head index overflow")
        let xPool = try metal.acquirePooledBuffer(bytes: try product([width, 2]))
        _ = hidden.withUnsafeBytes { memcpy(xPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let w1 = lmHeadArgmaxF16Pipeline.threadExecutionWidth
        let simdGroups = min(4, max(1, lmHeadArgmaxF16Pipeline.maxTotalThreadsPerThreadgroup / max(1, w1)))
        let groups = (vocabSize + simdGroups - 1) / simdGroups
        let partialVals = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        let partialIds = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        let finalVal = try metal.acquirePooledBuffer(bytes: 4)
        let finalId = try metal.acquirePooledBuffer(bytes: 4)

        let command = try metal.commandBuffer()
        guard let enc1 = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no lm_head encoder")
        }
        var spec = SIMD4<UInt32>(UInt32(width), UInt32(vocabSize), UInt32(groups), UInt32(simdGroups))
        enc1.setComputePipelineState(lmHeadArgmaxF16Pipeline)
        enc1.setBuffer(xPool.buffer, offset: 0, index: 0)
        enc1.setBuffer(weightBuffer, offset: weightOffset, index: 1)
        enc1.setBuffer(partialVals.buffer, offset: 0, index: 2)
        enc1.setBuffer(partialIds.buffer, offset: 0, index: 3)
        enc1.setBytes(&spec, length: 16, index: 4)
        enc1.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w1 * simdGroups, height: 1, depth: 1))
        enc1.endEncoding()

        guard let enc2 = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no argmax reduce encoder")
        }
        var count = UInt32(groups)
        enc2.setComputePipelineState(argmaxReducePipeline)
        enc2.setBuffer(partialVals.buffer, offset: 0, index: 0)
        enc2.setBuffer(partialIds.buffer, offset: 0, index: 1)
        enc2.setBuffer(finalVal.buffer, offset: 0, index: 2)
        enc2.setBuffer(finalId.buffer, offset: 0, index: 3)
        enc2.setBytes(&count, length: 4, index: 4)
        let w2 = argmaxReducePipeline.threadExecutionWidth
        enc2.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w2, height: 1, depth: 1))
        enc2.endEncoding()

        for pool in [xPool, partialVals, partialIds, finalVal, finalId] { pool.markInFlight(on: command) }
        try await metal.finishAsync(command)
        let token = Int(finalId.buffer.contents().load(as: UInt32.self))
        let logit = finalVal.buffer.contents().load(as: Float.self)
        return withExtendedLifetime((xPool, partialVals, partialIds, finalVal, finalId)) { (token, logit) }
    }

    /// Computes quantized 4-bit `lm_head` projection + device-side parallel argmax.
    public func argmaxLMHeadQ4(
        hidden: [Float16], weights: ResidentPackedWeights
    ) async throws -> (token: Int, logit: Float) {
        try require(weights.bits == 4 && hidden.count == weights.columns, "invalid Q4 lm_head shape")
        let vocabSize = weights.rows, width = weights.columns
        try require(vocabSize > 0 && width > 0, "empty Q4 lm_head shape")
        let q4WeightElems = try product([vocabSize, width])
        try require(q4WeightElems <= Int(UInt32.max), "Q4 lm_head index overflow")
        let xPool = try metal.acquirePooledBuffer(bytes: try product([width, 2]))
        _ = hidden.withUnsafeBytes { memcpy(xPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let w1 = lmHeadArgmaxQ4Pipeline.threadExecutionWidth
        let simdGroups = min(4, max(1, lmHeadArgmaxQ4Pipeline.maxTotalThreadsPerThreadgroup / max(1, w1)))
        let groups = (vocabSize + simdGroups - 1) / simdGroups
        let partialVals = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        let partialIds = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        let finalVal = try metal.acquirePooledBuffer(bytes: 4)
        let finalId = try metal.acquirePooledBuffer(bytes: 4)

        let command = try metal.commandBuffer()
        guard let enc1 = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no Q4 lm_head encoder")
        }
        var spec = SIMD4<UInt32>(UInt32(width), UInt32(vocabSize), UInt32(weights.groupSize), UInt32(simdGroups))
        enc1.setComputePipelineState(lmHeadArgmaxQ4Pipeline)
        enc1.setBuffer(xPool.buffer, offset: 0, index: 0)
        enc1.setBuffer(weights.bytesBuffer, offset: 0, index: 1)
        enc1.setBuffer(weights.scalesBuffer, offset: 0, index: 2)
        enc1.setBuffer(partialVals.buffer, offset: 0, index: 3)
        enc1.setBuffer(partialIds.buffer, offset: 0, index: 4)
        enc1.setBytes(&spec, length: 16, index: 5)
        enc1.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w1 * simdGroups, height: 1, depth: 1))
        enc1.endEncoding()

        guard let enc2 = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no Q4 argmax reduce encoder")
        }
        var count = UInt32(groups)
        enc2.setComputePipelineState(argmaxReducePipeline)
        enc2.setBuffer(partialVals.buffer, offset: 0, index: 0)
        enc2.setBuffer(partialIds.buffer, offset: 0, index: 1)
        enc2.setBuffer(finalVal.buffer, offset: 0, index: 2)
        enc2.setBuffer(finalId.buffer, offset: 0, index: 3)
        enc2.setBytes(&count, length: 4, index: 4)
        let w2 = argmaxReducePipeline.threadExecutionWidth
        enc2.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w2, height: 1, depth: 1))
        enc2.endEncoding()

        for pool in [xPool, partialVals, partialIds, finalVal, finalId] { pool.markInFlight(on: command) }
        try await metal.finishAsync(command)
        let token = Int(finalId.buffer.contents().load(as: UInt32.self))
        let logit = finalVal.buffer.contents().load(as: Float.self)
        return withExtendedLifetime((xPool, partialVals, partialIds, finalVal, finalId)) { (token, logit) }
    }

    /// Computes quantized 8-bit `lm_head` projection + device-side parallel argmax.
    public func argmaxLMHeadQ8(
        hidden: [Float16], weights: ResidentPackedWeights
    ) async throws -> (token: Int, logit: Float) {
        try require(weights.bits == 8 && hidden.count == weights.columns, "invalid Q8 lm_head shape")
        let vocabSize = weights.rows, width = weights.columns
        try require(vocabSize > 0 && width > 0, "empty Q8 lm_head shape")
        let q8WeightElems = try product([vocabSize, width])
        try require(q8WeightElems <= Int(UInt32.max), "Q8 lm_head index overflow")
        let xPool = try metal.acquirePooledBuffer(bytes: try product([width, 2]))
        _ = hidden.withUnsafeBytes { memcpy(xPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let w1 = lmHeadArgmaxQ8Pipeline.threadExecutionWidth
        let simdGroups = min(4, max(1, lmHeadArgmaxQ8Pipeline.maxTotalThreadsPerThreadgroup / max(1, w1)))
        let groups = (vocabSize + simdGroups - 1) / simdGroups
        let partialVals = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        let partialIds = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        let finalVal = try metal.acquirePooledBuffer(bytes: 4)
        let finalId = try metal.acquirePooledBuffer(bytes: 4)

        let command = try metal.commandBuffer()
        guard let enc1 = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no Q8 lm_head encoder")
        }
        var spec = SIMD4<UInt32>(UInt32(width), UInt32(vocabSize), UInt32(weights.groupSize), UInt32(simdGroups))
        enc1.setComputePipelineState(lmHeadArgmaxQ8Pipeline)
        enc1.setBuffer(xPool.buffer, offset: 0, index: 0)
        enc1.setBuffer(weights.bytesBuffer, offset: 0, index: 1)
        enc1.setBuffer(weights.scalesBuffer, offset: 0, index: 2)
        enc1.setBuffer(partialVals.buffer, offset: 0, index: 3)
        enc1.setBuffer(partialIds.buffer, offset: 0, index: 4)
        enc1.setBytes(&spec, length: 16, index: 5)
        enc1.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w1 * simdGroups, height: 1, depth: 1))
        enc1.endEncoding()

        guard let enc2 = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no Q8 argmax reduce encoder")
        }
        var count = UInt32(groups)
        enc2.setComputePipelineState(argmaxReducePipeline)
        enc2.setBuffer(partialVals.buffer, offset: 0, index: 0)
        enc2.setBuffer(partialIds.buffer, offset: 0, index: 1)
        enc2.setBuffer(finalVal.buffer, offset: 0, index: 2)
        enc2.setBuffer(finalId.buffer, offset: 0, index: 3)
        enc2.setBytes(&count, length: 4, index: 4)
        let w2 = argmaxReducePipeline.threadExecutionWidth
        enc2.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w2, height: 1, depth: 1))
        enc2.endEncoding()

        for pool in [xPool, partialVals, partialIds, finalVal, finalId] { pool.markInFlight(on: command) }
        try await metal.finishAsync(command)
        let token = Int(finalId.buffer.contents().load(as: UInt32.self))
        let logit = finalVal.buffer.contents().load(as: Float.self)
        return withExtendedLifetime((xPool, partialVals, partialIds, finalVal, finalId)) { (token, logit) }
    }

    // MARK: - Metal 4 MPP MSL 4.0 Shaders

    private static let mppSource = """
        #include <metal_stdlib>
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        inline float apply_act(float v, uint kind) {
            if (kind == 1u) return max(v, 0.0f);
            if (kind == 2u) {
                float e = exp(-fabs(v));
                return v >= 0.0f ? v / (1.0f + e) : v * e / (1.0f + e);
            }
            if (kind == 3u) {
                return 0.5f * v * (1.0f + tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
            }
            return v;
        }

        kernel void adaptive_mpp_matmul_f16_nt(
            device half *aPtr [[buffer(0)]],
            device half *bPtr [[buffer(1)]],
            device half *cPtr [[buffer(2)]],
            device const half *biasPtr [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            constant uint &hasBias [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            int32_t M = int32_t(spec.x);
            int32_t N = int32_t(spec.y);
            int32_t K = int32_t(spec.z);
            uint act = spec.w;

            // Row-major [M, K] -> extents(K, M); row-major B[N, K] (NT) -> extents(K, N).
            // Metal 4 MPP cooperative tensor requires non-const element types in `tensor<>`.
            auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                aPtr, dextents<int32_t, 2>(K, M));
            auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                bPtr, dextents<int32_t, 2>(K, N));

            constexpr auto desc = matmul2d_descriptor(
                64, 32, static_cast<int>(dynamic_extent), false, true, false);
            matmul2d<desc, execution_simdgroups<4>> op;

            int32_t row0 = int32_t(tgid.y) * 64;
            int32_t col0 = int32_t(tgid.x) * 32;
            auto mA = A.slice(0, row0);
            auto mB = B.slice(0, col0);

            auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
            op.run(mA, mB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    int32_t col = col0 + int32_t(idx[0]);
                    int32_t row = row0 + int32_t(idx[1]);
                    if (row < M && col < N) {
                        float v = cT[i];
                        if (hasBias != 0u) v += float(biasPtr[col]);
                        if (act != 0u) v = apply_act(v, act);
                        cPtr[row * N + col] = half(clamp(v, -65504.0f, 65504.0f));
                    }
                }
            }
        }

        kernel void adaptive_mpp_matmul_f32_nt(
            device float *aPtr [[buffer(0)]],
            device float *bPtr [[buffer(1)]],
            device float *cPtr [[buffer(2)]],
            constant uint4 &spec [[buffer(3)]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            int32_t M = int32_t(spec.x);
            int32_t N = int32_t(spec.y);
            int32_t K = int32_t(spec.z);

            auto A = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                aPtr, dextents<int32_t, 2>(K, M));
            auto B = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                bPtr, dextents<int32_t, 2>(K, N));
            auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                cPtr, dextents<int32_t, 2>(N, M));

            constexpr auto desc = matmul2d_descriptor(
                32, 32, static_cast<int>(dynamic_extent), false, true, false);
            matmul2d<desc, execution_simdgroups<4>> op;

            int32_t row0 = int32_t(tgid.y) * 32;
            int32_t col0 = int32_t(tgid.x) * 32;
            auto mA = A.slice(0, row0);
            auto mB = B.slice(0, col0);
            auto mC = C.slice(col0, row0);

            auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
            op.run(mA, mB, cT);
            cT.store(mC);
        }
        """

    // MARK: - High-Throughput Vectorized Quantized GEMV & Device-Side LM Head Argmax

    private static let quantizedSource = """
        #include <metal_stdlib>
        using namespace metal;

        kernel void adaptive_gemv_f16(
            device const half *x [[buffer(0)]],
            device const half *w [[buffer(1)]],
            device half *y [[buffer(2)]],
            constant uint4 &spec [[buffer(3)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            uint K = spec.x, N = spec.y, sg = spec.z;
            uint outCol = tgid.x * sg + simd_id;
            uint row = tgid.y;
            if (outCol >= N) return;
            uint xBase = row * K;
            uint wBase = outCol * K;
            float acc = 0.0f;
            if ((K & 3u) == 0u) {
                uint K4 = K >> 2u;
                device const half4 *x4 = (device const half4 *)(x + xBase);
                device const half4 *w4 = (device const half4 *)(w + wBase);
                for (uint j = lane; j < K4; j += lanes) {
                    acc += dot(float4(x4[j]), float4(w4[j]));
                }
            } else {
                for (uint j = lane; j < K; j += lanes) {
                    acc = fma(float(x[xBase + j]), float(w[wBase + j]), acc);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) y[row * N + outCol] = half(acc);
        }

        inline int unpack_s4(uint nib) {
            return (int(nib) << 28) >> 28;
        }

        kernel void adaptive_gemv_q4_f16(
            device const half *x [[buffer(0)]],
            device const uchar *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *y [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            uint K = spec.x, N = spec.y, groupSize = spec.z, sg = spec.w;
            uint outCol = tgid.x * sg + simd_id;
            uint row = tgid.y;
            if (outCol >= N) return;
            uint groups = (K - 1u) / groupSize + 1u;
            uint xBase = row * K;
            uint wBase = outCol * K;
            uint sBase = outCol * groups;

            float acc = 0.0f;
            if ((K & 7u) == 0u && (groupSize & 7u) == 0u && popcount(groupSize) == 1u) {
                device const half4 *x4 = (device const half4 *)(x + xBase);
                device const uchar4 *q4 = (device const uchar4 *)(q + (wBase >> 1u));
                uint shift = ctz(groupSize >> 3u);
                uint total8 = K >> 3u;
                for (uint b = lane; b < total8; b += lanes) {
                    uchar4 p = q4[b];
                    float4 v0 = float4(
                        float(unpack_s4(p.x & 15u)), float(unpack_s4(p.x >> 4u)),
                        float(unpack_s4(p.y & 15u)), float(unpack_s4(p.y >> 4u)));
                    float4 v1 = float4(
                        float(unpack_s4(p.z & 15u)), float(unpack_s4(p.z >> 4u)),
                        float(unpack_s4(p.w & 15u)), float(unpack_s4(p.w >> 4u)));
                    uint xIdx = b << 1u;
                    float prod = dot(float4(x4[xIdx]), v0) + dot(float4(x4[xIdx + 1u]), v1);
                    acc = fma(prod, scales[sBase + (b >> shift)], acc);
                }
            } else {
                for (uint j = lane * 2u; j < K; j += lanes * 2u) {
                    uint idx0 = wBase + j;
                    uint byteIdx0 = idx0 >> 1u;
                    uchar packed0 = q[byteIdx0];
                    uint nib0 = (packed0 >> (4u * (idx0 & 1u))) & 15u;
                    int v0 = unpack_s4(nib0);
                    acc = fma(float(x[xBase + j]) * float(v0), scales[sBase + j / groupSize], acc);
                    if (j + 1u < K) {
                        uint idx1 = idx0 + 1u;
                        uchar packed1 = (idx0 & 1u) == 0u ? packed0 : q[idx1 >> 1u];
                        uint nib1 = (packed1 >> (4u * (idx1 & 1u))) & 15u;
                        int v1 = unpack_s4(nib1);
                        acc = fma(float(x[xBase + j + 1u]) * float(v1), scales[sBase + (j + 1u) / groupSize], acc);
                    }
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) y[row * N + outCol] = half(acc);
        }

        kernel void adaptive_gemv_q8_f16(
            device const half *x [[buffer(0)]],
            device const char *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *y [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            uint K = spec.x, N = spec.y, groupSize = spec.z, sg = spec.w;
            uint outCol = tgid.x * sg + simd_id;
            uint row = tgid.y;
            if (outCol >= N) return;
            uint groups = (K - 1u) / groupSize + 1u;
            uint xBase = row * K;
            uint wBase = outCol * K;
            uint sBase = outCol * groups;

            float acc = 0.0f;
            if ((K & 3u) == 0u && (groupSize & 3u) == 0u && popcount(groupSize) == 1u) {
                device const half4 *x4 = (device const half4 *)(x + xBase);
                device const char4 *q4 = (device const char4 *)(q + wBase);
                uint shift = ctz(groupSize >> 2u);
                uint total4 = K >> 2u;
                for (uint b = lane; b < total4; b += lanes) {
                    acc = fma(dot(float4(x4[b]), float4(q4[b])), scales[sBase + (b >> shift)], acc);
                }
            } else {
                for (uint j = lane; j < K; j += lanes) {
                    acc = fma(float(x[xBase + j]) * float(q[wBase + j]), scales[sBase + j / groupSize], acc);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) y[row * N + outCol] = half(acc);
        }

        kernel void adaptive_lm_head_argmax_f16(
            device const half *x [[buffer(0)]],
            device const half *w [[buffer(1)]],
            device float *partialVals [[buffer(2)]],
            device uint *partialIds [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            threadgroup float tgVals[4];
            threadgroup uint tgIds[4];
            uint K = spec.x, V = spec.y, sg = spec.w;
            uint tok = tgid * sg + simd_id;
            float acc = -INFINITY;
            uint tid = 0xFFFFFFFFu;
            if (tok < V) {
                uint base = tok * K;
                float s = 0.0f;
                for (uint j = lane; j < K; j += lanes) {
                    s = fma(float(x[j]), float(w[base + j]), s);
                }
                acc = simd_sum(s);
                tid = tok;
            }
            if (lane == 0u) {
                tgVals[simd_id] = acc;
                tgIds[simd_id] = tid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && lane == 0u) {
                float bestV = tgVals[0];
                uint bestI = tgIds[0];
                for (uint i = 1u; i < sg; ++i) {
                    if (tgVals[i] > bestV || (tgVals[i] == bestV && tgIds[i] < bestI)) {
                        bestV = tgVals[i];
                        bestI = tgIds[i];
                    }
                }
                partialVals[tgid] = bestV;
                partialIds[tgid] = bestI;
            }
        }

        kernel void adaptive_lm_head_argmax_q4(
            device const half *x [[buffer(0)]],
            device const uchar *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device float *partialVals [[buffer(3)]],
            device uint *partialIds [[buffer(4)]],
            constant uint4 &spec [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            threadgroup float tgVals[4];
            threadgroup uint tgIds[4];
            uint K = spec.x, V = spec.y, groupSize = spec.z, sg = spec.w;
            uint tok = tgid * sg + simd_id;
            float acc = -INFINITY;
            uint tid = 0xFFFFFFFFu;
            if (tok < V) {
                uint groups = (K - 1u) / groupSize + 1u;
                uint wBase = tok * K;
                uint sBase = tok * groups;
                float s = 0.0f;
                for (uint j = lane; j < K; j += lanes) {
                    uint idx = wBase + j;
                    uint nib = (uint(q[idx >> 1u]) >> (4u * (idx & 1u))) & 15u;
                    int val = nib > 7u ? int(nib) - 16 : int(nib);
                    s = fma(float(x[j]) * float(val), scales[sBase + j / groupSize], s);
                }
                acc = simd_sum(s);
                tid = tok;
            }
            if (lane == 0u) {
                tgVals[simd_id] = acc;
                tgIds[simd_id] = tid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && lane == 0u) {
                float bestV = tgVals[0];
                uint bestI = tgIds[0];
                for (uint i = 1u; i < sg; ++i) {
                    if (tgVals[i] > bestV || (tgVals[i] == bestV && tgIds[i] < bestI)) {
                        bestV = tgVals[i];
                        bestI = tgIds[i];
                    }
                }
                partialVals[tgid] = bestV;
                partialIds[tgid] = bestI;
            }
        }

        kernel void adaptive_lm_head_argmax_q8(
            device const half *x [[buffer(0)]],
            device const char *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device float *partialVals [[buffer(3)]],
            device uint *partialIds [[buffer(4)]],
            constant uint4 &spec [[buffer(5)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            threadgroup float tgVals[4];
            threadgroup uint tgIds[4];
            uint K = spec.x, V = spec.y, groupSize = spec.z, sg = spec.w;
            uint tok = tgid * sg + simd_id;
            float acc = -INFINITY;
            uint tid = 0xFFFFFFFFu;
            if (tok < V) {
                uint groups = (K - 1u) / groupSize + 1u;
                uint wBase = tok * K;
                uint sBase = tok * groups;
                float s = 0.0f;
                for (uint j = lane; j < K; j += lanes) {
                    s = fma(float(x[j]) * float(q[wBase + j]), scales[sBase + j / groupSize], s);
                }
                acc = simd_sum(s);
                tid = tok;
            }
            if (lane == 0u) {
                tgVals[simd_id] = acc;
                tgIds[simd_id] = tid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && lane == 0u) {
                float bestV = tgVals[0];
                uint bestI = tgIds[0];
                for (uint i = 1u; i < sg; ++i) {
                    if (tgVals[i] > bestV || (tgVals[i] == bestV && tgIds[i] < bestI)) {
                        bestV = tgVals[i];
                        bestI = tgIds[i];
                    }
                }
                partialVals[tgid] = bestV;
                partialIds[tgid] = bestI;
            }
        }

        kernel void adaptive_argmax_reduce(
            device const float *vals [[buffer(0)]],
            device const uint *ids [[buffer(1)]],
            device float *outVal [[buffer(2)]],
            device uint *outId [[buffer(3)]],
            constant uint &count [[buffer(4)]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            float bestV = -INFINITY;
            uint bestI = 0xFFFFFFFFu;
            for (uint i = lane; i < count; i += lanes) {
                float v = vals[i];
                uint id = ids[i];
                if (v > bestV || (v == bestV && id < bestI)) {
                    bestV = v;
                    bestI = id;
                }
            }
            threadgroup float sharedV[64];
            threadgroup uint sharedI[64];
            sharedV[lane] = bestV;
            sharedI[lane] = bestI;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                float mv = sharedV[0];
                uint mi = sharedI[0];
                for (uint i = 1u; i < lanes; ++i) {
                    if (sharedV[i] > mv || (sharedV[i] == mv && sharedI[i] < mi)) {
                        mv = sharedV[i];
                        mi = sharedI[i];
                    }
                }
                outVal[0] = mv;
                outId[0] = mi;
            }
        }
        """
}
