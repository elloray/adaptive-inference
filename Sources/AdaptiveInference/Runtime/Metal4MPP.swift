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
    private let matmulF16FastPipeline: (any MTLComputePipelineState)?
    private let matmulF32Pipeline: (any MTLComputePipelineState)?
    private let gemvF16Pipeline: any MTLComputePipelineState
    private let gemvQ4F16Pipeline: any MTLComputePipelineState
    private let gemvQ4FastPipeline: (any MTLComputePipelineState)?
    private let gemvQ4SwiGLUPipeline: (any MTLComputePipelineState)?
    private let gemvQ8F16Pipeline: any MTLComputePipelineState
    private let gemvQ8FastPipeline: (any MTLComputePipelineState)?
    private let gemvQ8SwiGLUPipeline: (any MTLComputePipelineState)?
    private let gemmQ4F16Pipeline: (any MTLComputePipelineState)?
    private let gemmQ4F16FastPipeline: (any MTLComputePipelineState)?
    private let gemmQ4F16LargePipeline: (any MTLComputePipelineState)?
    private let gemmQ8F16Pipeline: (any MTLComputePipelineState)?
    private let gemmQ8F16FastPipeline: (any MTLComputePipelineState)?
    private let gemmQ8F16LargePipeline: (any MTLComputePipelineState)?
    private let lmHeadArgmaxF16Pipeline: any MTLComputePipelineState
    private let lmHeadArgmaxQ4Pipeline: any MTLComputePipelineState
    private let lmHeadArgmaxQ4NR2Pipeline: (any MTLComputePipelineState)?
    private let lmHeadArgmaxQ4TiledPipeline: (any MTLComputePipelineState)?
    private let lmHeadArgmaxQ8Pipeline: any MTLComputePipelineState
    private let lmHeadArgmaxQ8NR2Pipeline: (any MTLComputePipelineState)?
    private let lmHeadArgmaxQ8TiledPipeline: (any MTLComputePipelineState)?
    private let argmaxReducePipeline: any MTLComputePipelineState
    private let argmaxReduceStepPipeline: (any MTLComputePipelineState)?
    private let argmaxReduceBatchPipeline: (any MTLComputePipelineState)?
    private let dummyBiasLease: MetalAllocation
    private let dummyFloatLease: MetalAllocation

    public var supportsMPPMatMul: Bool { matmulF16Pipeline != nil }
    public var supportsQuantizedPrefillGEMM: Bool { gemmQ4F16Pipeline != nil && gemmQ8F16Pipeline != nil }
    public var targetsGPUNeuralAccelerators: Bool { capabilities.hasGPUNeuralAccelerators && supportsMPPMatMul }

    public init(_ metal: MetalExecutor) throws {
        self.metal = metal
        self.capabilities = SiliconCapabilities.current(device: metal.device)
        // Compile Metal 4 MPP matmul2d shaders using MSL 4.0 when Metal 4 is supported.
        if capabilities.hasMetal4 {
            self.matmulF16Pipeline = try? metal.binaryCache.pipeline(
                function: "adaptive_mpp_matmul_f16_nt", source: Self.mppSource,
                languageVersion: .version4_0, mathMode: .relaxed)
            self.matmulF16FastPipeline = try? metal.binaryCache.pipeline(
                function: "adaptive_mpp_matmul_f16_nt_fast", source: Self.mppSource,
                languageVersion: .version4_0, mathMode: .relaxed)
            self.matmulF32Pipeline = try? metal.binaryCache.pipeline(
                function: "adaptive_mpp_matmul_f32_nt", source: Self.mppSource,
                languageVersion: .version4_0, mathMode: .safe)
        } else {
            self.matmulF16Pipeline = nil
            self.matmulF16FastPipeline = nil
            self.matmulF32Pipeline = nil
        }
        self.gemvF16Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_gemv_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemvQ4F16Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_gemv_q4_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemvQ4FastPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemv_q4_f16_nr2", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemvQ4SwiGLUPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemv_q4_f16_swiglu", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemvQ8F16Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_gemv_q8_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemvQ8FastPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemv_q8_f16_nr2", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemvQ8SwiGLUPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemv_q8_f16_swiglu", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemmQ4F16Pipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemm_q4_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemmQ4F16FastPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemm_q4_f16_fast", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemmQ4F16LargePipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemm_q4_f16_64x64", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemmQ8F16Pipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemm_q8_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemmQ8F16FastPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemm_q8_f16_fast", source: Self.quantizedSource, mathMode: .relaxed)
        self.gemmQ8F16LargePipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_gemm_q8_f16_64x64", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxF16Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_f16", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxQ4Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_q4", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxQ4NR2Pipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_q4_nr2", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxQ4TiledPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_q4_tiled", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxQ8Pipeline = try metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_q8", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxQ8NR2Pipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_q8_nr2", source: Self.quantizedSource, mathMode: .relaxed)
        self.lmHeadArgmaxQ8TiledPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_lm_head_argmax_q8_tiled", source: Self.quantizedSource, mathMode: .relaxed)
        self.argmaxReducePipeline = try metal.binaryCache.pipeline(
            function: "adaptive_argmax_reduce", source: Self.quantizedSource, mathMode: .safe)
        self.argmaxReduceStepPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_argmax_reduce_step", source: Self.quantizedSource, mathMode: .safe)
        self.argmaxReduceBatchPipeline = try? metal.binaryCache.pipeline(
            function: "adaptive_argmax_reduce_batch", source: Self.quantizedSource, mathMode: .safe)
        self.dummyBiasLease = MetalAllocation(try metal.copy([Float16(0)]))
        self.dummyFloatLease = MetalAllocation(try metal.copy([Float(0)]))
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

        let useFast = bias == nil && activation == .none && matmulF16FastPipeline != nil
            && (matmulF16FastPipeline.map { $0.maxTotalThreadsPerThreadgroup >= $0.threadExecutionWidth * 4 } ?? false)
        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no Metal 4 MPP compute encoder")
        }
        if useFast, let fast = matmulF16FastPipeline {
            let simdWidth = fast.threadExecutionWidth
            var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), 0)
            encoder.setComputePipelineState(fast)
            encoder.setBuffer(aPool.buffer, offset: 0, index: 0)
            encoder.setBuffer(bPool.buffer, offset: 0, index: 1)
            encoder.setBuffer(cPool.buffer, offset: 0, index: 2)
            encoder.setBytes(&spec, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: (n + 63) / 64, height: (m + 63) / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: simdWidth * 4, height: 1, depth: 1))
        } else {
            let simdWidth = pipeline.threadExecutionWidth
            try require(pipeline.maxTotalThreadsPerThreadgroup >= simdWidth * 4, "MPP FP16 threadgroup too small")
            var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), activation.rawValue)
            var hasBias: UInt32 = bias == nil ? 0 : 1
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(aPool.buffer, offset: 0, index: 0)
            encoder.setBuffer(bPool.buffer, offset: 0, index: 1)
            encoder.setBuffer(cPool.buffer, offset: 0, index: 2)
            encoder.setBuffer(biasPool.buffer, offset: 0, index: 3)
            encoder.setBytes(&spec, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 4)
            encoder.setBytes(&hasBias, length: MemoryLayout<UInt32>.stride, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: (n + 31) / 32, height: (m + 63) / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: simdWidth * 4, height: 1, depth: 1))
        }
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

    /// Computes the number of threadgroups needed for the first-stage `lm_head`
    /// argmax partial reduction so persistent scratch buffers can be sized once.
    func lmHeadArgmaxGroups(vocabSize: Int, target: BatchTarget) -> Int {
        let pipeline: any MTLComputePipelineState
        switch target {
        case .fp16: pipeline = lmHeadArgmaxF16Pipeline
        case .packed(let w): pipeline = w.bits == 4 ? lmHeadArgmaxQ4Pipeline : lmHeadArgmaxQ8Pipeline
        }
        let w1 = max(1, pipeline.threadExecutionWidth)
        let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / w1))
        return max(1, (vocabSize + simdGroups - 1) / simdGroups)
    }

    /// Encodes a projection directly onto an ALREADY-OPEN `MTLComputeCommandEncoder`
    /// with zero encoder creation/teardown and zero pooled-buffer allocation.
    /// Automatically selects:
    /// - Metal 4 `64x64` cooperative `mpp::tensor_ops::matmul2d` for FP16 prefill (`m >= 8`)
    /// - Tiled `BM=32, BN=64, BK=32` `simdgroup_half8x8` W4A16/W8A16 GEMM for Q4/Q8 prefill (`m >= 8`)
    /// - Multi-output 128-bit coalesced NR=2 Q4/Q8 SIMD GEMV for single/few-token decode (`m < 8`)
    func encodeProjection(
        on encoder: any MTLComputeCommandEncoder,
        input: any MTLBuffer,
        inputOffset: Int = 0,
        rows m: Int,
        target: BatchTarget,
        output: any MTLBuffer,
        outputOffset: Int = 0,
        preferExactRowParity: Bool = false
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

        switch target {
        case .fp16(let weightBuffer, let weightOffset, _, _):
            let wBytes = try product([wElems, 2])
            try require(
                weightOffset >= 0 && weightOffset.isMultiple(of: 2)
                    && weightOffset + wBytes <= weightBuffer.length,
                "GPU-resident FP16 weight buffer out of bounds")
            if m >= 8, let fast = matmulF16FastPipeline,
                fast.maxTotalThreadsPerThreadgroup >= fast.threadExecutionWidth * 4
            {
                var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), 0)
                encoder.setComputePipelineState(fast)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weightBuffer, offset: weightOffset, index: 1)
                encoder.setBuffer(output, offset: outputOffset, index: 2)
                encoder.setBytes(&spec, length: 16, index: 3)
                let simdWidth = fast.threadExecutionWidth
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + 63) / 64, height: (m + 63) / 64, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: simdWidth * 4, height: 1, depth: 1))
            } else if m >= 8, let pipeline = matmulF16Pipeline,
                pipeline.maxTotalThreadsPerThreadgroup >= pipeline.threadExecutionWidth * 4
            {
                var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), 0)
                var hasBias: UInt32 = 0
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weightBuffer, offset: weightOffset, index: 1)
                encoder.setBuffer(output, offset: outputOffset, index: 2)
                encoder.setBuffer(dummyBiasLease.buffer, offset: 0, index: 3)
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
            let g = weights.groupSize
            let isPow2 = g > 0 && (g & (g - 1)) == 0
            // Tiled W4A16 / W8A16 simdgroup_half8x8 GEMM for multi-row prefill (m >= 8):
            // uses BM=64, BN=64 (2x arithmetic intensity, ~2.42 TFLOPS) for m >= 48,
            // and BM=32, BN=64 for medium batches (8 <= m < 48).
            if !preferExactRowParity && m >= 48,
                weights.bytesOffset.isMultiple(of: 4),
                let largeGemm = (weights.bits == 4 ? gemmQ4F16LargePipeline : gemmQ8F16LargePipeline),
                (k & 31) == 0 && g >= 8 && (g & 7) == 0 && isPow2,
                largeGemm.threadExecutionWidth == 32 && largeGemm.maxTotalThreadsPerThreadgroup >= 128
            {
                var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), UInt32(g))
                encoder.setComputePipelineState(largeGemm)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
                encoder.setBuffer(output, offset: outputOffset, index: 3)
                encoder.setBytes(&spec, length: 16, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + 63) / 64, height: (m + 63) / 64, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if !preferExactRowParity && m >= 8,
                weights.bytesOffset.isMultiple(of: 4),
                let fastGemm = (weights.bits == 4 ? gemmQ4F16FastPipeline : gemmQ8F16FastPipeline),
                (k & 31) == 0 && g >= 8 && (g & 7) == 0 && isPow2,
                fastGemm.threadExecutionWidth == 32 && fastGemm.maxTotalThreadsPerThreadgroup >= 64
            {
                var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), UInt32(g))
                encoder.setComputePipelineState(fastGemm)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
                encoder.setBuffer(output, offset: outputOffset, index: 3)
                encoder.setBytes(&spec, length: 16, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + 31) / 32, height: (m + 15) / 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else if !preferExactRowParity && m >= 8,
                let gemm = (weights.bits == 4 ? gemmQ4F16Pipeline : gemmQ8F16Pipeline),
                weights.bytesOffset.isMultiple(of: 4),
                gemm.threadExecutionWidth == 32 && gemm.maxTotalThreadsPerThreadgroup >= 128
            {
                var spec = SIMD4<UInt32>(UInt32(m), UInt32(n), UInt32(k), UInt32(g))
                encoder.setComputePipelineState(gemm)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
                encoder.setBuffer(output, offset: outputOffset, index: 3)
                encoder.setBytes(&spec, length: 16, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + 63) / 64, height: (m + 31) / 32, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if weights.bits == 4, let fastQ4 = gemvQ4FastPipeline,
                weights.bytesOffset.isMultiple(of: 4),
                k >= 16 && (k & 15) == 0 && g >= 16 && (g & 15) == 0 && isPow2,
                fastQ4.threadExecutionWidth == 32 && fastQ4.maxTotalThreadsPerThreadgroup >= 128
            {
                let simdGroups = 4
                var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(g), UInt32(simdGroups))
                encoder.setComputePipelineState(fastQ4)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
                encoder.setBuffer(output, offset: outputOffset, index: 3)
                encoder.setBytes(&spec, length: 16, index: 4)
                let rowsPerTG = simdGroups * 4
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + rowsPerTG - 1) / rowsPerTG, height: m, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32 * simdGroups, height: 1, depth: 1))
            } else if weights.bits == 8, let fastQ8 = gemvQ8FastPipeline,
                weights.bytesOffset.isMultiple(of: 4),
                k >= 8 && (k & 7) == 0 && g >= 8 && (g & 7) == 0 && isPow2,
                fastQ8.threadExecutionWidth == 32 && fastQ8.maxTotalThreadsPerThreadgroup >= 128
            {
                let simdGroups = 4
                var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(g), UInt32(simdGroups))
                encoder.setComputePipelineState(fastQ8)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
                encoder.setBuffer(output, offset: outputOffset, index: 3)
                encoder.setBytes(&spec, length: 16, index: 4)
                let rowsPerTG = simdGroups * 2
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + rowsPerTG - 1) / rowsPerTG, height: m, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32 * simdGroups, height: 1, depth: 1))
            } else {
                let pipeline = weights.bits == 4 ? gemvQ4F16Pipeline : gemvQ8F16Pipeline
                let simdWidth = pipeline.threadExecutionWidth
                let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, simdWidth)))
                var spec = SIMD4<UInt32>(UInt32(k), UInt32(n), UInt32(g), UInt32(simdGroups))
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(input, offset: inputOffset, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
                encoder.setBuffer(output, offset: outputOffset, index: 3)
                encoder.setBytes(&spec, length: 16, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (n + simdGroups - 1) / simdGroups, height: m, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: simdWidth * simdGroups, height: 1, depth: 1))
            }
        }
    }

    /// Encodes a single FP16-activation projection onto a caller-owned `MTLCommandBuffer`.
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
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no GPU-resident projection encoder")
        }
        defer { encoder.endEncoding() }
        try encodeProjection(
            on: encoder, input: input, inputOffset: inputOffset, rows: m,
            target: target, output: output, outputOffset: outputOffset)
    }

    /// Fused single-token `GateUp GEMV + SwiGLU` kernel: reads `[1, K]` once per
    /// simdgroup, computes `gate[i]` (`row i`) and `up[i]` (`row i + F`) in registers,
    /// and writes `silu(gate + gBias) * (up + uBias)` directly to `output[i]`,
    /// eliminating `gateUpBuf` traffic and the standalone `SwiGLU` dispatch.
    func encodeFusedGateUpSwiGLU(
        on encoder: any MTLComputeCommandEncoder,
        input: any MTLBuffer,
        weights: ResidentPackedWeights,
        gateBias: (any MTLBuffer)?,
        upBias: (any MTLBuffer)?,
        output: any MTLBuffer,
        intermediateWidth f: Int
    ) -> Bool {
        let k = weights.columns, g = weights.groupSize
        let isPow2 = g > 0 && (g & (g - 1)) == 0
        guard weights.rows == 2 * f && f > 0 && isPow2 else { return false }
        let flags: UInt32 = (gateBias != nil ? 1 : 0) | (upBias != nil ? 2 : 0)
        if weights.bits == 4, let pso = gemvQ4SwiGLUPipeline,
            weights.bytesOffset.isMultiple(of: 4),
            k >= 16 && (k & 15) == 0 && g >= 16 && (g & 15) == 0,
            pso.threadExecutionWidth == 32 && pso.maxTotalThreadsPerThreadgroup >= 128
        {
            let simdGroups = 4
            let colsPerTG = simdGroups * 2
            var spec = SIMD4<UInt32>(UInt32(k), UInt32(f), UInt32(g), UInt32(simdGroups) | (flags << 16))
            encoder.setComputePipelineState(pso)
            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
            encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
            encoder.setBuffer(gateBias ?? dummyFloatLease.buffer, offset: 0, index: 3)
            encoder.setBuffer(upBias ?? dummyFloatLease.buffer, offset: 0, index: 4)
            encoder.setBuffer(output, offset: 0, index: 5)
            encoder.setBytes(&spec, length: 16, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: (f + colsPerTG - 1) / colsPerTG, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * simdGroups, height: 1, depth: 1))
            return true
        }
        if weights.bits == 8, let pso = gemvQ8SwiGLUPipeline,
            weights.bytesOffset.isMultiple(of: 4),
            k >= 8 && (k & 7) == 0 && g >= 8 && (g & 7) == 0,
            pso.threadExecutionWidth == 32 && pso.maxTotalThreadsPerThreadgroup >= 128
        {
            let simdGroups = 4
            var spec = SIMD4<UInt32>(UInt32(k), UInt32(f), UInt32(g), UInt32(simdGroups) | (flags << 16))
            encoder.setComputePipelineState(pso)
            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
            encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
            encoder.setBuffer(gateBias ?? dummyFloatLease.buffer, offset: 0, index: 3)
            encoder.setBuffer(upBias ?? dummyFloatLease.buffer, offset: 0, index: 4)
            encoder.setBuffer(output, offset: 0, index: 5)
            encoder.setBytes(&spec, length: 16, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: (f + simdGroups - 1) / simdGroups, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * simdGroups, height: 1, depth: 1))
            return true
        }
        return false
    }

    /// Encodes `lm_head` vocabulary projection + parallel device-side argmax directly
    /// onto an ALREADY-OPEN `MTLComputeCommandEncoder` using caller-owned scratch
    /// buffers (supports NR=2 `uint2` high-bandwidth Q4/Q8 kernels).
    func encodeLMHeadArgmax(
        on encoder: any MTLComputeCommandEncoder,
        hidden: any MTLBuffer,
        hiddenOffset: Int = 0,
        target: BatchTarget,
        partialVals: any MTLBuffer,
        partialIds: any MTLBuffer,
        outVal: any MTLBuffer,
        outId: any MTLBuffer
    ) throws {
        let groups = try encodeLMHeadPartialArgmax(
            on: encoder, hidden: hidden, hiddenOffset: hiddenOffset, rows: 1,
            target: target, partialVals: partialVals, partialIds: partialIds)
        try require(outVal.length >= 4 && outId.length >= 4, "lm_head output buffers too small")
        var count = UInt32(groups)
        encoder.setComputePipelineState(argmaxReducePipeline)
        encoder.setBuffer(partialVals, offset: 0, index: 0)
        encoder.setBuffer(partialIds, offset: 0, index: 1)
        encoder.setBuffer(outVal, offset: 0, index: 2)
        encoder.setBuffer(outId, offset: 0, index: 3)
        encoder.setBytes(&count, length: 4, index: 4)
        let w2 = argmaxReducePipeline.threadExecutionWidth
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w2, height: 1, depth: 1))
    }

    /// Encodes `lm_head` argmax + autonomous GPU step commit (`curToken`, `outTokens[step]`,
    /// `generatedCount`, and EOS `stoppedFlag`) for multi-token single-CB decode.
    func encodeLMHeadArgmaxAutonomousStep(
        on encoder: any MTLComputeCommandEncoder,
        hidden: any MTLBuffer,
        hiddenOffset: Int = 0,
        target: BatchTarget,
        partialVals: any MTLBuffer,
        partialIds: any MTLBuffer,
        curToken: any MTLBuffer,
        outTokens: any MTLBuffer,
        generatedCount: any MTLBuffer,
        stoppedFlag: any MTLBuffer,
        stepIndex: Int,
        stopTokens4: SIMD4<UInt32>
    ) throws {
        guard let reduceStep = argmaxReduceStepPipeline else { throw AdmissionFailure.unavailable }
        let groups = try encodeLMHeadPartialArgmax(
            on: encoder, hidden: hidden, hiddenOffset: hiddenOffset, rows: 1,
            target: target, partialVals: partialVals, partialIds: partialIds)
        var stepParams = SIMD4<UInt32>(UInt32(groups), UInt32(stepIndex), 0, 0)
        var stops = stopTokens4
        encoder.setComputePipelineState(reduceStep)
        encoder.setBuffer(partialVals, offset: 0, index: 0)
        encoder.setBuffer(partialIds, offset: 0, index: 1)
        encoder.setBuffer(curToken, offset: 0, index: 2)
        encoder.setBuffer(outTokens, offset: 0, index: 3)
        encoder.setBuffer(generatedCount, offset: 0, index: 4)
        encoder.setBuffer(stoppedFlag, offset: 0, index: 5)
        encoder.setBytes(&stepParams, length: 16, index: 6)
        encoder.setBytes(&stops, length: 16, index: 7)
        let w2 = reduceStep.threadExecutionWidth
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w2, height: 1, depth: 1))
    }

    /// Encodes batched `lm_head` argmax across `rows` hidden vectors in parallel
    /// (zero vocab-sized CPU readback — writes `rows` winning `UInt32` IDs to `outIds` at `outIdsOffset`).
    func encodeLMHeadArgmaxBatch(
        on encoder: any MTLComputeCommandEncoder,
        hidden: any MTLBuffer,
        hiddenOffset: Int = 0,
        rows: Int,
        target: BatchTarget,
        partialVals: any MTLBuffer,
        partialIds: any MTLBuffer,
        outIds: any MTLBuffer,
        outIdsOffset: Int = 0,
        preferExactRowParity: Bool = false
    ) throws {
        guard let reduceBatch = argmaxReduceBatchPipeline else { throw AdmissionFailure.unavailable }
        let groups = try encodeLMHeadPartialArgmax(
            on: encoder, hidden: hidden, hiddenOffset: hiddenOffset, rows: rows,
            target: target, partialVals: partialVals, partialIds: partialIds,
            preferExactRowParity: preferExactRowParity)
        try require(
            outIdsOffset >= 0 && outIdsOffset.isMultiple(of: 4) && outIdsOffset + rows * 4 <= outIds.length,
            "batch lm_head outIds too small")
        var params = SIMD4<UInt32>(UInt32(groups), UInt32(rows), 0, 0)
        encoder.setComputePipelineState(reduceBatch)
        encoder.setBuffer(partialVals, offset: 0, index: 0)
        encoder.setBuffer(partialIds, offset: 0, index: 1)
        encoder.setBuffer(outIds, offset: outIdsOffset, index: 2)
        encoder.setBytes(&params, length: 16, index: 3)
        let w2 = reduceBatch.threadExecutionWidth
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: w2, height: 1, depth: 1))
    }

    private func encodeLMHeadPartialArgmax(
        on encoder: any MTLComputeCommandEncoder,
        hidden: any MTLBuffer,
        hiddenOffset: Int,
        rows: Int,
        target: BatchTarget,
        partialVals: any MTLBuffer,
        partialIds: any MTLBuffer,
        preferExactRowParity: Bool = false
    ) throws -> Int {
        let width = target.columns, vocabSize = target.rows
        try require(rows > 0 && width > 0 && vocabSize > 0, "empty GPU-resident lm_head shape")
        let weightElems = try product([vocabSize, width])
        try require(weightElems <= Int(UInt32.max), "GPU-resident lm_head index overflow")
        let inBytes = try product([rows, width, 2])
        try require(
            hiddenOffset >= 0 && hiddenOffset.isMultiple(of: 2) && hiddenOffset + inBytes <= hidden.length,
            "GPU-resident lm_head buffer out of bounds")

        switch target {
        case .fp16(let weightBuffer, let weightOffset, _, _):
            let wBytes = try product([weightElems, 2])
            try require(
                weightOffset >= 0 && weightOffset.isMultiple(of: 2)
                    && weightOffset + wBytes <= weightBuffer.length,
                "GPU-resident FP16 lm_head buffer out of bounds")
            let pipeline = lmHeadArgmaxF16Pipeline
            let w1 = pipeline.threadExecutionWidth
            let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, w1)))
            let groups = (vocabSize + simdGroups - 1) / simdGroups
            try require(
                partialVals.length >= rows * groups * 4 && partialIds.length >= rows * groups * 4,
                "lm_head partial scratch buffers too small")
            var spec = SIMD4<UInt32>(UInt32(width), UInt32(vocabSize), UInt32(groups), UInt32(simdGroups))
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(hidden, offset: hiddenOffset, index: 0)
            encoder.setBuffer(weightBuffer, offset: weightOffset, index: 1)
            encoder.setBuffer(partialVals, offset: 0, index: 2)
            encoder.setBuffer(partialIds, offset: 0, index: 3)
            encoder.setBytes(&spec, length: 16, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: groups, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: w1 * simdGroups, height: 1, depth: 1))
            return groups

        case .packed(let weights):
            try require(weights.bits == 4 || weights.bits == 8, "unsupported quantized lm_head bits")
            let g = weights.groupSize
            let isPow2 = g > 0 && (g & (g - 1)) == 0
            // Tiled batched lm_head argmax for multi-sequence batches (rows >= 12):
            // reads lm_head weights ONCE across all B rows via simdgroup_half8x8 (4x-10x faster!),
            // while keeping rows <= 11 (e.g. speculative verify) on bit-exact FP32-scale NR4/NR2.
            if !preferExactRowParity && rows >= 12,
                weights.bytesOffset.isMultiple(of: 4),
                let tiled = (weights.bits == 4 ? lmHeadArgmaxQ4TiledPipeline : lmHeadArgmaxQ8TiledPipeline),
                (width & 31) == 0 && g >= 8 && (g & 7) == 0 && isPow2,
                tiled.threadExecutionWidth == 32 && tiled.maxTotalThreadsPerThreadgroup >= 64
            {
                let numNTiles = (vocabSize + 31) / 32
                try require(
                    partialVals.length >= rows * numNTiles * 4 && partialIds.length >= rows * numNTiles * 4,
                    "lm_head tiled partial scratch buffers too small")
                var spec = SIMD4<UInt32>(UInt32(rows), UInt32(vocabSize), UInt32(width), UInt32(g))
                encoder.setComputePipelineState(tiled)
                encoder.setBuffer(hidden, offset: hiddenOffset, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
                encoder.setBuffer(partialVals, offset: 0, index: 3)
                encoder.setBuffer(partialIds, offset: 0, index: 4)
                encoder.setBytes(&spec, length: 16, index: 5)
                encoder.dispatchThreadgroups(
                    MTLSize(width: numNTiles, height: (rows + 15) / 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                return numNTiles
            }
            if weights.bits == 4, let nr2 = lmHeadArgmaxQ4NR2Pipeline,
                weights.bytesOffset.isMultiple(of: 4),
                width >= 16 && (width & 15) == 0 && g >= 16 && (g & 15) == 0 && isPow2,
                nr2.threadExecutionWidth == 32 && nr2.maxTotalThreadsPerThreadgroup >= 128
            {
                let simdGroups = 4
                let rowsPerTG = simdGroups * 4
                let groups = (vocabSize + rowsPerTG - 1) / rowsPerTG
                try require(
                    partialVals.length >= rows * groups * 4 && partialIds.length >= rows * groups * 4,
                    "lm_head partial scratch buffers too small")
                var spec = SIMD4<UInt32>(UInt32(width), UInt32(vocabSize), UInt32(g), UInt32(simdGroups) | (UInt32(groups) << 8))
                encoder.setComputePipelineState(nr2)
                encoder.setBuffer(hidden, offset: hiddenOffset, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
                encoder.setBuffer(partialVals, offset: 0, index: 3)
                encoder.setBuffer(partialIds, offset: 0, index: 4)
                encoder.setBytes(&spec, length: 16, index: 5)
                encoder.dispatchThreadgroups(
                    MTLSize(width: groups, height: rows, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32 * simdGroups, height: 1, depth: 1))
                return groups
            }
            if weights.bits == 8, let nr2 = lmHeadArgmaxQ8NR2Pipeline,
                weights.bytesOffset.isMultiple(of: 4),
                width >= 8 && (width & 7) == 0 && g >= 8 && (g & 7) == 0 && isPow2,
                nr2.threadExecutionWidth == 32 && nr2.maxTotalThreadsPerThreadgroup >= 128
            {
                let simdGroups = 4
                let rowsPerTG = simdGroups * 2
                let groups = (vocabSize + rowsPerTG - 1) / rowsPerTG
                try require(
                    partialVals.length >= rows * groups * 4 && partialIds.length >= rows * groups * 4,
                    "lm_head partial scratch buffers too small")
                var spec = SIMD4<UInt32>(UInt32(width), UInt32(vocabSize), UInt32(g), UInt32(simdGroups) | (UInt32(groups) << 8))
                encoder.setComputePipelineState(nr2)
                encoder.setBuffer(hidden, offset: hiddenOffset, index: 0)
                encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
                encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
                encoder.setBuffer(partialVals, offset: 0, index: 3)
                encoder.setBuffer(partialIds, offset: 0, index: 4)
                encoder.setBytes(&spec, length: 16, index: 5)
                encoder.dispatchThreadgroups(
                    MTLSize(width: groups, height: rows, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32 * simdGroups, height: 1, depth: 1))
                return groups
            }
            let pipeline = weights.bits == 4 ? lmHeadArgmaxQ4Pipeline : lmHeadArgmaxQ8Pipeline
            let w1 = pipeline.threadExecutionWidth
            let simdGroups = min(4, max(1, pipeline.maxTotalThreadsPerThreadgroup / max(1, w1)))
            let groups = (vocabSize + simdGroups - 1) / simdGroups
            try require(
                partialVals.length >= rows * groups * 4 && partialIds.length >= rows * groups * 4,
                "lm_head partial scratch buffers too small")
            var spec = SIMD4<UInt32>(UInt32(width), UInt32(vocabSize), UInt32(g), UInt32(simdGroups) | (UInt32(groups) << 8))
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(hidden, offset: hiddenOffset, index: 0)
            encoder.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
            encoder.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
            encoder.setBuffer(partialVals, offset: 0, index: 3)
            encoder.setBuffer(partialIds, offset: 0, index: 4)
            encoder.setBytes(&spec, length: 16, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: groups, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: w1 * simdGroups, height: 1, depth: 1))
            return groups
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
        let groups = lmHeadArgmaxGroups(vocabSize: target.rows, target: target)
        let partialVals = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        let partialIds = try metal.acquirePooledBuffer(bytes: max(4, groups * 4))
        inFlight.append(partialVals)
        inFlight.append(partialIds)
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no GPU-resident lm_head encoder")
        }
        defer { encoder.endEncoding() }
        try encodeLMHeadArgmax(
            on: encoder, hidden: hidden, hiddenOffset: hiddenOffset, target: target,
            partialVals: partialVals.buffer, partialIds: partialIds.buffer,
            outVal: outVal, outId: outId)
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
        for target in targets {
            let n = target.rows
            try require(target.columns == k && n > 0, "batched projection target mismatch")
            let outElems = try product([m, n])
            let yPool = try metal.acquirePooledBuffer(bytes: try product([outElems, 2]))
            outputPools.append((yPool, m, n, outElems))
        }
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no batched projection encoder")
        }
        do {
            for (target, item) in zip(targets, outputPools) {
                try encodeProjection(
                    on: encoder, input: xPool.buffer, rows: m, target: target, output: item.pool.buffer)
            }
            encoder.endEncoding()
        } catch {
            encoder.endEncoding()
            throw error
        }
        for item in outputPools { item.pool.markInFlight(on: command) }
        xPool.markInFlight(on: command)
        try metal.finish(command)

        return try withExtendedLifetime((xPool, outputPools)) {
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
        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no FP16 projection encoder")
        }
        do {
            try encodeProjection(
                on: encoder, input: xPool.buffer, rows: m,
                target: .fp16(buffer: weightBuffer, offset: weightOffset, rows: n, columns: k),
                output: yPool.buffer)
            encoder.endEncoding()
        } catch {
            encoder.endEncoding()
            throw error
        }
        xPool.markInFlight(on: command)
        yPool.markInFlight(on: command)
        try metal.finish(command)

        let yHalfPtr = yPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        var out = [Float](repeating: 0, count: outElems)
        for i in 0..<outElems { out[i] = Float(yHalfPtr[i]) }
        return try withExtendedLifetime((xPool, yPool)) {
            try Matrix(rows: m, columns: n, out)
        }
    }

    /// Synchronous Q4/Q8 quantized projection using FP16 activations and
    /// GPU-resident `ResidentPackedWeights` (auto-routes to W4A16/W8A16 GEMM for
    /// `rows >= 8` and NR=2 128-bit coalesced GEMV for `rows < 8`).
    public func projectQuantizedSync(
        _ input: Matrix, weights: ResidentPackedWeights
    ) throws -> Matrix {
        try require(input.columns == weights.columns, "quantized GEMV dimension mismatch")
        let rows = input.rows, n = weights.rows, k = weights.columns
        try require(rows > 0 && n > 0 && k > 0, "empty quantized GEMV tensor")
        let outElems = try product([rows, n])
        let inElems = try product([rows, k])

        let xPool = try metal.acquirePooledBuffer(bytes: try product([inElems, 2]))
        let xPtr = xPool.buffer.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<inElems { xPtr[i] = Self.clampHalf(input.elements[i]) }
        let yPool = try metal.acquirePooledBuffer(bytes: try product([outElems, 2]))

        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no quantized GEMV encoder")
        }
        do {
            try encodeProjection(
                on: encoder, input: xPool.buffer, rows: rows,
                target: .packed(weights), output: yPool.buffer)
            encoder.endEncoding()
        } catch {
            encoder.endEncoding()
            throw error
        }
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

    /// High-throughput quantized projection (`bits == 4` or `8`) using persistent
    /// GPU-resident weights and FP16 activations: auto-routes to tiled W4A16/W8A16
    /// `simdgroup_half8x8` GEMM for `rows >= 8` and NR=2 128-bit coalesced GEMV for `rows < 8`.
    public func projectQuantized(
        _ input: HalfMatrix, weights: ResidentPackedWeights
    ) async throws -> HalfMatrix {
        try require(input.columns == weights.columns, "quantized GEMV dimension mismatch")
        let rows = input.rows, n = weights.rows, k = weights.columns
        try require(rows > 0 && n > 0 && k > 0, "empty quantized GEMV tensor")
        let outElems = try product([rows, n])
        let xPool = try metal.acquirePooledBuffer(bytes: try product([rows, k, 2]))
        _ = input.elements.withUnsafeBytes { memcpy(xPool.buffer.contents(), $0.baseAddress!, $0.count) }
        let yPool = try metal.acquirePooledBuffer(bytes: try product([outElems, 2]))

        let command = try metal.commandBuffer()
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw AdaptiveError("no quantized projection encoder")
        }
        do {
            try encodeProjection(
                on: encoder, input: xPool.buffer, rows: rows,
                target: .packed(weights), output: yPool.buffer)
            encoder.endEncoding()
        } catch {
            encoder.endEncoding()
            throw error
        }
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
        enc1.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
        enc1.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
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
        enc1.setBuffer(weights.bytesBuffer, offset: weights.bytesOffset, index: 1)
        enc1.setBuffer(weights.scalesBuffer, offset: weights.scalesOffset, index: 2)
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

        // Fast 64x64 cooperative half-store Metal 4 MPP FP16 GEMM (used when bias == nil && act == none).
        kernel void adaptive_mpp_matmul_f16_nt_fast(
            device half *aPtr [[buffer(0)]],
            device half *bPtr [[buffer(1)]],
            device half *cPtr [[buffer(2)]],
            constant uint4 &spec [[buffer(3)]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            int32_t M = int32_t(spec.x);
            int32_t N = int32_t(spec.y);
            int32_t K = int32_t(spec.z);

            auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                aPtr, dextents<int32_t, 2>(K, M));
            auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                bPtr, dextents<int32_t, 2>(K, N));
            auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                cPtr, dextents<int32_t, 2>(N, M));

            constexpr auto desc = matmul2d_descriptor(
                64, 64, static_cast<int>(dynamic_extent), false, true, false);
            matmul2d<desc, execution_simdgroups<4>> op;

            int32_t row0 = int32_t(tgid.y) * 64;
            int32_t col0 = int32_t(tgid.x) * 64;
            auto mA = A.slice(0, row0);
            auto mB = B.slice(0, col0);
            auto mC = C.slice(col0, row0);

            auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = half(0.0h);
            }
            op.run(mA, mB, cT);
            cT.store(mC);
        }
        """

    // MARK: - High-Throughput Vectorized Quantized GEMV, W4A16/W8A16 Prefill GEMM & Device Argmax

    private static let quantizedSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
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

        // Zero-shift NR=4 uchar4 Q4 SIMD GEMV: 4 output rows per simdgroup (sg=4, 16 rows/TG)
        // using ±2-bit half scaling (4.0h, 0.25h) with zero subnormal loss (~80-90+ GB/s on M4).
        kernel void adaptive_gemv_q4_f16_nr2(
            device const half *x [[buffer(0)]],
            device const uchar *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *y [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint K = spec.x, N = spec.y, groupSize = spec.z, sg = spec.w;
            uint out0 = (tgid.x * sg + simd_id) * 4u;
            uint row = tgid.y;
            if (out0 >= N) return;
            uint groups = (K - 1u) / groupSize + 1u;
            uint shift = ctz(groupSize >> 4u);
            uint total16 = K >> 4u;
            uint stride4 = total16 << 1u;
            device const half4 *x4 = (device const half4 *)(x + row * K);
            device const uchar4 *qBase = (device const uchar4 *)q;

            uint r0 = out0;
            uint r1 = min(out0 + 1u, N - 1u);
            uint r2 = min(out0 + 2u, N - 1u);
            uint r3 = min(out0 + 3u, N - 1u);
            device const uchar4 *q0 = qBase + r0 * stride4;
            device const uchar4 *q1 = qBase + r1 * stride4;
            device const uchar4 *q2 = qBase + r2 * stride4;
            device const uchar4 *q3 = qBase + r3 * stride4;
            device const float *s0 = scales + r0 * groups;
            device const float *s1 = scales + r1 * groups;
            device const float *s2 = scales + r2 * groups;
            device const float *s3 = scales + r3 * groups;

            const half4 scaleX = half4(4.0h, 0.25h, 4.0h, 0.25h);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint b = lane; b < total16; b += 32u) {
                uint xIdx = b << 2u;
                half4 x0 = x4[xIdx], x1 = x4[xIdx + 1u], x2 = x4[xIdx + 2u], x3 = x4[xIdx + 3u];
                half4 sm = (x0 + x1) + (x2 + x3);
                half bias32 = ((sm.x + sm.y) + (sm.z + sm.w)) * 32.0h;
                x0 *= scaleX; x1 *= scaleX; x2 *= scaleX; x3 *= scaleX;
                uint qi = b << 1u;
                uint g = b >> shift;

                uchar4 p0a = q0[qi] ^ uchar4(0x88u), p0b = q0[qi + 1u] ^ uchar4(0x88u);
                half d0 = dot(x0, half4(half(p0a.x & 0x0Fu), half(p0a.x & 0xF0u), half(p0a.y & 0x0Fu), half(p0a.y & 0xF0u)))
                        + dot(x1, half4(half(p0a.z & 0x0Fu), half(p0a.z & 0xF0u), half(p0a.w & 0x0Fu), half(p0a.w & 0xF0u)))
                        + dot(x2, half4(half(p0b.x & 0x0Fu), half(p0b.x & 0xF0u), half(p0b.y & 0x0Fu), half(p0b.y & 0xF0u)))
                        + dot(x3, half4(half(p0b.z & 0x0Fu), half(p0b.z & 0xF0u), half(p0b.w & 0x0Fu), half(p0b.w & 0xF0u)))
                        - bias32;
                acc0 = fma(float(d0), s0[g], acc0);

                uchar4 p1a = q1[qi] ^ uchar4(0x88u), p1b = q1[qi + 1u] ^ uchar4(0x88u);
                half d1 = dot(x0, half4(half(p1a.x & 0x0Fu), half(p1a.x & 0xF0u), half(p1a.y & 0x0Fu), half(p1a.y & 0xF0u)))
                        + dot(x1, half4(half(p1a.z & 0x0Fu), half(p1a.z & 0xF0u), half(p1a.w & 0x0Fu), half(p1a.w & 0xF0u)))
                        + dot(x2, half4(half(p1b.x & 0x0Fu), half(p1b.x & 0xF0u), half(p1b.y & 0x0Fu), half(p1b.y & 0xF0u)))
                        + dot(x3, half4(half(p1b.z & 0x0Fu), half(p1b.z & 0xF0u), half(p1b.w & 0x0Fu), half(p1b.w & 0xF0u)))
                        - bias32;
                acc1 = fma(float(d1), s1[g], acc1);

                uchar4 p2a = q2[qi] ^ uchar4(0x88u), p2b = q2[qi + 1u] ^ uchar4(0x88u);
                half d2 = dot(x0, half4(half(p2a.x & 0x0Fu), half(p2a.x & 0xF0u), half(p2a.y & 0x0Fu), half(p2a.y & 0xF0u)))
                        + dot(x1, half4(half(p2a.z & 0x0Fu), half(p2a.z & 0xF0u), half(p2a.w & 0x0Fu), half(p2a.w & 0xF0u)))
                        + dot(x2, half4(half(p2b.x & 0x0Fu), half(p2b.x & 0xF0u), half(p2b.y & 0x0Fu), half(p2b.y & 0xF0u)))
                        + dot(x3, half4(half(p2b.z & 0x0Fu), half(p2b.z & 0xF0u), half(p2b.w & 0x0Fu), half(p2b.w & 0xF0u)))
                        - bias32;
                acc2 = fma(float(d2), s2[g], acc2);

                uchar4 p3a = q3[qi] ^ uchar4(0x88u), p3b = q3[qi + 1u] ^ uchar4(0x88u);
                half d3 = dot(x0, half4(half(p3a.x & 0x0Fu), half(p3a.x & 0xF0u), half(p3a.y & 0x0Fu), half(p3a.y & 0xF0u)))
                        + dot(x1, half4(half(p3a.z & 0x0Fu), half(p3a.z & 0xF0u), half(p3a.w & 0x0Fu), half(p3a.w & 0xF0u)))
                        + dot(x2, half4(half(p3b.x & 0x0Fu), half(p3b.x & 0xF0u), half(p3b.y & 0x0Fu), half(p3b.y & 0xF0u)))
                        + dot(x3, half4(half(p3b.z & 0x0Fu), half(p3b.z & 0xF0u), half(p3b.w & 0x0Fu), half(p3b.w & 0xF0u)))
                        - bias32;
                acc3 = fma(float(d3), s3[g], acc3);
            }
            acc0 = simd_sum(acc0) * 0.25f;
            acc1 = simd_sum(acc1) * 0.25f;
            acc2 = simd_sum(acc2) * 0.25f;
            acc3 = simd_sum(acc3) * 0.25f;
            if (lane == 0u) {
                uint yBase = row * N + out0;
                y[yBase] = half(clamp(acc0, -65504.0f, 65504.0f));
                if (out0 + 1u < N) y[yBase + 1u] = half(clamp(acc1, -65504.0f, 65504.0f));
                if (out0 + 2u < N) y[yBase + 2u] = half(clamp(acc2, -65504.0f, 65504.0f));
                if (out0 + 3u < N) y[yBase + 3u] = half(clamp(acc3, -65504.0f, 65504.0f));
            }
        }

        // High-bandwidth NR=2 Q8 SIMD GEMV: 2x char4 + native half4 dot product (~80+ GB/s on M4).
        kernel void adaptive_gemv_q8_f16_nr2(
            device const half *x [[buffer(0)]],
            device const char *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *y [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint K = spec.x, N = spec.y, groupSize = spec.z, sg = spec.w;
            uint out0 = (tgid.x * sg + simd_id) * 2u;
            uint row = tgid.y;
            if (out0 >= N) return;
            uint groups = (K - 1u) / groupSize + 1u;
            uint shift = ctz(groupSize >> 3u);
            uint total8 = K >> 3u;
            device const half4 *x4 = (device const half4 *)(x + row * K);
            device const char4 *qBase = (device const char4 *)q;
            uint r0 = out0, r1 = min(out0 + 1u, N - 1u);
            device const char4 *q0 = qBase + r0 * (total8 << 1u);
            device const char4 *q1 = qBase + r1 * (total8 << 1u);
            device const float *s0 = scales + r0 * groups;
            device const float *s1 = scales + r1 * groups;

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint b = lane; b < total8; b += 32u) {
                uint i = b << 1u;
                half4 xl = x4[i], xh = x4[i + 1u];
                uint g = b >> shift;
                half d0 = dot(xl, half4(q0[i])) + dot(xh, half4(q0[i + 1u]));
                half d1 = dot(xl, half4(q1[i])) + dot(xh, half4(q1[i + 1u]));
                acc0 = fma(float(d0), s0[g], acc0);
                acc1 = fma(float(d1), s1[g], acc1);
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                uint yBase = row * N + out0;
                y[yBase] = half(clamp(acc0, -65504.0f, 65504.0f));
                if (out0 + 1u < N) y[yBase + 1u] = half(clamp(acc1, -65504.0f, 65504.0f));
            }
        }

        // High-occupancy 3.5KB-smem tiled W4A16 simdgroup_half8x8 GEMM (BM=16, BN=32, BK=32,
        // 2 simdgroups = 64 threads): 2.3x faster than BM=32xBN=64 on batch decode (M=8..47)
        // by doubling N-tile parallelism and GPU occupancy on cold DRAM weights.
        kernel void adaptive_gemm_q4_f16_fast(
            device const half *A [[buffer(0)]],
            device const uchar *Q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *C [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]])
        {
            uint M = spec.x, N = spec.y, K = spec.z, groupSize = spec.w;
            uint row0 = tgid.y * 16u, col0 = tgid.x * 32u;
            uint shift = ctz(groupSize >> 3u);
            uint k8 = K >> 3u;
            uint groups = k8 >> shift;

            threadgroup union {
                struct {
                    half sA[16 * 36];
                    half sB[32 * 36];
                } ab;
                float sOut[16 * 32];
            } smem;

            simdgroup_float8x8 acc[2][2];
            acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint sgCol = simd_id * 16u;
            device const uint *Q32 = (device const uint *)Q;

            uint aRow = tid >> 2u;
            uint aCol = (tid & 3u) << 3u;
            uint gRow = row0 + aRow;
            bool aValid = gRow < M;

            uint bN0 = tid >> 2u, bK = (tid & 3u) << 3u;
            uint bN1 = bN0 + 16u;
            uint gN0 = col0 + bN0, gN1 = col0 + bN1;
            bool bValid0 = gN0 < N, bValid1 = gN1 < N;

            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                if (aValid) {
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol) = *(device const half4 *)(A + gRow * K + k0 + aCol);
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol + 4u) = *(device const half4 *)(A + gRow * K + k0 + aCol + 4u);
                } else {
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol) = half4(0.0h);
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol + 4u) = half4(0.0h);
                }

                uint blk = (k0 + bK) >> 3u;
                uint gIdx = blk >> shift;
                if (bValid0) {
                    uint u = Q32[gN0 * k8 + blk] ^ 0x88888888u;
                    half sc = half(scales[gN0 * groups + gIdx]);
                    half bias = -8.0h * sc;
                    smem.ab.sB[(bK + 0u) * 36u + bN0] = fma(half(u & 15u), sc, bias);
                    smem.ab.sB[(bK + 1u) * 36u + bN0] = fma(half((u >> 4u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 2u) * 36u + bN0] = fma(half((u >> 8u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 3u) * 36u + bN0] = fma(half((u >> 12u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 4u) * 36u + bN0] = fma(half((u >> 16u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 5u) * 36u + bN0] = fma(half((u >> 20u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 6u) * 36u + bN0] = fma(half((u >> 24u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 7u) * 36u + bN0] = fma(half(u >> 28u), sc, bias);
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK + c) * 36u + bN0] = half(0.0h);
                }

                if (bValid1) {
                    uint u = Q32[gN1 * k8 + blk] ^ 0x88888888u;
                    half sc = half(scales[gN1 * groups + gIdx]);
                    half bias = -8.0h * sc;
                    smem.ab.sB[(bK + 0u) * 36u + bN1] = fma(half(u & 15u), sc, bias);
                    smem.ab.sB[(bK + 1u) * 36u + bN1] = fma(half((u >> 4u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 2u) * 36u + bN1] = fma(half((u >> 8u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 3u) * 36u + bN1] = fma(half((u >> 12u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 4u) * 36u + bN1] = fma(half((u >> 16u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 5u) * 36u + bN1] = fma(half((u >> 20u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 6u) * 36u + bN1] = fma(half((u >> 24u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 7u) * 36u + bN1] = fma(half(u >> 28u), sc, bias);
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK + c) * 36u + bN1] = half(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 mA0, mA1, mB0, mB1;
                    simdgroup_load(mA0, smem.ab.sA + 0u * 36u + kk, 36);
                    simdgroup_load(mA1, smem.ab.sA + 8u * 36u + kk, 36);
                    simdgroup_load(mB0, smem.ab.sB + kk * 36u + sgCol, 36);
                    simdgroup_load(mB1, smem.ab.sB + kk * 36u + sgCol + 8u, 36);
                    simdgroup_multiply_accumulate(acc[0][0], mA0, mB0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], mA0, mB1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][0], mA1, mB0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], mA1, mB1, acc[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(acc[0][0], smem.sOut + 0u * 32u + sgCol, 32);
            simdgroup_store(acc[0][1], smem.sOut + 0u * 32u + sgCol + 8u, 32);
            simdgroup_store(acc[1][0], smem.sOut + 8u * 32u + sgCol, 32);
            simdgroup_store(acc[1][1], smem.sOut + 8u * 32u + sgCol + 8u, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 512u; idx += 64u) {
                uint r = idx >> 5u, cc = idx & 31u;
                if (row0 + r < M && col0 + cc < N) {
                    C[(row0 + r) * N + (col0 + cc)] = half(clamp(smem.sOut[idx], -65504.0f, 65504.0f));
                }
            }
        }

        // High-occupancy 3.5KB-smem tiled W8A16 simdgroup_half8x8 GEMM (BM=16, BN=32, BK=32, 64 threads).
        kernel void adaptive_gemm_q8_f16_fast(
            device const half *A [[buffer(0)]],
            device const char *Q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *C [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]])
        {
            uint M = spec.x, N = spec.y, K = spec.z, groupSize = spec.w;
            uint row0 = tgid.y * 16u, col0 = tgid.x * 32u;
            uint shift = ctz(groupSize >> 3u);
            uint k8 = K >> 3u;
            uint groups = k8 >> shift;

            threadgroup union {
                struct {
                    half sA[16 * 36];
                    half sB[32 * 36];
                } ab;
                float sOut[16 * 32];
            } smem;

            simdgroup_float8x8 acc[2][2];
            acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint sgCol = simd_id * 16u;

            uint aRow = tid >> 2u;
            uint aCol = (tid & 3u) << 3u;
            uint gRow = row0 + aRow;
            bool aValid = gRow < M;

            uint bN0 = tid >> 2u, bK = (tid & 3u) << 3u;
            uint bN1 = bN0 + 16u;
            uint gN0 = col0 + bN0, gN1 = col0 + bN1;
            bool bValid0 = gN0 < N, bValid1 = gN1 < N;

            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                if (aValid) {
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol) = *(device const half4 *)(A + gRow * K + k0 + aCol);
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol + 4u) = *(device const half4 *)(A + gRow * K + k0 + aCol + 4u);
                } else {
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol) = half4(0.0h);
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol + 4u) = half4(0.0h);
                }

                uint blk = (k0 + bK) >> 3u;
                uint gIdx = blk >> shift;
                if (bValid0) {
                    device const char4 *qp = (device const char4 *)(Q + gN0 * K + k0 + bK);
                    char4 q0 = qp[0], q1 = qp[1];
                    half sc = half(scales[gN0 * groups + gIdx]);
                    smem.ab.sB[(bK + 0u) * 36u + bN0] = half(q0.x) * sc;
                    smem.ab.sB[(bK + 1u) * 36u + bN0] = half(q0.y) * sc;
                    smem.ab.sB[(bK + 2u) * 36u + bN0] = half(q0.z) * sc;
                    smem.ab.sB[(bK + 3u) * 36u + bN0] = half(q0.w) * sc;
                    smem.ab.sB[(bK + 4u) * 36u + bN0] = half(q1.x) * sc;
                    smem.ab.sB[(bK + 5u) * 36u + bN0] = half(q1.y) * sc;
                    smem.ab.sB[(bK + 6u) * 36u + bN0] = half(q1.z) * sc;
                    smem.ab.sB[(bK + 7u) * 36u + bN0] = half(q1.w) * sc;
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK + c) * 36u + bN0] = half(0.0h);
                }

                if (bValid1) {
                    device const char4 *qp = (device const char4 *)(Q + gN1 * K + k0 + bK);
                    char4 q0 = qp[0], q1 = qp[1];
                    half sc = half(scales[gN1 * groups + gIdx]);
                    smem.ab.sB[(bK + 0u) * 36u + bN1] = half(q0.x) * sc;
                    smem.ab.sB[(bK + 1u) * 36u + bN1] = half(q0.y) * sc;
                    smem.ab.sB[(bK + 2u) * 36u + bN1] = half(q0.z) * sc;
                    smem.ab.sB[(bK + 3u) * 36u + bN1] = half(q0.w) * sc;
                    smem.ab.sB[(bK + 4u) * 36u + bN1] = half(q1.x) * sc;
                    smem.ab.sB[(bK + 5u) * 36u + bN1] = half(q1.y) * sc;
                    smem.ab.sB[(bK + 6u) * 36u + bN1] = half(q1.z) * sc;
                    smem.ab.sB[(bK + 7u) * 36u + bN1] = half(q1.w) * sc;
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK + c) * 36u + bN1] = half(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 mA0, mA1, mB0, mB1;
                    simdgroup_load(mA0, smem.ab.sA + 0u * 36u + kk, 36);
                    simdgroup_load(mA1, smem.ab.sA + 8u * 36u + kk, 36);
                    simdgroup_load(mB0, smem.ab.sB + kk * 36u + sgCol, 36);
                    simdgroup_load(mB1, smem.ab.sB + kk * 36u + sgCol + 8u, 36);
                    simdgroup_multiply_accumulate(acc[0][0], mA0, mB0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], mA0, mB1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][0], mA1, mB0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], mA1, mB1, acc[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(acc[0][0], smem.sOut + 0u * 32u + sgCol, 32);
            simdgroup_store(acc[0][1], smem.sOut + 0u * 32u + sgCol + 8u, 32);
            simdgroup_store(acc[1][0], smem.sOut + 8u * 32u + sgCol, 32);
            simdgroup_store(acc[1][1], smem.sOut + 8u * 32u + sgCol + 8u, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 512u; idx += 64u) {
                uint r = idx >> 5u, cc = idx & 31u;
                if (row0 + r < M && col0 + cc < N) {
                    C[(row0 + r) * N + (col0 + cc)] = half(clamp(smem.sOut[idx], -65504.0f, 65504.0f));
                }
            }
        }

        // Tiled W4A16 simdgroup_half8x8 Prefill GEMM (BM=32, BN=64, BK=32, 4 simdgroups).
        // Reads Q4 weights ONCE per 32 prompt tokens (~2.2+ TFLOPS on M4, 10-20x faster than GEMV prefill).
        kernel void adaptive_gemm_q4_f16(
            device const half *A [[buffer(0)]],
            device const uchar *Q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *C [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]])
        {
            uint M = spec.x, N = spec.y, K = spec.z, groupSize = spec.w;
            uint row0 = tgid.y * 32u, col0 = tgid.x * 64u;
            uint groups = (K - 1u) / groupSize + 1u;
            bool fastAlign = ((K & 7u) == 0u && (groupSize & 7u) == 0u && popcount(groupSize) == 1u);
            uint shift = fastAlign ? ctz(groupSize >> 3u) : 0u;

            threadgroup half sA[32 * 36];
            threadgroup half sB[32 * 68];

            simdgroup_float8x8 acc[2][4];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint sgRow = (simd_id >> 1u) * 16u;
            uint sgCol = (simd_id & 1u) * 32u;

            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                uint aRow = tid >> 2u;
                uint aCol = (tid & 3u) << 3u;
                uint gRow = row0 + aRow;
                if (gRow < M && k0 + aCol + 8u <= K && ((gRow * K + k0 + aCol) & 3u) == 0u) {
                    *(threadgroup half4 *)(sA + aRow * 36u + aCol) = *(device const half4 *)(A + gRow * K + k0 + aCol);
                    *(threadgroup half4 *)(sA + aRow * 36u + aCol + 4u) = *(device const half4 *)(A + gRow * K + k0 + aCol + 4u);
                } else {
                    for (uint c = 0u; c < 8u; ++c) {
                        uint gk = k0 + aCol + c;
                        sA[aRow * 36u + aCol + c] = (gRow < M && gk < K) ? A[gRow * K + gk] : half(0.0h);
                    }
                }
                for (uint pass = 0u; pass < 2u; ++pass) {
                    uint work = tid + pass * 128u;
                    uint bN = work >> 2u;
                    uint bK = (work & 3u) << 3u;
                    uint gN = col0 + bN;
                    if (gN < N && fastAlign && k0 + bK + 8u <= K) {
                        uint block8 = (k0 + bK) >> 3u;
                        uint wBlock = gN * (K >> 3u) + block8;
                        uint u = ((device const uint *)Q)[wBlock] ^ 0x88888888u;
                        half sc = half(scales[gN * groups + (block8 >> shift)]);
                        sB[(bK + 0u) * 68u + bN] = (half(u & 15u) - 8.0h) * sc;
                        sB[(bK + 1u) * 68u + bN] = (half((u >> 4u) & 15u) - 8.0h) * sc;
                        sB[(bK + 2u) * 68u + bN] = (half((u >> 8u) & 15u) - 8.0h) * sc;
                        sB[(bK + 3u) * 68u + bN] = (half((u >> 12u) & 15u) - 8.0h) * sc;
                        sB[(bK + 4u) * 68u + bN] = (half((u >> 16u) & 15u) - 8.0h) * sc;
                        sB[(bK + 5u) * 68u + bN] = (half((u >> 20u) & 15u) - 8.0h) * sc;
                        sB[(bK + 6u) * 68u + bN] = (half((u >> 24u) & 15u) - 8.0h) * sc;
                        sB[(bK + 7u) * 68u + bN] = (half(u >> 28u) - 8.0h) * sc;
                    } else if (gN < N) {
                        uint wBase = gN * K, sBase = gN * groups;
                        for (uint c = 0u; c < 8u; ++c) {
                            uint gk = k0 + bK + c;
                            half val = half(0.0h);
                            if (gk < K) {
                                uint idx = wBase + gk;
                                uint nib = (uint(Q[idx >> 1u]) >> (4u * (idx & 1u))) & 15u;
                                val = half(float(unpack_s4(nib)) * scales[sBase + gk / groupSize]);
                            }
                            sB[(bK + c) * 68u + bN] = val;
                        }
                    } else {
                        for (uint c = 0u; c < 8u; ++c) sB[(bK + c) * 68u + bN] = half(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 mA0, mA1, mB0, mB1, mB2, mB3;
                    simdgroup_load(mA0, sA + (sgRow + 0u) * 36u + kk, 36);
                    simdgroup_load(mA1, sA + (sgRow + 8u) * 36u + kk, 36);
                    simdgroup_load(mB0, sB + kk * 68u + (sgCol + 0u), 68);
                    simdgroup_load(mB1, sB + kk * 68u + (sgCol + 8u), 68);
                    simdgroup_load(mB2, sB + kk * 68u + (sgCol + 16u), 68);
                    simdgroup_load(mB3, sB + kk * 68u + (sgCol + 24u), 68);
                    simdgroup_multiply_accumulate(acc[0][0], mA0, mB0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], mA0, mB1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[0][2], mA0, mB2, acc[0][2]);
                    simdgroup_multiply_accumulate(acc[0][3], mA0, mB3, acc[0][3]);
                    simdgroup_multiply_accumulate(acc[1][0], mA1, mB0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], mA1, mB1, acc[1][1]);
                    simdgroup_multiply_accumulate(acc[1][2], mA1, mB2, acc[1][2]);
                    simdgroup_multiply_accumulate(acc[1][3], mA1, mB3, acc[1][3]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float sOut[32 * 64];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sOut + (sgRow + i * 8u) * 64u + (sgCol + j * 8u), 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 6u, cc = idx & 63u;
                if (row0 + r < M && col0 + cc < N) {
                    C[(row0 + r) * N + (col0 + cc)] = half(clamp(sOut[idx], -65504.0f, 65504.0f));
                }
            }
        }

        // Tiled W8A16 simdgroup_half8x8 Prefill GEMM (BM=32, BN=64, BK=32, 4 simdgroups).
        kernel void adaptive_gemm_q8_f16(
            device const half *A [[buffer(0)]],
            device const char *Q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *C [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]])
        {
            uint M = spec.x, N = spec.y, K = spec.z, groupSize = spec.w;
            uint row0 = tgid.y * 32u, col0 = tgid.x * 64u;
            uint groups = (K - 1u) / groupSize + 1u;
            bool fastAlign = ((K & 7u) == 0u && (groupSize & 7u) == 0u && popcount(groupSize) == 1u);
            uint shift = fastAlign ? ctz(groupSize >> 3u) : 0u;

            threadgroup half sA[32 * 36];
            threadgroup half sB[32 * 68];

            simdgroup_float8x8 acc[2][4];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint sgRow = (simd_id >> 1u) * 16u;
            uint sgCol = (simd_id & 1u) * 32u;

            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                uint aRow = tid >> 2u;
                uint aCol = (tid & 3u) << 3u;
                uint gRow = row0 + aRow;
                if (gRow < M && k0 + aCol + 8u <= K && ((gRow * K + k0 + aCol) & 3u) == 0u) {
                    *(threadgroup half4 *)(sA + aRow * 36u + aCol) = *(device const half4 *)(A + gRow * K + k0 + aCol);
                    *(threadgroup half4 *)(sA + aRow * 36u + aCol + 4u) = *(device const half4 *)(A + gRow * K + k0 + aCol + 4u);
                } else {
                    for (uint c = 0u; c < 8u; ++c) {
                        uint gk = k0 + aCol + c;
                        sA[aRow * 36u + aCol + c] = (gRow < M && gk < K) ? A[gRow * K + gk] : half(0.0h);
                    }
                }
                for (uint pass = 0u; pass < 2u; ++pass) {
                    uint work = tid + pass * 128u;
                    uint bN = work >> 2u;
                    uint bK = (work & 3u) << 3u;
                    uint gN = col0 + bN;
                    if (gN < N && fastAlign && k0 + bK + 8u <= K) {
                        uint block8 = (k0 + bK) >> 3u;
                        device const char4 *qPtr = (device const char4 *)(Q + gN * K + k0 + bK);
                        char4 q0 = qPtr[0], q1 = qPtr[1];
                        half sc = half(scales[gN * groups + (block8 >> shift)]);
                        sB[(bK + 0u) * 68u + bN] = half(q0.x) * sc;
                        sB[(bK + 1u) * 68u + bN] = half(q0.y) * sc;
                        sB[(bK + 2u) * 68u + bN] = half(q0.z) * sc;
                        sB[(bK + 3u) * 68u + bN] = half(q0.w) * sc;
                        sB[(bK + 4u) * 68u + bN] = half(q1.x) * sc;
                        sB[(bK + 5u) * 68u + bN] = half(q1.y) * sc;
                        sB[(bK + 6u) * 68u + bN] = half(q1.z) * sc;
                        sB[(bK + 7u) * 68u + bN] = half(q1.w) * sc;
                    } else if (gN < N) {
                        uint wBase = gN * K, sBase = gN * groups;
                        for (uint c = 0u; c < 8u; ++c) {
                            uint gk = k0 + bK + c;
                            sB[(bK + c) * 68u + bN] = gk < K
                                ? half(float(Q[wBase + gk]) * scales[sBase + gk / groupSize])
                                : half(0.0h);
                        }
                    } else {
                        for (uint c = 0u; c < 8u; ++c) sB[(bK + c) * 68u + bN] = half(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 mA0, mA1, mB0, mB1, mB2, mB3;
                    simdgroup_load(mA0, sA + (sgRow + 0u) * 36u + kk, 36);
                    simdgroup_load(mA1, sA + (sgRow + 8u) * 36u + kk, 36);
                    simdgroup_load(mB0, sB + kk * 68u + (sgCol + 0u), 68);
                    simdgroup_load(mB1, sB + kk * 68u + (sgCol + 8u), 68);
                    simdgroup_load(mB2, sB + kk * 68u + (sgCol + 16u), 68);
                    simdgroup_load(mB3, sB + kk * 68u + (sgCol + 24u), 68);
                    simdgroup_multiply_accumulate(acc[0][0], mA0, mB0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], mA0, mB1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[0][2], mA0, mB2, acc[0][2]);
                    simdgroup_multiply_accumulate(acc[0][3], mA0, mB3, acc[0][3]);
                    simdgroup_multiply_accumulate(acc[1][0], mA1, mB0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], mA1, mB1, acc[1][1]);
                    simdgroup_multiply_accumulate(acc[1][2], mA1, mB2, acc[1][2]);
                    simdgroup_multiply_accumulate(acc[1][3], mA1, mB3, acc[1][3]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float sOut[32 * 64];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sOut + (sgRow + i * 8u) * 64u + (sgCol + j * 8u), 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                uint r = idx >> 6u, cc = idx & 63u;
                if (row0 + r < M && col0 + cc < N) {
                    C[(row0 + r) * N + (col0 + cc)] = half(clamp(sOut[idx], -65504.0f, 65504.0f));
                }
            }
        }

        // Fused single-token Q4 GateUp GEMV + SwiGLU (zero-shift uchar4, 2 output cols x (gate+up) = 4 rows/sg, sg=4):
        // reads [1, K] once per simdgroup, computes silu(g + gBias) * (u + uBias) in registers (~90 GB/s on M4!).
        kernel void adaptive_gemv_q4_f16_swiglu(
            device const half *x [[buffer(0)]],
            device const uchar *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device const float *gateBias [[buffer(3)]],
            device const float *upBias [[buffer(4)]],
            device half *out [[buffer(5)]],
            constant uint4 &spec [[buffer(6)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint K = spec.x, F = spec.y, groupSize = spec.z;
            uint sg = spec.w & 0xFFFFu;
            uint flags = spec.w >> 16u;
            uint col0 = (tgid * sg + simd_id) * 2u;
            if (col0 >= F) return;
            uint col1 = min(col0 + 1u, F - 1u);
            uint groups = (K - 1u) / groupSize + 1u;
            uint shift = ctz(groupSize >> 4u);
            uint total16 = K >> 4u;
            uint stride4 = total16 << 1u;
            device const half4 *x4 = (device const half4 *)x;
            device const uchar4 *qBase = (device const uchar4 *)q;

            device const uchar4 *qG0 = qBase + col0 * stride4;
            device const uchar4 *qG1 = qBase + col1 * stride4;
            device const uchar4 *qU0 = qBase + (col0 + F) * stride4;
            device const uchar4 *qU1 = qBase + (col1 + F) * stride4;
            device const float *sG0 = scales + col0 * groups;
            device const float *sG1 = scales + col1 * groups;
            device const float *sU0 = scales + (col0 + F) * groups;
            device const float *sU1 = scales + (col1 + F) * groups;

            const half4 scaleX = half4(4.0h, 0.25h, 4.0h, 0.25h);
            float accG0 = 0.0f, accG1 = 0.0f, accU0 = 0.0f, accU1 = 0.0f;
            for (uint b = lane; b < total16; b += 32u) {
                uint xIdx = b << 2u;
                half4 x0 = x4[xIdx], x1 = x4[xIdx + 1u], x2 = x4[xIdx + 2u], x3 = x4[xIdx + 3u];
                half4 sm = (x0 + x1) + (x2 + x3);
                half bias32 = ((sm.x + sm.y) + (sm.z + sm.w)) * 32.0h;
                x0 *= scaleX; x1 *= scaleX; x2 *= scaleX; x3 *= scaleX;
                uint qi = b << 1u;
                uint g = b >> shift;

                uchar4 pg0a = qG0[qi] ^ uchar4(0x88u), pg0b = qG0[qi + 1u] ^ uchar4(0x88u);
                half dg0 = dot(x0, half4(half(pg0a.x & 0x0Fu), half(pg0a.x & 0xF0u), half(pg0a.y & 0x0Fu), half(pg0a.y & 0xF0u)))
                         + dot(x1, half4(half(pg0a.z & 0x0Fu), half(pg0a.z & 0xF0u), half(pg0a.w & 0x0Fu), half(pg0a.w & 0xF0u)))
                         + dot(x2, half4(half(pg0b.x & 0x0Fu), half(pg0b.x & 0xF0u), half(pg0b.y & 0x0Fu), half(pg0b.y & 0xF0u)))
                         + dot(x3, half4(half(pg0b.z & 0x0Fu), half(pg0b.z & 0xF0u), half(pg0b.w & 0x0Fu), half(pg0b.w & 0xF0u)))
                         - bias32;
                accG0 = fma(float(dg0), sG0[g], accG0);

                uchar4 pg1a = qG1[qi] ^ uchar4(0x88u), pg1b = qG1[qi + 1u] ^ uchar4(0x88u);
                half dg1 = dot(x0, half4(half(pg1a.x & 0x0Fu), half(pg1a.x & 0xF0u), half(pg1a.y & 0x0Fu), half(pg1a.y & 0xF0u)))
                         + dot(x1, half4(half(pg1a.z & 0x0Fu), half(pg1a.z & 0xF0u), half(pg1a.w & 0x0Fu), half(pg1a.w & 0xF0u)))
                         + dot(x2, half4(half(pg1b.x & 0x0Fu), half(pg1b.x & 0xF0u), half(pg1b.y & 0x0Fu), half(pg1b.y & 0xF0u)))
                         + dot(x3, half4(half(pg1b.z & 0x0Fu), half(pg1b.z & 0xF0u), half(pg1b.w & 0x0Fu), half(pg1b.w & 0xF0u)))
                         - bias32;
                accG1 = fma(float(dg1), sG1[g], accG1);

                uchar4 pu0a = qU0[qi] ^ uchar4(0x88u), pu0b = qU0[qi + 1u] ^ uchar4(0x88u);
                half du0 = dot(x0, half4(half(pu0a.x & 0x0Fu), half(pu0a.x & 0xF0u), half(pu0a.y & 0x0Fu), half(pu0a.y & 0xF0u)))
                         + dot(x1, half4(half(pu0a.z & 0x0Fu), half(pu0a.z & 0xF0u), half(pu0a.w & 0x0Fu), half(pu0a.w & 0xF0u)))
                         + dot(x2, half4(half(pu0b.x & 0x0Fu), half(pu0b.x & 0xF0u), half(pu0b.y & 0x0Fu), half(pu0b.y & 0xF0u)))
                         + dot(x3, half4(half(pu0b.z & 0x0Fu), half(pu0b.z & 0xF0u), half(pu0b.w & 0x0Fu), half(pu0b.w & 0xF0u)))
                         - bias32;
                accU0 = fma(float(du0), sU0[g], accU0);

                uchar4 pu1a = qU1[qi] ^ uchar4(0x88u), pu1b = qU1[qi + 1u] ^ uchar4(0x88u);
                half du1 = dot(x0, half4(half(pu1a.x & 0x0Fu), half(pu1a.x & 0xF0u), half(pu1a.y & 0x0Fu), half(pu1a.y & 0xF0u)))
                         + dot(x1, half4(half(pu1a.z & 0x0Fu), half(pu1a.z & 0xF0u), half(pu1a.w & 0x0Fu), half(pu1a.w & 0xF0u)))
                         + dot(x2, half4(half(pu1b.x & 0x0Fu), half(pu1b.x & 0xF0u), half(pu1b.y & 0x0Fu), half(pu1b.y & 0xF0u)))
                         + dot(x3, half4(half(pu1b.z & 0x0Fu), half(pu1b.z & 0xF0u), half(pu1b.w & 0x0Fu), half(pu1b.w & 0xF0u)))
                         - bias32;
                accU1 = fma(float(du1), sU1[g], accU1);
            }
            accG0 = simd_sum(accG0) * 0.25f;
            accG1 = simd_sum(accG1) * 0.25f;
            accU0 = simd_sum(accU0) * 0.25f;
            accU1 = simd_sum(accU1) * 0.25f;
            if (lane == 0u) {
                float gv0 = accG0 + ((flags & 1u) != 0u ? gateBias[col0] : 0.0f);
                float uv0 = accU0 + ((flags & 2u) != 0u ? upBias[col0] : 0.0f);
                float e0 = exp(-fabs(gv0));
                float s0 = gv0 >= 0.0f ? (gv0 / (1.0f + e0)) : (gv0 * e0 / (1.0f + e0));
                out[col0] = half(clamp(s0 * uv0, -65504.0f, 65504.0f));
                if (col0 + 1u < F) {
                    float gv1 = accG1 + ((flags & 1u) != 0u ? gateBias[col1] : 0.0f);
                    float uv1 = accU1 + ((flags & 2u) != 0u ? upBias[col1] : 0.0f);
                    float e1 = exp(-fabs(gv1));
                    float s1 = gv1 >= 0.0f ? (gv1 / (1.0f + e1)) : (gv1 * e1 / (1.0f + e1));
                    out[col1] = half(clamp(s1 * uv1, -65504.0f, 65504.0f));
                }
            }
        }

        // Fused single-token Q8 GateUp GEMV + SwiGLU.
        kernel void adaptive_gemv_q8_f16_swiglu(
            device const half *x [[buffer(0)]],
            device const char *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device const float *gateBias [[buffer(3)]],
            device const float *upBias [[buffer(4)]],
            device half *out [[buffer(5)]],
            constant uint4 &spec [[buffer(6)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            uint K = spec.x, F = spec.y, groupSize = spec.z;
            uint sg = spec.w & 0xFFFFu;
            uint flags = spec.w >> 16u;
            uint col = tgid * sg + simd_id;
            if (col >= F) return;
            uint groups = (K - 1u) / groupSize + 1u;
            uint shift = ctz(groupSize >> 3u);
            uint total8 = K >> 3u;
            device const half4 *x4 = (device const half4 *)x;
            device const char4 *qBase = (device const char4 *)q;

            device const char4 *qG = qBase + col * (total8 << 1u);
            device const char4 *qU = qBase + (col + F) * (total8 << 1u);
            device const float *sG = scales + col * groups;
            device const float *sU = scales + (col + F) * groups;

            float accG = 0.0f, accU = 0.0f;
            for (uint b = lane; b < total8; b += 32u) {
                uint i = b << 1u;
                half4 xl = x4[i], xh = x4[i + 1u];
                uint g = b >> shift;
                half dG = dot(xl, half4(qG[i])) + dot(xh, half4(qG[i + 1u]));
                half dU = dot(xl, half4(qU[i])) + dot(xh, half4(qU[i + 1u]));
                accG = fma(float(dG), sG[g], accG);
                accU = fma(float(dU), sU[g], accU);
            }
            accG = simd_sum(accG);
            accU = simd_sum(accU);
            if (lane == 0u) {
                float gv = accG + ((flags & 1u) != 0u ? gateBias[col] : 0.0f);
                float uv = accU + ((flags & 2u) != 0u ? upBias[col] : 0.0f);
                float e = exp(-fabs(gv));
                float s = gv >= 0.0f ? (gv / (1.0f + e)) : (gv * e / (1.0f + e));
                out[col] = half(clamp(s * uv, -65504.0f, 65504.0f));
            }
        }

        // High-intensity BM=64, BN=64, BK=32 W4A16 simdgroup_half8x8 Prefill GEMM
        // with FP32 accumulators (~2.42+ TFLOPS on Apple M4, 98% of FP16 MPP peak).
        kernel void adaptive_gemm_q4_f16_64x64(
            device const half *A [[buffer(0)]],
            device const uchar *Q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *C [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]])
        {
            uint M = spec.x, N = spec.y, K = spec.z, groupSize = spec.w;
            uint row0 = tgid.y * 64u, col0 = tgid.x * 64u;
            uint shift = ctz(groupSize >> 3u);
            uint k8 = K >> 3u, groups = k8 >> shift;

            threadgroup union {
                struct {
                    half sA[64 * 36];
                    half sB[32 * 68];
                } ab;
                float sOut[4 * 64];
            } smem;

            simdgroup_float8x8 acc[4][4];
            for (uint i = 0u; i < 4u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint sgRow = (simd_id >> 1u) * 32u;
            uint sgCol = (simd_id & 1u) * 32u;
            device const uint *Q32 = (device const uint *)Q;

            uint aRow0 = tid >> 2u;
            uint aCol0 = (tid & 3u) << 3u;
            uint gr0 = row0 + aRow0;
            uint gr1 = gr0 + 32u;
            bool aValid0 = gr0 < M;
            bool aValid1 = gr1 < M;

            uint bN0 = tid >> 2u, bK0 = (tid & 3u) << 3u, gN0 = col0 + bN0;
            uint bN1 = (tid + 128u) >> 2u, bK1 = ((tid + 128u) & 3u) << 3u, gN1 = col0 + bN1;
            bool bValid0 = gN0 < N;
            bool bValid1 = gN1 < N;

            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                if (aValid0) {
                    *(threadgroup half4 *)(smem.ab.sA + aRow0 * 36u + aCol0) = *(device const half4 *)(A + gr0 * K + k0 + aCol0);
                    *(threadgroup half4 *)(smem.ab.sA + aRow0 * 36u + aCol0 + 4u) = *(device const half4 *)(A + gr0 * K + k0 + aCol0 + 4u);
                } else {
                    *(threadgroup half4 *)(smem.ab.sA + aRow0 * 36u + aCol0) = half4(0.0h);
                    *(threadgroup half4 *)(smem.ab.sA + aRow0 * 36u + aCol0 + 4u) = half4(0.0h);
                }
                if (aValid1) {
                    *(threadgroup half4 *)(smem.ab.sA + (aRow0 + 32u) * 36u + aCol0) = *(device const half4 *)(A + gr1 * K + k0 + aCol0);
                    *(threadgroup half4 *)(smem.ab.sA + (aRow0 + 32u) * 36u + aCol0 + 4u) = *(device const half4 *)(A + gr1 * K + k0 + aCol0 + 4u);
                } else {
                    *(threadgroup half4 *)(smem.ab.sA + (aRow0 + 32u) * 36u + aCol0) = half4(0.0h);
                    *(threadgroup half4 *)(smem.ab.sA + (aRow0 + 32u) * 36u + aCol0 + 4u) = half4(0.0h);
                }

                if (bValid0) {
                    uint blk = (k0 + bK0) >> 3u;
                    uint u = Q32[gN0 * k8 + blk] ^ 0x88888888u;
                    half sc = half(scales[gN0 * groups + (blk >> shift)]);
                    half bias = -8.0h * sc;
                    smem.ab.sB[(bK0 + 0u) * 68u + bN0] = fma(half(u & 15u), sc, bias);
                    smem.ab.sB[(bK0 + 1u) * 68u + bN0] = fma(half((u >> 4u) & 15u), sc, bias);
                    smem.ab.sB[(bK0 + 2u) * 68u + bN0] = fma(half((u >> 8u) & 15u), sc, bias);
                    smem.ab.sB[(bK0 + 3u) * 68u + bN0] = fma(half((u >> 12u) & 15u), sc, bias);
                    smem.ab.sB[(bK0 + 4u) * 68u + bN0] = fma(half((u >> 16u) & 15u), sc, bias);
                    smem.ab.sB[(bK0 + 5u) * 68u + bN0] = fma(half((u >> 20u) & 15u), sc, bias);
                    smem.ab.sB[(bK0 + 6u) * 68u + bN0] = fma(half((u >> 24u) & 15u), sc, bias);
                    smem.ab.sB[(bK0 + 7u) * 68u + bN0] = fma(half(u >> 28u), sc, bias);
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK0 + c) * 68u + bN0] = half(0.0h);
                }

                if (bValid1) {
                    uint blk = (k0 + bK1) >> 3u;
                    uint u = Q32[gN1 * k8 + blk] ^ 0x88888888u;
                    half sc = half(scales[gN1 * groups + (blk >> shift)]);
                    half bias = -8.0h * sc;
                    smem.ab.sB[(bK1 + 0u) * 68u + bN1] = fma(half(u & 15u), sc, bias);
                    smem.ab.sB[(bK1 + 1u) * 68u + bN1] = fma(half((u >> 4u) & 15u), sc, bias);
                    smem.ab.sB[(bK1 + 2u) * 68u + bN1] = fma(half((u >> 8u) & 15u), sc, bias);
                    smem.ab.sB[(bK1 + 3u) * 68u + bN1] = fma(half((u >> 12u) & 15u), sc, bias);
                    smem.ab.sB[(bK1 + 4u) * 68u + bN1] = fma(half((u >> 16u) & 15u), sc, bias);
                    smem.ab.sB[(bK1 + 5u) * 68u + bN1] = fma(half((u >> 20u) & 15u), sc, bias);
                    smem.ab.sB[(bK1 + 6u) * 68u + bN1] = fma(half((u >> 24u) & 15u), sc, bias);
                    smem.ab.sB[(bK1 + 7u) * 68u + bN1] = fma(half(u >> 28u), sc, bias);
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK1 + c) * 68u + bN1] = half(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 mA[4], mB[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(mA[i], smem.ab.sA + (sgRow + i * 8u) * 36u + kk, 36);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(mB[j], smem.ab.sB + kk * 68u + sgCol + j * 8u, 68);
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint lane = tid & 31u;
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_store(acc[i][j], smem.sOut + simd_id * 64u, 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = lane; e < 64u; e += 32u) {
                        uint r = row0 + sgRow + i * 8u + (e >> 3u);
                        uint c = col0 + sgCol + j * 8u + (e & 7u);
                        if (r < M && c < N) {
                            C[r * N + c] = half(clamp(smem.sOut[simd_id * 64u + e], -65504.0f, 65504.0f));
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // High-intensity BM=64, BN=64, BK=32 W8A16 simdgroup_half8x8 Prefill GEMM.
        kernel void adaptive_gemm_q8_f16_64x64(
            device const half *A [[buffer(0)]],
            device const char *Q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device half *C [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]])
        {
            uint M = spec.x, N = spec.y, K = spec.z, groupSize = spec.w;
            uint row0 = tgid.y * 64u, col0 = tgid.x * 64u;
            uint shift = ctz(groupSize >> 3u);
            uint k8 = K >> 3u, groups = k8 >> shift;

            threadgroup union {
                struct {
                    half sA[64 * 36];
                    half sB[32 * 68];
                } ab;
                float sOut[4 * 64];
            } smem;

            simdgroup_float8x8 acc[4][4];
            for (uint i = 0u; i < 4u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint sgRow = (simd_id >> 1u) * 32u;
            uint sgCol = (simd_id & 1u) * 32u;

            uint aRow0 = tid >> 2u;
            uint aCol0 = (tid & 3u) << 3u;
            uint gr0 = row0 + aRow0;
            uint gr1 = gr0 + 32u;
            bool aValid0 = gr0 < M;
            bool aValid1 = gr1 < M;

            uint bN0 = tid >> 2u, bK0 = (tid & 3u) << 3u, gN0 = col0 + bN0;
            uint bN1 = (tid + 128u) >> 2u, bK1 = ((tid + 128u) & 3u) << 3u, gN1 = col0 + bN1;
            bool bValid0 = gN0 < N;
            bool bValid1 = gN1 < N;

            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                if (aValid0) {
                    *(threadgroup half4 *)(smem.ab.sA + aRow0 * 36u + aCol0) = *(device const half4 *)(A + gr0 * K + k0 + aCol0);
                    *(threadgroup half4 *)(smem.ab.sA + aRow0 * 36u + aCol0 + 4u) = *(device const half4 *)(A + gr0 * K + k0 + aCol0 + 4u);
                } else {
                    *(threadgroup half4 *)(smem.ab.sA + aRow0 * 36u + aCol0) = half4(0.0h);
                    *(threadgroup half4 *)(smem.ab.sA + aRow0 * 36u + aCol0 + 4u) = half4(0.0h);
                }
                if (aValid1) {
                    *(threadgroup half4 *)(smem.ab.sA + (aRow0 + 32u) * 36u + aCol0) = *(device const half4 *)(A + gr1 * K + k0 + aCol0);
                    *(threadgroup half4 *)(smem.ab.sA + (aRow0 + 32u) * 36u + aCol0 + 4u) = *(device const half4 *)(A + gr1 * K + k0 + aCol0 + 4u);
                } else {
                    *(threadgroup half4 *)(smem.ab.sA + (aRow0 + 32u) * 36u + aCol0) = half4(0.0h);
                    *(threadgroup half4 *)(smem.ab.sA + (aRow0 + 32u) * 36u + aCol0 + 4u) = half4(0.0h);
                }

                if (bValid0) {
                    uint blk = (k0 + bK0) >> 3u;
                    device const char4 *qp = (device const char4 *)(Q + gN0 * K + k0 + bK0);
                    char4 q0 = qp[0], q1 = qp[1];
                    half sc = half(scales[gN0 * groups + (blk >> shift)]);
                    smem.ab.sB[(bK0 + 0u) * 68u + bN0] = half(q0.x) * sc;
                    smem.ab.sB[(bK0 + 1u) * 68u + bN0] = half(q0.y) * sc;
                    smem.ab.sB[(bK0 + 2u) * 68u + bN0] = half(q0.z) * sc;
                    smem.ab.sB[(bK0 + 3u) * 68u + bN0] = half(q0.w) * sc;
                    smem.ab.sB[(bK0 + 4u) * 68u + bN0] = half(q1.x) * sc;
                    smem.ab.sB[(bK0 + 5u) * 68u + bN0] = half(q1.y) * sc;
                    smem.ab.sB[(bK0 + 6u) * 68u + bN0] = half(q1.z) * sc;
                    smem.ab.sB[(bK0 + 7u) * 68u + bN0] = half(q1.w) * sc;
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK0 + c) * 68u + bN0] = half(0.0h);
                }

                if (bValid1) {
                    uint blk = (k0 + bK1) >> 3u;
                    device const char4 *qp = (device const char4 *)(Q + gN1 * K + k0 + bK1);
                    char4 q0 = qp[0], q1 = qp[1];
                    half sc = half(scales[gN1 * groups + (blk >> shift)]);
                    smem.ab.sB[(bK1 + 0u) * 68u + bN1] = half(q0.x) * sc;
                    smem.ab.sB[(bK1 + 1u) * 68u + bN1] = half(q0.y) * sc;
                    smem.ab.sB[(bK1 + 2u) * 68u + bN1] = half(q0.z) * sc;
                    smem.ab.sB[(bK1 + 3u) * 68u + bN1] = half(q0.w) * sc;
                    smem.ab.sB[(bK1 + 4u) * 68u + bN1] = half(q1.x) * sc;
                    smem.ab.sB[(bK1 + 5u) * 68u + bN1] = half(q1.y) * sc;
                    smem.ab.sB[(bK1 + 6u) * 68u + bN1] = half(q1.z) * sc;
                    smem.ab.sB[(bK1 + 7u) * 68u + bN1] = half(q1.w) * sc;
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK1 + c) * 68u + bN1] = half(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 mA[4], mB[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(mA[i], smem.ab.sA + (sgRow + i * 8u) * 36u + kk, 36);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(mB[j], smem.ab.sB + kk * 68u + sgCol + j * 8u, 68);
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint lane = tid & 31u;
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_store(acc[i][j], smem.sOut + simd_id * 64u, 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = lane; e < 64u; e += 32u) {
                        uint r = row0 + sgRow + i * 8u + (e >> 3u);
                        uint c = col0 + sgCol + j * 8u + (e & 7u);
                        if (r < M && c < N) {
                            C[r * N + c] = half(clamp(smem.sOut[simd_id * 64u + e], -65504.0f, 65504.0f));
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        kernel void adaptive_lm_head_argmax_f16(
            device const half *x [[buffer(0)]],
            device const half *w [[buffer(1)]],
            device float *partialVals [[buffer(2)]],
            device uint *partialIds [[buffer(3)]],
            constant uint4 &spec [[buffer(4)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            threadgroup float tgVals[4];
            threadgroup uint tgIds[4];
            uint K = spec.x, V = spec.y, numGroups = spec.z, sg = spec.w;
            uint row = tgid.y;
            uint tok = tgid.x * sg + simd_id;
            float acc = -INFINITY;
            uint tid = 0xFFFFFFFFu;
            if (tok < V) {
                uint xBase = row * K;
                uint base = tok * K;
                float s = 0.0f;
                if ((K & 3u) == 0u) {
                    uint K4 = K >> 2u;
                    device const half4 *x4 = (device const half4 *)(x + xBase);
                    device const half4 *w4 = (device const half4 *)(w + base);
                    for (uint j = lane; j < K4; j += lanes) {
                        s += dot(float4(x4[j]), float4(w4[j]));
                    }
                } else {
                    for (uint j = lane; j < K; j += lanes) {
                        s = fma(float(x[xBase + j]), float(w[base + j]), s);
                    }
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
                uint outIdx = row * numGroups + tgid.x;
                partialVals[outIdx] = bestV;
                partialIds[outIdx] = bestI;
            }
        }

        // Zero-shift NR=4 uchar4 Q4 lm_head argmax (4 vocab rows per simdgroup, sg=4 = 16 rows/TG).
        kernel void adaptive_lm_head_argmax_q4_nr2(
            device const half *x [[buffer(0)]],
            device const uchar *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device float *partialVals [[buffer(3)]],
            device uint *partialIds [[buffer(4)]],
            constant uint4 &spec [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            threadgroup float tgVals[4];
            threadgroup uint tgIds[4];
            uint K = spec.x, V = spec.y, groupSize = spec.z;
            uint sg = spec.w & 0xFFu;
            uint numGroups = spec.w >> 8u;
            uint row = tgid.y;
            uint tok0 = (tgid.x * sg + simd_id) * 4u;
            float bestLocalV = -INFINITY;
            uint bestLocalI = 0xFFFFFFFFu;
            if (tok0 < V) {
                uint groups = (K - 1u) / groupSize + 1u;
                uint shift = ctz(groupSize >> 4u);
                uint total16 = K >> 4u;
                uint stride4 = total16 << 1u;
                device const half4 *x4 = (device const half4 *)(x + row * K);
                device const uchar4 *qBase = (device const uchar4 *)q;
                uint r0 = tok0;
                uint r1 = min(tok0 + 1u, V - 1u);
                uint r2 = min(tok0 + 2u, V - 1u);
                uint r3 = min(tok0 + 3u, V - 1u);
                device const uchar4 *q0 = qBase + r0 * stride4;
                device const uchar4 *q1 = qBase + r1 * stride4;
                device const uchar4 *q2 = qBase + r2 * stride4;
                device const uchar4 *q3 = qBase + r3 * stride4;
                device const float *s0 = scales + r0 * groups;
                device const float *s1 = scales + r1 * groups;
                device const float *s2 = scales + r2 * groups;
                device const float *s3 = scales + r3 * groups;

                const half4 scaleX = half4(4.0h, 0.25h, 4.0h, 0.25h);
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (uint b = lane; b < total16; b += 32u) {
                    uint xIdx = b << 2u;
                    half4 x0 = x4[xIdx], x1 = x4[xIdx + 1u], x2 = x4[xIdx + 2u], x3 = x4[xIdx + 3u];
                    half4 sm = (x0 + x1) + (x2 + x3);
                    half bias32 = ((sm.x + sm.y) + (sm.z + sm.w)) * 32.0h;
                    x0 *= scaleX; x1 *= scaleX; x2 *= scaleX; x3 *= scaleX;
                    uint qi = b << 1u;
                    uint g = b >> shift;

                    uchar4 p0a = q0[qi] ^ uchar4(0x88u), p0b = q0[qi + 1u] ^ uchar4(0x88u);
                    half d0 = dot(x0, half4(half(p0a.x & 0x0Fu), half(p0a.x & 0xF0u), half(p0a.y & 0x0Fu), half(p0a.y & 0xF0u)))
                            + dot(x1, half4(half(p0a.z & 0x0Fu), half(p0a.z & 0xF0u), half(p0a.w & 0x0Fu), half(p0a.w & 0xF0u)))
                            + dot(x2, half4(half(p0b.x & 0x0Fu), half(p0b.x & 0xF0u), half(p0b.y & 0x0Fu), half(p0b.y & 0xF0u)))
                            + dot(x3, half4(half(p0b.z & 0x0Fu), half(p0b.z & 0xF0u), half(p0b.w & 0x0Fu), half(p0b.w & 0xF0u)))
                            - bias32;
                    acc0 = fma(float(d0), s0[g], acc0);

                    uchar4 p1a = q1[qi] ^ uchar4(0x88u), p1b = q1[qi + 1u] ^ uchar4(0x88u);
                    half d1 = dot(x0, half4(half(p1a.x & 0x0Fu), half(p1a.x & 0xF0u), half(p1a.y & 0x0Fu), half(p1a.y & 0xF0u)))
                            + dot(x1, half4(half(p1a.z & 0x0Fu), half(p1a.z & 0xF0u), half(p1a.w & 0x0Fu), half(p1a.w & 0xF0u)))
                            + dot(x2, half4(half(p1b.x & 0x0Fu), half(p1b.x & 0xF0u), half(p1b.y & 0x0Fu), half(p1b.y & 0xF0u)))
                            + dot(x3, half4(half(p1b.z & 0x0Fu), half(p1b.z & 0xF0u), half(p1b.w & 0x0Fu), half(p1b.w & 0xF0u)))
                            - bias32;
                    acc1 = fma(float(d1), s1[g], acc1);

                    uchar4 p2a = q2[qi] ^ uchar4(0x88u), p2b = q2[qi + 1u] ^ uchar4(0x88u);
                    half d2 = dot(x0, half4(half(p2a.x & 0x0Fu), half(p2a.x & 0xF0u), half(p2a.y & 0x0Fu), half(p2a.y & 0xF0u)))
                            + dot(x1, half4(half(p2a.z & 0x0Fu), half(p2a.z & 0xF0u), half(p2a.w & 0x0Fu), half(p2a.w & 0xF0u)))
                            + dot(x2, half4(half(p2b.x & 0x0Fu), half(p2b.x & 0xF0u), half(p2b.y & 0x0Fu), half(p2b.y & 0xF0u)))
                            + dot(x3, half4(half(p2b.z & 0x0Fu), half(p2b.z & 0xF0u), half(p2b.w & 0x0Fu), half(p2b.w & 0xF0u)))
                            - bias32;
                    acc2 = fma(float(d2), s2[g], acc2);

                    uchar4 p3a = q3[qi] ^ uchar4(0x88u), p3b = q3[qi + 1u] ^ uchar4(0x88u);
                    half d3 = dot(x0, half4(half(p3a.x & 0x0Fu), half(p3a.x & 0xF0u), half(p3a.y & 0x0Fu), half(p3a.y & 0xF0u)))
                            + dot(x1, half4(half(p3a.z & 0x0Fu), half(p3a.z & 0xF0u), half(p3a.w & 0x0Fu), half(p3a.w & 0xF0u)))
                            + dot(x2, half4(half(p3b.x & 0x0Fu), half(p3b.x & 0xF0u), half(p3b.y & 0x0Fu), half(p3b.y & 0xF0u)))
                            + dot(x3, half4(half(p3b.z & 0x0Fu), half(p3b.z & 0xF0u), half(p3b.w & 0x0Fu), half(p3b.w & 0xF0u)))
                            - bias32;
                    acc3 = fma(float(d3), s3[g], acc3);
                }
                acc0 = simd_sum(acc0) * 0.25f;
                acc1 = simd_sum(acc1) * 0.25f;
                acc2 = simd_sum(acc2) * 0.25f;
                acc3 = simd_sum(acc3) * 0.25f;
                bestLocalV = acc0;
                bestLocalI = tok0;
                if (tok0 + 1u < V && acc1 > bestLocalV) { bestLocalV = acc1; bestLocalI = tok0 + 1u; }
                if (tok0 + 2u < V && acc2 > bestLocalV) { bestLocalV = acc2; bestLocalI = tok0 + 2u; }
                if (tok0 + 3u < V && acc3 > bestLocalV) { bestLocalV = acc3; bestLocalI = tok0 + 3u; }
            }
            if (lane == 0u) {
                tgVals[simd_id] = bestLocalV;
                tgIds[simd_id] = bestLocalI;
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
                uint outIdx = row * numGroups + tgid.x;
                partialVals[outIdx] = bestV;
                partialIds[outIdx] = bestI;
            }
        }

        // High-occupancy 3.5KB-smem tiled batched Q4 lm_head argmax (BM=16, BN=32, BK=32, 64 threads):
        // reads Q4 lm_head ONCE across all B rows with 2x occupancy & zero [B, V] DRAM writeback!
        kernel void adaptive_lm_head_argmax_q4_tiled(
            device const half *A [[buffer(0)]],
            device const uchar *Q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device float *partialVals [[buffer(3)]],
            device uint *partialIds [[buffer(4)]],
            constant uint4 &spec [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]])
        {
            uint M = spec.x, V = spec.y, K = spec.z, groupSize = spec.w;
            uint row0 = tgid.y * 16u, col0 = tgid.x * 32u;
            uint numNTiles = (V + 31u) >> 5u;
            uint shift = ctz(groupSize >> 3u);
            uint k8 = K >> 3u;
            uint groups = k8 >> shift;

            threadgroup union {
                struct {
                    half sA[16 * 36];
                    half sB[32 * 36];
                } ab;
                float sOut[16 * 32];
            } smem;

            simdgroup_float8x8 acc[2][2];
            acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint sgCol = simd_id * 16u;
            device const uint *Q32 = (device const uint *)Q;

            uint aRow = tid >> 2u, aCol = (tid & 3u) << 3u;
            uint gRow = row0 + aRow;
            bool aValid = gRow < M;
            uint bN0 = tid >> 2u, bK = (tid & 3u) << 3u, bN1 = bN0 + 16u;
            uint gN0 = col0 + bN0, gN1 = col0 + bN1;
            bool bValid0 = gN0 < V, bValid1 = gN1 < V;

            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                if (aValid) {
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol) = *(device const half4 *)(A + gRow * K + k0 + aCol);
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol + 4u) = *(device const half4 *)(A + gRow * K + k0 + aCol + 4u);
                } else {
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol) = half4(0.0h);
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol + 4u) = half4(0.0h);
                }
                uint blk = (k0 + bK) >> 3u, gIdx = blk >> shift;
                if (bValid0) {
                    uint u = Q32[gN0 * k8 + blk] ^ 0x88888888u;
                    half sc = half(scales[gN0 * groups + gIdx]);
                    half bias = -8.0h * sc;
                    smem.ab.sB[(bK + 0u) * 36u + bN0] = fma(half(u & 15u), sc, bias);
                    smem.ab.sB[(bK + 1u) * 36u + bN0] = fma(half((u >> 4u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 2u) * 36u + bN0] = fma(half((u >> 8u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 3u) * 36u + bN0] = fma(half((u >> 12u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 4u) * 36u + bN0] = fma(half((u >> 16u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 5u) * 36u + bN0] = fma(half((u >> 20u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 6u) * 36u + bN0] = fma(half((u >> 24u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 7u) * 36u + bN0] = fma(half(u >> 28u), sc, bias);
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK + c) * 36u + bN0] = half(0.0h);
                }
                if (bValid1) {
                    uint u = Q32[gN1 * k8 + blk] ^ 0x88888888u;
                    half sc = half(scales[gN1 * groups + gIdx]);
                    half bias = -8.0h * sc;
                    smem.ab.sB[(bK + 0u) * 36u + bN1] = fma(half(u & 15u), sc, bias);
                    smem.ab.sB[(bK + 1u) * 36u + bN1] = fma(half((u >> 4u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 2u) * 36u + bN1] = fma(half((u >> 8u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 3u) * 36u + bN1] = fma(half((u >> 12u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 4u) * 36u + bN1] = fma(half((u >> 16u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 5u) * 36u + bN1] = fma(half((u >> 20u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 6u) * 36u + bN1] = fma(half((u >> 24u) & 15u), sc, bias);
                    smem.ab.sB[(bK + 7u) * 36u + bN1] = fma(half(u >> 28u), sc, bias);
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK + c) * 36u + bN1] = half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 mA0, mA1, mB0, mB1;
                    simdgroup_load(mA0, smem.ab.sA + 0u * 36u + kk, 36);
                    simdgroup_load(mA1, smem.ab.sA + 8u * 36u + kk, 36);
                    simdgroup_load(mB0, smem.ab.sB + kk * 36u + sgCol, 36);
                    simdgroup_load(mB1, smem.ab.sB + kk * 36u + sgCol + 8u, 36);
                    simdgroup_multiply_accumulate(acc[0][0], mA0, mB0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], mA0, mB1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][0], mA1, mB0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], mA1, mB1, acc[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(acc[0][0], smem.sOut + 0u * 32u + sgCol, 32);
            simdgroup_store(acc[0][1], smem.sOut + 0u * 32u + sgCol + 8u, 32);
            simdgroup_store(acc[1][0], smem.sOut + 8u * 32u + sgCol, 32);
            simdgroup_store(acc[1][1], smem.sOut + 8u * 32u + sgCol + 8u, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 16u) {
                uint r = row0 + tid;
                if (r < M) {
                    uint limit = min(32u, V - col0);
                    float bestV = -INFINITY;
                    uint bestI = 0xFFFFFFFFu;
                    uint base = tid * 32u;
                    for (uint c = 0u; c < limit; ++c) {
                        float v = smem.sOut[base + c];
                        uint id = col0 + c;
                        if (v > bestV || (v == bestV && id < bestI)) {
                            bestV = v;
                            bestI = id;
                        }
                    }
                    uint outIdx = r * numNTiles + tgid.x;
                    partialVals[outIdx] = bestV;
                    partialIds[outIdx] = bestI;
                }
            }
        }

        // High-occupancy 3.5KB-smem tiled batched Q8 lm_head argmax (BM=16, BN=32, BK=32, 64 threads).
        kernel void adaptive_lm_head_argmax_q8_tiled(
            device const half *A [[buffer(0)]],
            device const char *Q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device float *partialVals [[buffer(3)]],
            device uint *partialIds [[buffer(4)]],
            constant uint4 &spec [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint simd_id [[simdgroup_index_in_threadgroup]])
        {
            uint M = spec.x, V = spec.y, K = spec.z, groupSize = spec.w;
            uint row0 = tgid.y * 16u, col0 = tgid.x * 32u;
            uint numNTiles = (V + 31u) >> 5u;
            uint shift = ctz(groupSize >> 3u);
            uint k8 = K >> 3u;
            uint groups = k8 >> shift;

            threadgroup union {
                struct {
                    half sA[16 * 36];
                    half sB[32 * 36];
                } ab;
                float sOut[16 * 32];
            } smem;

            simdgroup_float8x8 acc[2][2];
            acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            uint sgCol = simd_id * 16u;

            uint aRow = tid >> 2u, aCol = (tid & 3u) << 3u;
            uint gRow = row0 + aRow;
            bool aValid = gRow < M;
            uint bN0 = tid >> 2u, bK = (tid & 3u) << 3u, bN1 = bN0 + 16u;
            uint gN0 = col0 + bN0, gN1 = col0 + bN1;
            bool bValid0 = gN0 < V, bValid1 = gN1 < V;

            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                if (aValid) {
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol) = *(device const half4 *)(A + gRow * K + k0 + aCol);
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol + 4u) = *(device const half4 *)(A + gRow * K + k0 + aCol + 4u);
                } else {
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol) = half4(0.0h);
                    *(threadgroup half4 *)(smem.ab.sA + aRow * 36u + aCol + 4u) = half4(0.0h);
                }
                uint blk = (k0 + bK) >> 3u, gIdx = blk >> shift;
                if (bValid0) {
                    device const char4 *qp = (device const char4 *)(Q + gN0 * K + k0 + bK);
                    char4 q0 = qp[0], q1 = qp[1];
                    half sc = half(scales[gN0 * groups + gIdx]);
                    smem.ab.sB[(bK + 0u) * 36u + bN0] = half(q0.x) * sc;
                    smem.ab.sB[(bK + 1u) * 36u + bN0] = half(q0.y) * sc;
                    smem.ab.sB[(bK + 2u) * 36u + bN0] = half(q0.z) * sc;
                    smem.ab.sB[(bK + 3u) * 36u + bN0] = half(q0.w) * sc;
                    smem.ab.sB[(bK + 4u) * 36u + bN0] = half(q1.x) * sc;
                    smem.ab.sB[(bK + 5u) * 36u + bN0] = half(q1.y) * sc;
                    smem.ab.sB[(bK + 6u) * 36u + bN0] = half(q1.z) * sc;
                    smem.ab.sB[(bK + 7u) * 36u + bN0] = half(q1.w) * sc;
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK + c) * 36u + bN0] = half(0.0h);
                }
                if (bValid1) {
                    device const char4 *qp = (device const char4 *)(Q + gN1 * K + k0 + bK);
                    char4 q0 = qp[0], q1 = qp[1];
                    half sc = half(scales[gN1 * groups + gIdx]);
                    smem.ab.sB[(bK + 0u) * 36u + bN1] = half(q0.x) * sc;
                    smem.ab.sB[(bK + 1u) * 36u + bN1] = half(q0.y) * sc;
                    smem.ab.sB[(bK + 2u) * 36u + bN1] = half(q0.z) * sc;
                    smem.ab.sB[(bK + 3u) * 36u + bN1] = half(q0.w) * sc;
                    smem.ab.sB[(bK + 4u) * 36u + bN1] = half(q1.x) * sc;
                    smem.ab.sB[(bK + 5u) * 36u + bN1] = half(q1.y) * sc;
                    smem.ab.sB[(bK + 6u) * 36u + bN1] = half(q1.z) * sc;
                    smem.ab.sB[(bK + 7u) * 36u + bN1] = half(q1.w) * sc;
                } else {
                    for (uint c = 0u; c < 8u; ++c) smem.ab.sB[(bK + c) * 36u + bN1] = half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 mA0, mA1, mB0, mB1;
                    simdgroup_load(mA0, smem.ab.sA + 0u * 36u + kk, 36);
                    simdgroup_load(mA1, smem.ab.sA + 8u * 36u + kk, 36);
                    simdgroup_load(mB0, smem.ab.sB + kk * 36u + sgCol, 36);
                    simdgroup_load(mB1, smem.ab.sB + kk * 36u + sgCol + 8u, 36);
                    simdgroup_multiply_accumulate(acc[0][0], mA0, mB0, acc[0][0]);
                    simdgroup_multiply_accumulate(acc[0][1], mA0, mB1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][0], mA1, mB0, acc[1][0]);
                    simdgroup_multiply_accumulate(acc[1][1], mA1, mB1, acc[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(acc[0][0], smem.sOut + 0u * 32u + sgCol, 32);
            simdgroup_store(acc[0][1], smem.sOut + 0u * 32u + sgCol + 8u, 32);
            simdgroup_store(acc[1][0], smem.sOut + 8u * 32u + sgCol, 32);
            simdgroup_store(acc[1][1], smem.sOut + 8u * 32u + sgCol + 8u, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 16u) {
                uint r = row0 + tid;
                if (r < M) {
                    uint limit = min(32u, V - col0);
                    float bestV = -INFINITY;
                    uint bestI = 0xFFFFFFFFu;
                    uint base = tid * 32u;
                    for (uint c = 0u; c < limit; ++c) {
                        float v = smem.sOut[base + c];
                        uint id = col0 + c;
                        if (v > bestV || (v == bestV && id < bestI)) {
                            bestV = v;
                            bestI = id;
                        }
                    }
                    uint outIdx = r * numNTiles + tgid.x;
                    partialVals[outIdx] = bestV;
                    partialIds[outIdx] = bestI;
                }
            }
        }

        // High-bandwidth NR=2 char4x2 Q8 lm_head argmax (supports multi-row batch).
        kernel void adaptive_lm_head_argmax_q8_nr2(
            device const half *x [[buffer(0)]],
            device const char *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device float *partialVals [[buffer(3)]],
            device uint *partialIds [[buffer(4)]],
            constant uint4 &spec [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]])
        {
            threadgroup float tgVals[4];
            threadgroup uint tgIds[4];
            uint K = spec.x, V = spec.y, groupSize = spec.z;
            uint sg = spec.w & 0xFFu;
            uint numGroups = spec.w >> 8u;
            uint row = tgid.y;
            uint tok0 = (tgid.x * sg + simd_id) * 2u;
            float bestLocalV = -INFINITY;
            uint bestLocalI = 0xFFFFFFFFu;
            if (tok0 < V) {
                uint groups = (K - 1u) / groupSize + 1u;
                uint shift = ctz(groupSize >> 3u);
                uint total8 = K >> 3u;
                device const half4 *x4 = (device const half4 *)(x + row * K);
                device const char4 *qBase = (device const char4 *)q;
                uint r0 = tok0, r1 = min(tok0 + 1u, V - 1u);
                device const char4 *q0 = qBase + r0 * (total8 << 1u);
                device const char4 *q1 = qBase + r1 * (total8 << 1u);
                device const float *s0 = scales + r0 * groups;
                device const float *s1 = scales + r1 * groups;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (uint b = lane; b < total8; b += 32u) {
                    uint i = b << 1u;
                    half4 xl = x4[i], xh = x4[i + 1u];
                    uint g = b >> shift;
                    acc0 = fma(float(dot(xl, half4(q0[i])) + dot(xh, half4(q0[i + 1u]))), s0[g], acc0);
                    acc1 = fma(float(dot(xl, half4(q1[i])) + dot(xh, half4(q1[i + 1u]))), s1[g], acc1);
                }
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                bestLocalV = acc0;
                bestLocalI = tok0;
                if (tok0 + 1u < V && acc1 > bestLocalV) {
                    bestLocalV = acc1;
                    bestLocalI = tok0 + 1u;
                }
            }
            if (lane == 0u) {
                tgVals[simd_id] = bestLocalV;
                tgIds[simd_id] = bestLocalI;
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
                uint outIdx = row * numGroups + tgid.x;
                partialVals[outIdx] = bestV;
                partialIds[outIdx] = bestI;
            }
        }

        kernel void adaptive_lm_head_argmax_q4(
            device const half *x [[buffer(0)]],
            device const uchar *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device float *partialVals [[buffer(3)]],
            device uint *partialIds [[buffer(4)]],
            constant uint4 &spec [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            threadgroup float tgVals[4];
            threadgroup uint tgIds[4];
            uint K = spec.x, V = spec.y, groupSize = spec.z;
            uint sg = spec.w & 0xFFu;
            uint numGroups = spec.w >> 8u;
            uint row = tgid.y;
            uint tok = tgid.x * sg + simd_id;
            float acc = -INFINITY;
            uint tid = 0xFFFFFFFFu;
            if (tok < V) {
                uint groups = (K - 1u) / groupSize + 1u;
                uint xBase = row * K;
                uint wBase = tok * K;
                uint sBase = tok * groups;
                float s = 0.0f;
                if ((K & 7u) == 0u && (groupSize & 7u) == 0u && popcount(groupSize) == 1u) {
                    uint shift = ctz(groupSize >> 3u);
                    uint total8 = K >> 3u;
                    device const half4 *x4 = (device const half4 *)(x + xBase);
                    device const uint *qRow = (device const uint *)(q + (wBase >> 1u));
                    for (uint b = lane; b < total8; b += lanes) {
                        uint u = qRow[b] ^ 0x88888888u;
                        half4 x0 = x4[b << 1u], x1 = x4[(b << 1u) + 1u];
                        half4 sm = x0 + x1;
                        half bias8 = ((sm.x + sm.y) + (sm.z + sm.w)) * 8.0h;
                        half d = dot(x0, half4(half(u & 15u), half((u >> 4u) & 15u), half((u >> 8u) & 15u), half((u >> 12u) & 15u)))
                               + dot(x1, half4(half((u >> 16u) & 15u), half((u >> 20u) & 15u), half((u >> 24u) & 15u), half(u >> 28u)))
                               - bias8;
                        s = fma(float(d), scales[sBase + (b >> shift)], s);
                    }
                } else {
                    for (uint j = lane; j < K; j += lanes) {
                        uint idx = wBase + j;
                        uint nib = (uint(q[idx >> 1u]) >> (4u * (idx & 1u))) & 15u;
                        int val = nib > 7u ? int(nib) - 16 : int(nib);
                        s = fma(float(x[xBase + j]) * float(val), scales[sBase + j / groupSize], s);
                    }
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
                uint outIdx = row * numGroups + tgid.x;
                partialVals[outIdx] = bestV;
                partialIds[outIdx] = bestI;
            }
        }

        kernel void adaptive_lm_head_argmax_q8(
            device const half *x [[buffer(0)]],
            device const char *q [[buffer(1)]],
            device const float *scales [[buffer(2)]],
            device float *partialVals [[buffer(3)]],
            device uint *partialIds [[buffer(4)]],
            constant uint4 &spec [[buffer(5)]],
            uint2 tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            threadgroup float tgVals[4];
            threadgroup uint tgIds[4];
            uint K = spec.x, V = spec.y, groupSize = spec.z;
            uint sg = spec.w & 0xFFu;
            uint numGroups = spec.w >> 8u;
            uint row = tgid.y;
            uint tok = tgid.x * sg + simd_id;
            float acc = -INFINITY;
            uint tid = 0xFFFFFFFFu;
            if (tok < V) {
                uint groups = (K - 1u) / groupSize + 1u;
                uint xBase = row * K;
                uint wBase = tok * K;
                uint sBase = tok * groups;
                float s = 0.0f;
                if ((K & 3u) == 0u && (groupSize & 3u) == 0u && popcount(groupSize) == 1u) {
                    uint shift = ctz(groupSize >> 2u);
                    uint total4 = K >> 2u;
                    device const half4 *x4 = (device const half4 *)(x + xBase);
                    device const char4 *q4 = (device const char4 *)(q + wBase);
                    for (uint b = lane; b < total4; b += lanes) {
                        s = fma(float(dot(x4[b], half4(q4[b]))), scales[sBase + (b >> shift)], s);
                    }
                } else {
                    for (uint j = lane; j < K; j += lanes) {
                        s = fma(float(x[xBase + j]) * float(q[wBase + j]), scales[sBase + j / groupSize], s);
                    }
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
                uint outIdx = row * numGroups + tgid.x;
                partialVals[outIdx] = bestV;
                partialIds[outIdx] = bestI;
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

        // Autonomous multi-token GPU step reduce: commits winning token into
        // curToken & outTokens[stepIdx], tracks generatedCount, and sets stoppedFlag on EOS.
        kernel void adaptive_argmax_reduce_step(
            device const float *vals [[buffer(0)]],
            device const uint *ids [[buffer(1)]],
            device uint *curToken [[buffer(2)]],
            device uint *outTokens [[buffer(3)]],
            device uint *generatedCount [[buffer(4)]],
            device uint *stoppedFlag [[buffer(5)]],
            constant uint4 &stepParams [[buffer(6)]],
            constant uint4 &stopTokens [[buffer(7)]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            if (stoppedFlag[0] != 0u) return;
            uint count = stepParams.x;
            uint stepIdx = stepParams.y;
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
                curToken[0] = mi;
                outTokens[stepIdx] = mi;
                generatedCount[0] = stepIdx + 1u;
                if (mi == stopTokens.x || mi == stopTokens.y || mi == stopTokens.z || mi == stopTokens.w) {
                    stoppedFlag[0] = 1u;
                }
            }
        }

        // Batched parallel argmax reduction across M rows (used by speculative batch-verify & CompactBatchSession).
        kernel void adaptive_argmax_reduce_batch(
            device const float *vals [[buffer(0)]],
            device const uint *ids [[buffer(1)]],
            device uint *outIds [[buffer(2)]],
            constant uint4 &params [[buffer(3)]],
            uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]],
            uint lanes [[threads_per_simdgroup]])
        {
            uint count = params.x;
            uint base = row * count;
            float bestV = -INFINITY;
            uint bestI = 0xFFFFFFFFu;
            for (uint i = lane; i < count; i += lanes) {
                float v = vals[base + i];
                uint id = ids[base + i];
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
                outIds[row] = mi;
            }
        }
        """
}
