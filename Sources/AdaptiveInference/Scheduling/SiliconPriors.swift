import Foundation
import Synchronization

/// Physics-based Roofline and relative power priors for Apple Silicon targets.
/// Explicitly separates A20 Pro (iPhone 18 Pro+: 7-core GPU w/ Neural Accelerators,
/// Dual 16-core = 32-core ANE, 12GB WMCM wide bus) from M4/M5+ iPad and Mac chips.
/// Used for analytical candidate ranking and prior estimation only—never reported
/// as metered energy (`Decision.estimatedMJ`).
public struct SiliconPriors: Codable, Equatable, Sendable {
    public let label: String
    /// Effective FP16 / quantized-GEMM TOPS (10^12 ops/s).
    public let cpuTOPS: Double
    public let gpuTOPS: Double
    public let aneTOPS: Double
    /// Effective sustained unified memory bandwidth (GB/s).
    public let memoryBandwidthGBs: Double
    /// Fixed submission / synchronization overhead (ms).
    public let gpuDispatchMS: Double
    public let aneDispatchMS: Double
    public let crossBackendFenceMS: Double
    /// Relative active chip power (Watts) used for analytical energy ranking when
    /// no hardware power meter (e.g., macmon) is available on iOS/iPadOS.
    public let cpuWatts: Double
    public let gpuWatts: Double
    public let aneWatts: Double

    /// iPhone 18 Pro / 18 Pro Max (Apple A20 Pro, 2nm WMCM, 12GB LPDDR5X,
    /// 7-core GPU with per-core Neural Accelerators, Dual 16-core ANE).
    public static let a20Pro = SiliconPriors(
        label: "Apple A20 Pro (iPhone 18 Pro+)",
        cpuTOPS: 4.5,
        gpuTOPS: 38.0,
        aneTOPS: 70.0,
        memoryBandwidthGBs: 115.0,
        gpuDispatchMS: 0.08,
        aneDispatchMS: 0.16,
        crossBackendFenceMS: 0.06,
        cpuWatts: 4.2,
        gpuWatts: 5.5,
        aneWatts: 1.9)

    /// M5+ iPad Pro (10-core GPU w/ Neural Accelerators, 16-core ANE, 150 GB/s).
    public static let m5IPadPro = SiliconPriors(
        label: "Apple M5+ (iPad Pro)",
        cpuTOPS: 6.5,
        gpuTOPS: 55.0,
        aneTOPS: 45.0,
        memoryBandwidthGBs: 150.0,
        gpuDispatchMS: 0.08,
        aneDispatchMS: 0.18,
        crossBackendFenceMS: 0.06,
        cpuWatts: 6.0,
        gpuWatts: 8.5,
        aneWatts: 2.4)

    /// M4 iPad / Mac baseline (no GPU Neural Accelerators, 16-core ANE, 120 GB/s).
    public static let m4Baseline = SiliconPriors(
        label: "Apple M4",
        cpuTOPS: 6.0,
        gpuTOPS: 18.0,
        aneTOPS: 38.0,
        memoryBandwidthGBs: 120.0,
        gpuDispatchMS: 0.10,
        aneDispatchMS: 0.20,
        crossBackendFenceMS: 0.08,
        cpuWatts: 6.5,
        gpuWatts: 9.0,
        aneWatts: 2.5)

    private static let calibratedStore = Mutex<[SiliconCapabilities.DeviceClass: SiliconPriors]>([:])

    /// Installs real-device benchmarked priors for a hardware tier so analytical
    /// planners (`dpCoarsePlacement`, `ColdCosts`, `StreamCosts`, `HeterogeneousPhaseRouter`)
    /// immediately use measured silicon numbers instead of static defaults.
    public static func installCalibrated(
        _ priors: SiliconPriors, for deviceClass: SiliconCapabilities.DeviceClass = SiliconCapabilities.current().deviceClass
    ) {
        calibratedStore.withLock { $0[deviceClass] = priors }
    }

    public static func calibratedOverride(
        for deviceClass: SiliconCapabilities.DeviceClass = SiliconCapabilities.current().deviceClass
    ) -> SiliconPriors? {
        calibratedStore.withLock { $0[deviceClass] }
    }

    public static func clearCalibratedOverrides() {
        calibratedStore.withLock { $0.removeAll() }
    }

    public static func defaultCalibrationURL() -> URL {
        #if os(iOS)
        let base = URL.applicationSupportDirectory
        #else
        let base = URL.cachesDirectory
        #endif
        return base.appending(path: "AdaptiveInference/calibrated-silicon-priors.json")
    }

    /// Persists calibrated priors to disk (backup-excluded) and activates them immediately.
    public static func saveCalibrated(
        _ priors: SiliconPriors,
        for deviceClass: SiliconCapabilities.DeviceClass = SiliconCapabilities.current().deviceClass,
        to url: URL? = nil
    ) throws {
        installCalibrated(priors, for: deviceClass)
        let target = url ?? defaultCalibrationURL()
        var parent = target.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? parent.setResourceValues(values)
        var snapshot = calibratedStore.withLock { $0 }
        snapshot[deviceClass] = priors
        let encoded = Dictionary(uniqueKeysWithValues: snapshot.map { ($0.key.rawValue, $0.value) })
        let data = try JSONEncoder().encode(encoded)
        try data.write(to: target, options: .atomic)
    }

    /// Loads previously persisted on-device calibrated priors into the live registry.
    @discardableResult
    public static func loadCalibrated(from url: URL? = nil) -> Int {
        let target = url ?? defaultCalibrationURL()
        guard let data = try? Data(contentsOf: target),
            let decoded = try? JSONDecoder().decode([String: SiliconPriors].self, from: data)
        else { return 0 }
        var loaded = 0
        calibratedStore.withLock { store in
            for (raw, priors) in decoded {
                if let cls = SiliconCapabilities.DeviceClass(rawValue: raw) {
                    store[cls] = priors
                    loaded += 1
                }
            }
        }
        return loaded
    }

    public static func forCapabilities(_ caps: SiliconCapabilities) -> SiliconPriors {
        if let calibrated = calibratedStore.withLock({ $0[caps.deviceClass] }) {
            return calibrated
        }
        switch caps.deviceClass {
        case .iPhone18ProPlus:
            return .a20Pro
        case .iPadProM5Plus:
            return .m5IPadPro
        case .iPadMSeries:
            return .m4Baseline
        case .macAppleSilicon:
            if caps.hasGPUNeuralAccelerators {
                return SiliconPriors(
                    label: "Apple Silicon Mac (GPU NA)",
                    cpuTOPS: 8.0,
                    gpuTOPS: caps.estimatedBandwidthGBs >= 300 ? 110.0 : 60.0,
                    aneTOPS: caps.aneTier == .dual32Core ? 76.0 : 45.0,
                    memoryBandwidthGBs: caps.estimatedBandwidthGBs,
                    gpuDispatchMS: 0.08, aneDispatchMS: 0.18, crossBackendFenceMS: 0.06,
                    cpuWatts: 8.0, gpuWatts: 14.0, aneWatts: 2.8)
            }
            return SiliconPriors(
                label: "Apple Silicon Mac",
                cpuTOPS: 6.0,
                gpuTOPS: caps.estimatedBandwidthGBs >= 300 ? 40.0 : 18.0,
                aneTOPS: caps.aneTier == .dual32Core ? 76.0 : 38.0,
                memoryBandwidthGBs: caps.estimatedBandwidthGBs,
                gpuDispatchMS: 0.10, aneDispatchMS: 0.20, crossBackendFenceMS: 0.08,
                cpuWatts: 6.5, gpuWatts: 9.0, aneWatts: 2.5)
        case .unsupportedMobile:
            return SiliconPriors(
                label: "Legacy Mobile Fallback",
                cpuTOPS: 2.0, gpuTOPS: 6.0, aneTOPS: 16.0, memoryBandwidthGBs: 60.0,
                gpuDispatchMS: 0.14, aneDispatchMS: 0.25, crossBackendFenceMS: 0.12,
                cpuWatts: 3.5, gpuWatts: 4.5, aneWatts: 1.8)
        }
    }

    /// Relative compute speedup multiplier over host CPU used by analytical `ColdCosts`.
    public func relativeComputeSpeedup(for backend: Backend) -> Double {
        let base = max(0.5, cpuTOPS)
        switch backend {
        case .accelerate, .coreAI(.cpu), .coreML(.cpu):
            return 1.0
        case .metal, .coreAI(.gpu), .coreML(.gpu):
            return max(2.0, min(14.0, gpuTOPS / base))
        case .coreMLNeuralEngine, .coreAI(.ane), .coreML(.ane):
            return max(3.0, min(18.0, aneTOPS / base))
        case .coreAI(.system), .coreML(.system):
            return max(3.0, min(16.0, max(gpuTOPS, aneTOPS) / base))
        }
    }

    /// Roofline stage latency estimate in milliseconds: `max(computeMS, memoryMS) + dispatchMS`.
    public func estimateStageMS(
        backend: Backend, macs: Int, bytesMoved: Int, precision: TensorDType = .float16
    ) -> Double {
        let ops = Double(max(0, macs)) * 2.0 // 1 MAC = 2 FLOPs
        // FP32 halves effective tensor-unit throughput compared to native FP16/quantized paths.
        let precisionScale: Double
        switch precision {
        case .float32: precisionScale = 0.5
        case .float16, .bfloat16: precisionScale = 1.0
        case .int8, .uint8, .fp8E4M3: precisionScale = 1.35
        case .int4, .uint4: precisionScale = 1.5
        }
        let tops: Double
        let dispatchMS: Double
        switch backend {
        case .accelerate, .coreAI(.cpu), .coreML(.cpu):
            tops = cpuTOPS * precisionScale
            dispatchMS = 0.02
        case .metal, .coreAI(.gpu), .coreML(.gpu):
            tops = gpuTOPS * precisionScale
            dispatchMS = gpuDispatchMS
        case .coreMLNeuralEngine, .coreAI(.ane), .coreML(.ane):
            tops = aneTOPS * precisionScale
            dispatchMS = aneDispatchMS
        case .coreAI(.system), .coreML(.system):
            tops = max(gpuTOPS, aneTOPS) * precisionScale
            dispatchMS = min(gpuDispatchMS, aneDispatchMS)
        }
        let computeMS = (ops / (max(0.1, tops) * 1e12)) * 1000.0
        let memoryMS = (Double(max(0, bytesMoved)) / (max(1.0, memoryBandwidthGBs) * 1e9)) * 1000.0
        return max(computeMS, memoryMS) + dispatchMS
    }

    /// Analytical energy proxy in millijoules (`Watts * ms == mJ`) for ranking
    /// mobile `.energy` / `.balanced` routes when no external meter exists.
    public func estimateStageMJ(backend: Backend, ms: Double) -> Double {
        let watts: Double
        switch backend {
        case .accelerate, .coreAI(.cpu), .coreML(.cpu): watts = cpuWatts
        case .metal, .coreAI(.gpu), .coreML(.gpu): watts = gpuWatts
        case .coreMLNeuralEngine, .coreAI(.ane), .coreML(.ane): watts = aneWatts
        case .coreAI(.system), .coreML(.system): watts = (gpuWatts + aneWatts) * 0.5
        }
        return max(0, ms) * watts
    }
}
