import CoreAI
import CoreML
import Darwin
import Foundation
import Metal
import Synchronization
#if os(macOS)
import IOKit.ps
import notify
#elseif os(iOS)
import UIKit
import os
#endif

private func sysctlString(_ key: String) -> String {
    var length = 0
    guard sysctlbyname(key, nil, &length, nil, 0) == 0, length > 0 else { return "unknown" }
    var data = [UInt8](repeating: 0, count: length)
    guard sysctlbyname(key, &data, &length, nil, 0) == 0 else { return "unknown" }
    return String(decoding: data.prefix(while: { $0 != 0 }), as: UTF8.self)
}

private func flag(_ name: String) -> Int32 {
    var value: Int32 = -1
    var size = MemoryLayout.size(ofValue: value)
    return sysctlbyname(name, &value, &size, nil, 0) == 0 ? value : -1
}

#if os(macOS)
func supply() -> String {
    guard let snapshot = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
        let value = IOPSGetProvidingPowerSourceType(snapshot)?.takeUnretainedValue()
    else { return "unknown" }
    return value as String
}

/// IOKit posts a Darwin notification when the power source changes. The
/// status query itself can cost more than a short model call. Check the
/// token on every admission, refreshing periodically even on a quiet token.
/// Memory, thermal pressure and low-power mode are always read directly.
private final class SupplyMonitor: Sendable {
    static let shared = SupplyMonitor()
    private let token: Int32?
    private let snapshot = Mutex<SupplySnapshot>(.init())

    private init() {
        var handle: Int32 = -1
        token = notify_register_check(kIOPSNotifyPowerSource, &handle) == NOTIFY_STATUS_OK ? handle : nil
    }
    deinit {
        if let token { notify_cancel(token) }
    }

    func read() -> String {
        guard let token else { return supply() }
        return snapshot.withLock { state in
            var changed: Int32 = 0
            let status = notify_check(token, &changed)
            return state.read(at: .now, refresh: status != NOTIFY_STATUS_OK || changed != 0, query: supply)
        }
    }
}
#elseif os(iOS)
/// Cached UIDevice battery state updated via notifications so admission checks
/// never hop synchronously to the MainActor on the inference hot path.
private final class SupplyMonitor: @unchecked Sendable {
    static let shared = SupplyMonitor()
    private let lock = Mutex<String>("unknown")
    private var observer: NSObjectProtocol?

    private init() {
        if Thread.isMainThread {
            MainActor.assumeIsolated {
                let device = UIDevice.current
                device.isBatteryMonitoringEnabled = true
                self.update(device.batteryState)
                self.observer = NotificationCenter.default.addObserver(
                    forName: UIDevice.batteryStateDidChangeNotification, object: nil, queue: .main
                ) { [weak self] _ in
                    MainActor.assumeIsolated {
                        self?.update(UIDevice.current.batteryState)
                    }
                }
            }
        } else {
            Task { @MainActor [weak self] in
                guard let self else { return }
                let device = UIDevice.current
                device.isBatteryMonitoringEnabled = true
                self.update(device.batteryState)
                self.observer = NotificationCenter.default.addObserver(
                    forName: UIDevice.batteryStateDidChangeNotification, object: nil, queue: .main
                ) { [weak self] _ in
                    MainActor.assumeIsolated {
                        self?.update(UIDevice.current.batteryState)
                    }
                }
            }
        }
    }

    private func update(_ state: UIDevice.BatteryState) {
        let value: String
        switch state {
        case .charging, .full: value = "AC Power"
        case .unplugged: value = "Battery Power"
        case .unknown: value = "unknown"
        @unknown default: value = "unknown"
        }
        lock.withLock { $0 = value }
    }

    func read() -> String { lock.withLock { $0 } }
}

func supply() -> String { SupplyMonitor.shared.read() }

/// Kernel memory pressure monitored via DispatchSource on iOS/iPadOS where
/// sysctl kern.memorystatus_vm_pressure_level can be sandbox-restricted.
private final class MemoryPressureMonitor: @unchecked Sendable {
    static let shared = MemoryPressureMonitor()
    private let level = Mutex<Int>(1)
    private let source: any DispatchSourceMemoryPressure
    private let queue = DispatchQueue(label: "adaptive.memory.pressure", qos: .utility)

    private init() {
        source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.normal, .warning, .critical], queue: queue)
        source.setEventHandler { [weak self] in
            guard let self else { return }
            let mask = self.source.data
            let value: Int
            if mask.contains(.critical) {
                value = 4
            } else if mask.contains(.warning) {
                value = 2
            } else {
                value = 1
            }
            self.level.withLock { $0 = value }
        }
        source.resume()
    }

    func current() -> Int { level.withLock { $0 } }
}
#else
func supply() -> String { "unknown" }
private final class SupplyMonitor: Sendable {
    static let shared = SupplyMonitor()
    func read() -> String { "unknown" }
}
#endif

struct SupplySnapshot {
    private var reading: (ContinuousClock.Instant, String)?
    mutating func read(at time: ContinuousClock.Instant, refresh: Bool, query: () -> String) -> String {
        if !refresh, let (deadline, value) = reading, time < deadline { return value }
        let value = query()
        reading = value == "unknown" ? nil : (time + .seconds(1), value)
        return value
    }
}

/// Static hardware identity excluding transient power supply and low-power mode.
/// Used by mobile adaptive policies so plans and qualification survive charger
/// plug/unplug and Low Power Mode toggles.
public struct StaticHardwareIdentity: Codable, Equatable, Hashable, Sendable {
    public let chip: String
    public let architecture: String
    public let memory: UInt64
    public let cpuFeatures: [String]
    public let cores: Int
    public let metal: String?
    public let metalWorkingSet: UInt64?
    public let maxBuffer: Int?
    public let neuralEngines: Int
    public let systemBuild: String
    public let runtimeVersion: String
}

/// Apple Silicon microarchitecture and mobile target capabilities.
/// Designed specifically around iPhone 18 Pro+ (A20 Pro: 12GB WMCM, 7-core GPU
/// with per-core Neural Accelerators, Dual 16-core ANE, Metal 4 / MPP) and
/// modern M-series iPad / Mac hardware on OS 27+.
public struct SiliconCapabilities: Codable, Equatable, Sendable {
    public enum GPUGeneration: String, Codable, Equatable, Sendable {
        case apple11, apple10, apple9, apple8, legacy, none
    }

    public enum ANETier: String, Codable, Equatable, Sendable {
        case none
        case single16Core
        case dual32Core
    }

    public enum DeviceClass: String, Codable, Equatable, Sendable {
        case iPhone18ProPlus
        case iPadProM5Plus
        case iPadMSeries
        case macAppleSilicon
        case unsupportedMobile
    }

    public struct MemoryBudgets: Codable, Equatable, Sendable {
        public let stateBudgetBytes: Int
        public let regionCacheBytes: Int
        public let regionCacheCapacity: Int
        public let chunkMemoryBytes: Int
        public let commandBatchBytes: Int
        public let uiHeadroomFraction: Double
    }

    public let gpuGeneration: GPUGeneration
    public let hasMetal4: Bool
    public let hasGPUNeuralAccelerators: Bool
    public let aneTier: ANETier
    public let deviceClass: DeviceClass
    public let physicalMemoryBytes: UInt64
    public let estimatedBandwidthGBs: Double
    public let supportsVirtualSwap: Bool

    /// Enforces iPhone 18 Pro+ on iPhone while admitting modern iPads and Macs.
    public var isSupportedTarget: Bool { deviceClass != .unsupportedMobile }

    public static func current(
        profile: HardwareProfile = .current(), device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()
    ) -> Self {
        let gpuGeneration: GPUGeneration
        let hasMetal4: Bool
        let hasGPUNA: Bool
        if let device {
            if device.supportsFamily(.apple11) {
                gpuGeneration = .apple11
            } else if device.supportsFamily(.apple10) {
                gpuGeneration = .apple10
            } else if device.supportsFamily(.apple9) {
                gpuGeneration = .apple9
            } else if device.supportsFamily(.apple8) {
                gpuGeneration = .apple8
            } else {
                gpuGeneration = .legacy
            }
            hasMetal4 = device.supportsFamily(.metal4)
            // Apple10 (A19/M5) introduced per-core GPU Neural Accelerators;
            // Apple11 (A20 Pro on iPhone 18 Pro+) advances them further.
            hasGPUNA = device.supportsFamily(.apple10)
        } else {
            gpuGeneration = .none
            hasMetal4 = false
            hasGPUNA = false
        }
        return detect(
            profile: profile, gpuGeneration: gpuGeneration, hasMetal4: hasMetal4,
            hasGPUNeuralAccelerators: hasGPUNA)
    }

    /// Pure classifier for deterministic testing across simulated iPhone 18 Pro+,
    /// M4/M5 iPad Pro, and Apple Silicon Mac profiles.
    public static func detect(
        profile: HardwareProfile, gpuGeneration: GPUGeneration, hasMetal4: Bool,
        hasGPUNeuralAccelerators: Bool
    ) -> Self {
        let machine = profile.architecture
        let chipLower = (profile.chip + " " + (profile.metal ?? "")).lowercased()
        let isIPhone = machine.hasPrefix("iPhone")
        let isIPad = machine.hasPrefix("iPad")
        let isA20Pro = chipLower.contains("a20 pro") || (isIPhone && gpuGeneration == .apple11)
        let isUltra = chipLower.contains("ultra")
        let aneTier: ANETier
        if profile.neuralEngines <= 0 {
            aneTier = .none
        } else if profile.neuralEngines >= 2 || isA20Pro || isUltra {
            aneTier = .dual32Core
        } else {
            aneTier = .single16Core
        }

        let deviceClass: DeviceClass
        let bandwidth: Double
        let swap: Bool
        if isIPhone {
            // iPhone 18 Pro+ requirement: A20 Pro / Apple11+, >= 12 GB RAM, Metal 4 + GPU NA.
            let meets18Pro = (gpuGeneration == .apple11 || isA20Pro)
                && profile.memory >= (11 << 30)
                && hasMetal4 && hasGPUNeuralAccelerators
            deviceClass = meets18Pro ? .iPhone18ProPlus : .unsupportedMobile
            bandwidth = meets18Pro ? 115.0 : 60.0
            swap = false
        } else if isIPad {
            let isM5Plus = chipLower.contains("m5") || chipLower.contains("m6")
                || gpuGeneration == .apple10 || gpuGeneration == .apple11
            let isMSeries = isM5Plus || chipLower.contains("m1") || chipLower.contains("m2")
                || chipLower.contains("m3") || chipLower.contains("m4") || profile.memory >= (8 << 30)
            deviceClass = isM5Plus ? .iPadProM5Plus : (isMSeries ? .iPadMSeries : .unsupportedMobile)
            bandwidth = isM5Plus ? 150.0 : 120.0
            swap = isMSeries
        } else {
            deviceClass = .macAppleSilicon
            if chipLower.contains("ultra") {
                bandwidth = 800.0
            } else if chipLower.contains("max") {
                bandwidth = 400.0
            } else if chipLower.contains("pro") {
                bandwidth = 273.0
            } else if gpuGeneration == .apple10 || gpuGeneration == .apple11 {
                bandwidth = 153.0
            } else {
                bandwidth = 120.0
            }
            swap = true
        }

        return Self(
            gpuGeneration: gpuGeneration, hasMetal4: hasMetal4,
            hasGPUNeuralAccelerators: hasGPUNeuralAccelerators, aneTier: aneTier,
            deviceClass: deviceClass, physicalMemoryBytes: profile.memory,
            estimatedBandwidthGBs: bandwidth, supportsVirtualSwap: swap)
    }

    /// Computes dynamic memory budgets scaled to live process headroom instead
    /// of hardcoded 16GB macOS constants.
    public func recommendedBudgets(availableBytes: Int) -> MemoryBudgets {
        let clamped = max(64 << 20, availableBytes)
        let headroom: Double
        let cacheCap: Int
        let cacheSlots: Int
        let chunkCap: Int
        let batchCap: Int
        switch deviceClass {
        case .iPhone18ProPlus:
            // 12GB WMCM iPhone 18 Pro+: reserve 28% for UI + CoreML/ANE driver scratch.
            headroom = 0.28
            cacheCap = min(192 << 20, clamped / 6)
            cacheSlots = 12
            chunkCap = min(48 << 20, clamped / 16)
            batchCap = min(12 << 20, clamped / 32)
        case .iPadProM5Plus, .iPadMSeries:
            headroom = 0.25
            cacheCap = min(256 << 20, clamped / 5)
            cacheSlots = 16
            chunkCap = min(64 << 20, clamped / 12)
            batchCap = min(16 << 20, clamped / 24)
        case .macAppleSilicon:
            headroom = 0.20
            cacheCap = min(256 << 20, max(192 << 20, clamped / 8))
            cacheSlots = 16
            chunkCap = 64 << 20
            batchCap = 16 << 20
        case .unsupportedMobile:
            headroom = 0.40
            cacheCap = min(64 << 20, clamped / 8)
            cacheSlots = 6
            chunkCap = min(24 << 20, clamped / 16)
            batchCap = min(8 << 20, clamped / 32)
        }
        let usable = Int(Double(clamped) * (1.0 - headroom))
        return MemoryBudgets(
            stateBudgetBytes: max(32 << 20, usable / 2),
            regionCacheBytes: max(16 << 20, cacheCap),
            regionCacheCapacity: cacheSlots,
            chunkMemoryBytes: max(8 << 20, chunkCap),
            commandBatchBytes: max(4 << 20, batchCap),
            uiHeadroomFraction: headroom)
    }
}

/// Static capabilities are cacheable. No device, host or user identifiers.
public struct HardwareProfile: Codable, Equatable, Sendable {
    public let chip: String
    public let architecture: String
    public let memory: UInt64
    public let cpuFeatures: [String]
    public let cores: Int
    public let metal: String?
    public let metalWorkingSet: UInt64?
    public let maxBuffer: Int?
    public let neuralEngines: Int
    public let systemBuild, runtimeVersion, powerSource: String
    public let lowPower: Bool

    public var staticIdentity: StaticHardwareIdentity {
        StaticHardwareIdentity(
            chip: chip, architecture: architecture, memory: memory, cpuFeatures: cpuFeatures,
            cores: cores, metal: metal, metalWorkingSet: metalWorkingSet, maxBuffer: maxBuffer,
            neuralEngines: neuralEngines, systemBuild: systemBuild, runtimeVersion: runtimeVersion)
    }

    public func matchesStaticHardware(_ other: HardwareProfile) -> Bool {
        staticIdentity == other.staticIdentity
    }

    public static func current() -> Self {
        let device = MTLCreateSystemDefaultDevice()
        let engines = MLComputeDevice.allComputeDevices.reduce(0) { count, d in
            if case .neuralEngine = d { return count + 1 }
            return count
        }
        let info = ProcessInfo.processInfo
        let features = ["neon", "arm.FEAT_FP16", "arm.FEAT_BF16", "arm.FEAT_DotProd", "arm.FEAT_I8MM"]
        let framework = Bundle(identifier: "com.apple.CoreAI")?.infoDictionary?["CFBundleVersion"] as? String
        let rawChip = sysctlString("machdep.cpu.brand_string")
        let machine = sysctlString("hw.machine")
        let resolvedChip: String
        if rawChip != "unknown" && !rawChip.isEmpty {
            resolvedChip = rawChip
        } else if let gpu = device?.name, !gpu.isEmpty {
            resolvedChip = gpu.replacingOccurrences(of: " GPU", with: "")
        } else {
            resolvedChip = machine
        }
        return Self(
            chip: resolvedChip, architecture: machine,
            memory: info.physicalMemory, cpuFeatures: features.filter { flag("hw.optional." + $0) == 1 },
            cores: info.processorCount, metal: device?.name,
            metalWorkingSet: device?.recommendedMaxWorkingSetSize,
            maxBuffer: device?.maxBufferLength, neuralEngines: engines,
            systemBuild: sysctlString("kern.osversion"),
            runtimeVersion: framework ?? info.operatingSystemVersionString, powerSource: supply(),
            lowPower: info.isLowPowerModeEnabled)
    }
}

/// Read at the point of admission. Never persist free memory as part of the hardware identity.
public struct Resources: Codable, Sendable {
    public let available: Int
    public let pressure: Int
    public let thermal: Int
    public let load: Double
    public let lowPower: Bool
    public let powerSource: String
    /// Recent GPU queue-wait overhead (ms) from MTLCommandBuffer telemetry.
    /// High values indicate foreground 120Hz ProMotion / camera / game contention.
    public let gpuQueueWaitMS: Double?

    public init(
        available: Int, pressure: Int = 1, thermal: Int = 0, load: Double = 0,
        lowPower: Bool = false, powerSource: String = "AC Power",
        gpuQueueWaitMS: Double? = nil
    ) {
        self.available = available
        self.pressure = pressure
        self.thermal = thermal
        self.load = load
        self.lowPower = lowPower
        self.powerSource = powerSource
        self.gpuQueueWaitMS = gpuQueueWaitMS
    }

    public static func current() -> Self {
        var average = 0.0
        #if os(macOS)
        getloadavg(&average, 1)
        let pressure = Int(flag("kern.memorystatus_vm_pressure_level"))
        #elseif os(iOS)
        let pressure = MemoryPressureMonitor.shared.current()
        average = processCPUUtilization()
        #else
        let pressure = 1
        #endif
        let info = ProcessInfo.processInfo
        return Self(
            available: availableMemory(),
            pressure: pressure,
            thermal: info.thermalState.rawValue, load: average,
            lowPower: info.isLowPowerModeEnabled, powerSource: SupplyMonitor.shared.read(),
            gpuQueueWaitMS: GPUContentionMonitor.shared.currentQueueWaitMS())
    }
}

#if os(iOS)
private func availableMemory() -> Int {
    let bytes = os_proc_available_memory()
    return bytes > UInt(Int.max) ? Int.max : Int(bytes)
}

/// Computes instantaneous process CPU load (`ΔcpuSeconds / ΔwallSeconds`)
/// matching the scale of macOS `getloadavg` (`[0, cores]`) instead of reporting
/// monotonically growing cumulative CPU time since launch.
private final class ProcessLoadMonitor: Sendable {
    static let shared = ProcessLoadMonitor()

    private struct Sample: Sendable {
        let wall: ContinuousClock.Instant
        let cpuSeconds: Double
        let lastLoad: Double
    }

    private let state = Mutex<Sample?>(nil)

    private static func cumulativeCPUSeconds() -> Double? {
        var info = task_thread_times_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_thread_times_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_THREAD_TIMES_INFO), $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return nil }
        return Double(info.user_time.seconds + info.system_time.seconds)
            + Double(info.user_time.microseconds + info.system_time.microseconds) / 1_000_000.0
    }

    func sample() -> Double {
        guard let cpu = Self.cumulativeCPUSeconds() else { return 0 }
        let now = ContinuousClock.now
        return state.withLock { slot in
            guard let prev = slot else {
                slot = Sample(wall: now, cpuSeconds: cpu, lastLoad: 0)
                return 0
            }
            let elapsed = milliseconds(now - prev.wall) / 1000.0
            guard elapsed >= 0.05 else { return prev.lastLoad }
            let deltaCPU = max(0, cpu - prev.cpuSeconds)
            let load = deltaCPU / elapsed
            slot = Sample(wall: now, cpuSeconds: cpu, lastLoad: load)
            return load
        }
    }
}

private func processCPUUtilization() -> Double {
    ProcessLoadMonitor.shared.sample()
}
#else
// macOS has no per-process available-memory API. Treat reclaimable pages as
// an estimate, alongside the kernel pressure signal and a caller budget.
private func availableMemory() -> Int {
    var stats = vm_statistics64()
    let capacity = MemoryLayout.size(ofValue: stats) / MemoryLayout<integer_t>.size
    var count = mach_msg_type_number_t(capacity)
    let host = mach_host_self()
    defer { mach_port_deallocate(mach_task_self_, host) }
    let status = withUnsafeMutablePointer(to: &stats) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: capacity) {
            host_statistics64(host, HOST_VM_INFO64, $0, &count)
        }
    }
    guard status == KERN_SUCCESS else { return 0 }
    return (Int(stats.free_count) + Int(stats.inactive_count)) * Int(getpagesize())
}
#endif
