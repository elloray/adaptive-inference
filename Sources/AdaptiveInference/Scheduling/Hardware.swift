import CoreAI
import CoreML
import Darwin
import Foundation
import IOKit.ps
import Metal
import Synchronization
import notify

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

struct SupplySnapshot {
    private var reading: (ContinuousClock.Instant, String)?
    mutating func read(at time: ContinuousClock.Instant, refresh: Bool, query: () -> String) -> String {
        if !refresh, let (deadline, value) = reading, time < deadline { return value }
        let value = query()
        reading = value == "unknown" ? nil : (time + .seconds(1), value)
        return value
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

    public static func current() -> Self {
        let device = MTLCreateSystemDefaultDevice()
        let engines = MLComputeDevice.allComputeDevices.reduce(0) { count, d in
            if case .neuralEngine = d { return count + 1 }
            return count
        }
        let info = ProcessInfo.processInfo
        let features = ["neon", "arm.FEAT_FP16", "arm.FEAT_BF16", "arm.FEAT_DotProd", "arm.FEAT_I8MM"]
        let framework = Bundle(identifier: "com.apple.CoreAI")?.infoDictionary?["CFBundleVersion"] as? String
        return Self(
            chip: sysctlString("machdep.cpu.brand_string"), architecture: sysctlString("hw.machine"),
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

    public init(
        available: Int, pressure: Int = 1, thermal: Int = 0, load: Double = 0,
        lowPower: Bool = false, powerSource: String = "AC Power"
    ) {
        self.available = available
        self.pressure = pressure
        self.thermal = thermal
        self.load = load
        self.lowPower = lowPower
        self.powerSource = powerSource
    }

    public static func current() -> Self {
        var average = 0.0
        getloadavg(&average, 1)
        let info = ProcessInfo.processInfo
        return Self(
            available: availableMemory(),
            pressure: Int(flag("kern.memorystatus_vm_pressure_level")),
            thermal: info.thermalState.rawValue, load: average,
            lowPower: info.isLowPowerModeEnabled, powerSource: SupplyMonitor.shared.read())
    }
}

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
