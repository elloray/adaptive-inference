import Foundation

/// Four-tier thermal state matching `ProcessInfo.ThermalState` raw values.
/// Unlike desktop throttling that disables accelerators and falls back to hot
/// CPU execution, mobile thermal steering smoothly migrates sustained work
/// from GPU/parallel routes onto the power-efficient Dual 16-core ANE.
public enum ThermalTier: Int, Codable, Equatable, Comparable, Sendable {
    case nominal = 0
    case fair = 1
    case serious = 2
    case critical = 3

    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }

    public init(rawThermal: Int) {
        switch rawThermal {
        case ...0: self = .nominal
        case 1: self = .fair
        case 2: self = .serious
        default: self = .critical
        }
    }

    public var allowsSpeculation: Bool { self == .nominal }
    public var prefersANE: Bool { self >= .fair }
    public var avoidsSustainedGPU: Bool { self >= .serious }
    public var shedsIdleCaches: Bool { self >= .serious }

    /// Optional inter-token pacing interval (ms) to hold steady state without
    /// hitting `.critical` thermal shutdown on passively cooled devices.
    public var recommendedPacingMS: Double {
        switch self {
        case .nominal, .fair: return 0
        case .serious: return 3.0
        case .critical: return 10.0
        }
    }
}

/// Controls how `Scheduler` responds to power supply changes, thermal escalation,
/// Low Power Mode, and 120Hz ProMotion foreground GPU contention.
public enum AdaptationPolicy: String, Codable, Equatable, Sendable {
    /// Conservative desktop contract: power condition changes revert to baseline,
    /// and `thermal >= 2` blocks non-resident accelerator routes.
    case strictDesktop
    /// Mobile heterogeneous policy for iPhone 18 Pro+ (A20 Pro) and iPadOS 27+:
    /// - Decouples power source (`AC`/`Battery`) from plan invalidation.
    /// - Soft-biases Low Power Mode toward `.energy` / Dual ANE.
    /// - Steers `.serious`/`.critical` thermal load onto ANE instead of hot CPU.
    /// - Diverts inference to Dual ANE under 120Hz UI GPU queue contention.
    case mobileAdaptive

    public static var defaultForCurrentPlatform: AdaptationPolicy {
        #if os(iOS)
        return .mobileAdaptive
        #else
        return .strictDesktop
        #endif
    }
}

extension Route {
    /// True when the route's primary compute stages run on the Neural Engine.
    var targetsANE: Bool {
        let active = stages.dropFirst().isEmpty ? stages : Array(stages.dropFirst())
        return active.contains { stage in
            switch stage.backend {
            case .coreMLNeuralEngine, .coreAI(.ane), .coreML(.ane): return true
            default: return false
            }
        } && !usesHeavyGPU
    }

    /// True when any stage invokes Metal or GPU-preferred Core AI / Core ML.
    var usesHeavyGPU: Bool {
        let all = stages + (decodeStages ?? [])
        return all.contains { stage in
            stage.backends.contains { backend in
                switch backend {
                case .metal, .coreAI(.gpu), .coreML(.gpu): return true
                default: return false
                }
            }
        }
    }

    /// True when a stage runs two backends concurrently (higher instantaneous power).
    var isParallelSplit: Bool {
        let all = stages + (decodeStages ?? [])
        return all.contains { $0.parallelBackend != nil }
    }
}
