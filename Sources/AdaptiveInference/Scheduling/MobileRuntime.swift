import Foundation
import Synchronization

/// Unified mobile application runtime bootstrap coordinating iOS/iPadOS lifecycle
/// gating (`ExecutionLifecycle`), overnight charging calibration
/// (`BackgroundCalibrationCoordinator`), pre-baked plan lookup
/// (`PrebakedPlanRegistry`), and on-device calibrated `SiliconPriors`.
public final class MobileRuntime: Sendable {
    public static let shared = MobileRuntime()

    public struct BootstrapSummary: Equatable, Sendable {
        public let capabilities: SiliconCapabilities
        public let calibratedPriorsLoaded: Int
        public let backgroundTaskRegistered: Bool
        public let prebakedPlansRegistered: Int
    }

    public let lifecycle: ExecutionLifecycle
    public let backgroundCalibration: BackgroundCalibrationCoordinator
    public let prebakedPlans: PrebakedPlanRegistry
    private let bootstrapped = Mutex<Bool>(false)

    public init(
        lifecycle: ExecutionLifecycle = .shared,
        backgroundCalibration: BackgroundCalibrationCoordinator = BackgroundCalibrationCoordinator(),
        prebakedPlans: PrebakedPlanRegistry = .shared
    ) {
        self.lifecycle = lifecycle
        self.backgroundCalibration = backgroundCalibration
        self.prebakedPlans = prebakedPlans
    }

    /// One-call mobile runtime startup for `App.init()` or
    /// `application(_:didFinishLaunchingWithOptions:)`.
    /// - Activates foreground/background Metal gating and memory-warning eviction.
    /// - Loads persisted on-device calibrated `SiliconPriors` if present.
    /// - Registers any shipped pre-baked plans into `PrebakedPlanRegistry`.
    /// - Registers the charging-only iOS 27 `BGProcessingTask` handler.
    @discardableResult
    public func bootstrap(
        prebaked: [(model: String, revision: String, deviceClass: SiliconCapabilities.DeviceClass, url: URL)] = [],
        priorsURL: URL? = nil,
        registerBackgroundTask: Bool = true
    ) -> BootstrapSummary {
        let caps = SiliconCapabilities.current()
        let loadedPriors = SiliconPriors.loadCalibrated(from: priorsURL)
        for item in prebaked {
            prebakedPlans.register(
                model: item.model, revision: item.revision,
                deviceClass: item.deviceClass, planURL: item.url)
        }
        var bgRegistered = false
        let shouldRegister = bootstrapped.withLock { already -> Bool in
            if already { return false }
            already = true
            return true
        }
        if shouldRegister {
            // Touching `lifecycle` ensures its platform observers are initialized.
            _ = lifecycle.appState
            #if os(iOS)
            if registerBackgroundTask {
                bgRegistered = backgroundCalibration.registerWithSystemScheduler()
            }
            #endif
        }
        return BootstrapSummary(
            capabilities: caps,
            calibratedPriorsLoaded: loadedPriors,
            backgroundTaskRegistered: bgRegistered,
            prebakedPlansRegistered: prebaked.count)
    }

    /// Queues an uncalibrated model for overnight charging-only calibration and
    /// automatic plan installation into `PlanDirectory`.
    public func enqueueOvernightCalibration(
        id: String,
        modelURL: URL,
        samples: TuningInputs,
        options: LoadOptions = .init(
            adaptationPolicy: .mobileAdaptive,
            calibrationPreset: .overnightCharging)
    ) {
        let coordinator = backgroundCalibration
        coordinator.enqueue(BackgroundCalibrationCoordinator.Job(
            id: id, requiresExternalPower: true
        ) {
            var calibrationOptions = options
            calibrationOptions.calibrationPreset = .overnightCharging
            let plan = try await Adaptive.calibrate(
                model: modelURL, samples: samples, options: calibrationOptions)
            _ = try calibrationOptions.plans.install(plan)
        })
    }

    #if os(iOS)
    /// Schedules the queued overnight calibration jobs with iOS 27 `BGTaskScheduler`.
    public func scheduleOvernightCalibration(earliestBeginDate: Date? = nil) async throws {
        try await backgroundCalibration.scheduleOnExternalPower(earliestBeginDate: earliestBeginDate)
    }
    #endif
}
