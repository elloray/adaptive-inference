import Foundation
import Synchronization
#if os(iOS)
import BackgroundTasks
#endif

/// Calibration timing presets separating heavy desktop sweeps from fast mobile
/// micro-probes (sub-second verification on iPhone 18 Pro+ / iPadOS 27).
public struct CalibrationPreset: Codable, Equatable, Sendable {
    public let rounds: Int
    public let minimumWindowMS: Double
    public let warmupMS: Double
    public let minimumWarmups: Int

    public static let desktopFull = CalibrationPreset(
        rounds: 3, minimumWindowMS: 2000, warmupMS: 450, minimumWarmups: 12)

    /// Fast on-device verification for interactive mobile apps (~10x shorter than desktop).
    public static let mobileMicroProbe = CalibrationPreset(
        rounds: 3, minimumWindowMS: 150, warmupMS: 80, minimumWarmups: 3)

    /// Deeper calibration scheduled overnight on external power via `BGProcessingTask`.
    public static let overnightCharging = CalibrationPreset(
        rounds: 3, minimumWindowMS: 800, warmupMS: 250, minimumWarmups: 6)

    public static var defaultForCurrentPlatform: CalibrationPreset {
        #if os(iOS)
        return .mobileMicroProbe
        #else
        return .desktopFull
        #endif
    }
}

/// Registry of shipped, pre-calibrated device-class plans (e.g. A20 Pro / iPhone 18 Pro+,
/// M5 iPad Pro) so apps launch with 0 ms cold calibration delay.
public final class PrebakedPlanRegistry: Sendable {
    public static let shared = PrebakedPlanRegistry()

    private struct Key: Hashable {
        let model: String
        let revision: String
        let deviceClass: SiliconCapabilities.DeviceClass
    }

    private let plans = Mutex<[Key: URL]>([:])

    public init() {}

    public func register(
        model: String, revision: String, deviceClass: SiliconCapabilities.DeviceClass, planURL: URL
    ) {
        plans.withLock { $0[Key(model: model, revision: revision, deviceClass: deviceClass)] = planURL }
    }

    public func lookup(
        model: String, revision: String, capabilities: SiliconCapabilities = .current()
    ) -> URL? {
        plans.withLock { $0[Key(model: model, revision: revision, deviceClass: capabilities.deviceClass)] }
    }

    public func clear() {
        plans.withLock { $0.removeAll() }
    }
}

/// Coordinates idle charging-time calibration and model specialization on iOS 27 /
/// iPadOS 27 via `BGProcessingTask` (`requiresExternalPower = true`), while
/// exposing a portable async runner for testing on macOS.
public final class BackgroundCalibrationCoordinator: Sendable {
    public static let defaultTaskIdentifier = "com.adaptive.inference.background-calibration"

    public struct Job: Sendable {
        public let id: String
        public let requiresExternalPower: Bool
        public let work: @Sendable () async throws -> Void

        public init(
            id: String, requiresExternalPower: Bool = true,
            work: @escaping @Sendable () async throws -> Void
        ) {
            self.id = id
            self.requiresExternalPower = requiresExternalPower
            self.work = work
        }
    }

    public struct RunReport: Equatable, Sendable {
        public let completed: [String]
        public let deferred: [String]
        public let failed: [String: String]
    }

    private let queue = Mutex<[Job]>([])
    public let taskIdentifier: String

    public init(taskIdentifier: String = BackgroundCalibrationCoordinator.defaultTaskIdentifier) {
        self.taskIdentifier = taskIdentifier
    }

    public func enqueue(_ job: Job) {
        queue.withLock { list in
            list.removeAll { $0.id == job.id }
            list.append(job)
        }
    }

    public var pendingCount: Int { queue.withLock { $0.count } }

    /// Runs queued jobs only when thermal state, memory pressure, and (if required)
    /// external power conditions are safe. Any deferred job stays queued.
    public func runPending(
        resources: @Sendable () -> Resources = { .current() }
    ) async -> RunReport {
        let jobs = queue.withLock { list -> [Job] in
            let copy = list
            list.removeAll()
            return copy
        }
        var completed = [String]()
        var deferred = [String]()
        var failed = [String: String]()
        var requeue = [Job]()

        for job in jobs {
            if Task.isCancelled {
                deferred.append(job.id)
                requeue.append(job)
                continue
            }
            let live = resources()
            let thermal = ThermalTier(rawThermal: live.thermal)
            let powerOK = !job.requiresExternalPower || live.powerSource == "AC Power"
            guard live.pressure == 1 && thermal == .nominal && !live.lowPower && powerOK else {
                deferred.append(job.id)
                requeue.append(job)
                continue
            }
            do {
                try await job.work()
                completed.append(job.id)
            } catch is CancellationError {
                deferred.append(job.id)
                requeue.append(job)
            } catch {
                failed[job.id] = String(describing: error)
            }
        }
        if !requeue.isEmpty {
            queue.withLock { list in
                list.insert(contentsOf: requeue, at: 0)
            }
        }
        return RunReport(completed: completed, deferred: deferred, failed: failed)
    }

    #if os(iOS)
    private struct ProcessingTaskBox: @unchecked Sendable {
        let task: BGProcessingTask
    }

    /// Registers the `BGProcessingTask` handler with iOS 27 `BGTaskScheduler`.
    /// Call once during app launch (`application(_:didFinishLaunchingWithOptions:)`).
    @discardableResult
    public func registerWithSystemScheduler() -> Bool {
        BGTaskScheduler.shared.register(forTaskWithIdentifier: taskIdentifier, using: nil) { [weak self] task in
            guard let self, let processing = task as? BGProcessingTask else {
                task.setTaskCompleted(success: false)
                return
            }
            let boxed = ProcessingTaskBox(task: processing)
            let runner = Task {
                let report = await self.runPending()
                boxed.task.setTaskCompleted(success: report.failed.isEmpty)
            }
            processing.expirationHandler = { runner.cancel() }
        }
    }

    /// Submits a charging-only `BGProcessingTaskRequest` to run overnight.
    public func scheduleOnExternalPower(earliestBeginDate: Date? = nil) async throws {
        let request = BGProcessingTaskRequest(identifier: taskIdentifier)
        request.requiresExternalPower = true
        request.requiresNetworkConnectivity = false
        request.earliestBeginDate = earliestBeginDate
        try await BGTaskScheduler.shared.submitTaskRequest(request)
    }
    #endif
}
