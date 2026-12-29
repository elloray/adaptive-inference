import Foundation
import Metal
import Synchronization
#if os(iOS)
import UIKit
#endif

/// Tracks foreground/background app lifecycle, in-flight GPU work, and memory
/// warning handlers. On iOS/iPadOS submitting Metal commands while backgrounded
/// terminates the GPU context; this gate drains in-flight work before suspension
/// and rejects new GPU dispatches until the app returns to the foreground.
///
/// All `appState` and `inFlightGPU` mutations share a single `NSCondition` lock
/// to prevent lost-wakeup races during `waitForGPUDrain`.
public final class ExecutionLifecycle: @unchecked Sendable {
    public enum AppState: String, Codable, Equatable, Sendable {
        case active, inactive, background
    }

    public static let shared = ExecutionLifecycle()

    private let condition = NSCondition()
    private var _appState: AppState = .active
    private var _inFlightGPU: Int = 0

    private struct HandlerState {
        var memoryWarnings: Int = 0
        var handlers: [UUID: @Sendable () -> Void] = [:]
    }
    private let handlerState = Mutex<HandlerState>(.init())
    private var observers = [NSObjectProtocol]()
    private var pressureSource: (any DispatchSourceMemoryPressure)?

    private init() {
        #if os(iOS)
        let center = NotificationCenter.default
        observers.append(
            center.addObserver(forName: UIApplication.didBecomeActiveNotification, object: nil, queue: nil) {
                [weak self] _ in self?.transition(to: .active)
            })
        observers.append(
            center.addObserver(forName: UIApplication.willResignActiveNotification, object: nil, queue: nil) {
                [weak self] _ in self?.transition(to: .inactive)
            })
        observers.append(
            center.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: nil) {
                [weak self] _ in
                guard let self else { return }
                self.transition(to: .background)
                // Drain in-flight GPU work off the main thread using a short iOS
                // background task with atomic once-only termination so expiration
                // and completion can never double-end the same background task ID.
                Task { @MainActor in
                    final class TaskToken: Sendable {
                        let id = Mutex<UIBackgroundTaskIdentifier>(.invalid)
                        func endOnce() {
                            let taken = id.withLock { current -> UIBackgroundTaskIdentifier in
                                let value = current
                                current = .invalid
                                return value
                            }
                            guard taken != .invalid else { return }
                            Task { @MainActor in
                                UIApplication.shared.endBackgroundTask(taken)
                            }
                        }
                    }
                    let token = TaskToken()
                    let started = UIApplication.shared.beginBackgroundTask(
                        withName: "AdaptiveInference.GPUDrain"
                    ) {
                        token.endOnce()
                    }
                    token.id.withLock { $0 = started }
                    DispatchQueue.global(qos: .userInitiated).async {
                        _ = self.waitForGPUDrain(timeout: 2.0)
                        token.endOnce()
                    }
                }
            })
        observers.append(
            center.addObserver(forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: nil) {
                [weak self] _ in self?.notifyMemoryPressure()
            })
        let queue = DispatchQueue(label: "adaptive.lifecycle.memory", qos: .utility)
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: queue)
        source.setEventHandler { [weak self] in self?.notifyMemoryPressure() }
        source.resume()
        pressureSource = source
        #endif
    }

    public var appState: AppState {
        condition.lock()
        defer { condition.unlock() }
        return _appState
    }

    public var permitsGPUExecution: Bool {
        condition.lock()
        defer { condition.unlock() }
        return _appState != .background
    }

    public var inFlightGPUCount: Int {
        condition.lock()
        defer { condition.unlock() }
        return _inFlightGPU
    }

    public var memoryWarningCount: Int { handlerState.withLock { $0.memoryWarnings } }

    public func transition(to next: AppState) {
        condition.lock()
        _appState = next
        condition.broadcast()
        condition.unlock()
    }

    /// Acquires a GPU submission lease or throws when backgrounded on iOS.
    public func beginGPUWork() throws {
        condition.lock()
        defer { condition.unlock() }
        guard _appState != .background else { throw AdmissionFailure.unavailable }
        _inFlightGPU += 1
    }

    public func endGPUWork() {
        condition.lock()
        _inFlightGPU = max(0, _inFlightGPU - 1)
        if _inFlightGPU == 0 {
            condition.broadcast()
        }
        condition.unlock()
    }

    /// Waits atomically under the same condition lock until `_inFlightGPU == 0`
    /// or `timeout` expires. Guaranteed immune to lost wakeups.
    @discardableResult
    public func waitForGPUDrain(timeout: TimeInterval) -> Bool {
        let deadline = Date().addingTimeInterval(max(0, timeout))
        condition.lock()
        defer { condition.unlock() }
        while _inFlightGPU > 0 {
            if !condition.wait(until: deadline) {
                return _inFlightGPU == 0
            }
        }
        return true
    }

    @discardableResult
    public func registerMemoryWarningHandler(_ handler: @escaping @Sendable () -> Void) -> UUID {
        let id = UUID()
        handlerState.withLock { $0.handlers[id] = handler }
        return id
    }

    public func unregisterMemoryWarningHandler(_ id: UUID) {
        _ = handlerState.withLock { $0.handlers.removeValue(forKey: id) }
    }

    public func notifyMemoryPressure() {
        let callbacks = handlerState.withLock { s -> [@Sendable () -> Void] in
            s.memoryWarnings += 1
            return Array(s.handlers.values)
        }
        for callback in callbacks { callback() }
    }
}

/// RAII token that registers a memory-warning cleanup closure with
/// `ExecutionLifecycle.shared` and unregisters automatically on `deinit`.
final class MemoryWarningToken: @unchecked Sendable {
    private let id: UUID

    init(_ handler: @escaping @Sendable () -> Void) {
        self.id = ExecutionLifecycle.shared.registerMemoryWarningHandler(handler)
    }

    deinit {
        ExecutionLifecycle.shared.unregisterMemoryWarningHandler(id)
    }
}

/// Rolling telemetry for GPU queue contention using public MTLCommandBuffer
/// hardware timestamps (`gpuStartTime - kernelStartTime`). Enables 120Hz
/// ProMotion UI protection by steering inference to the Dual ANE when foreground
/// graphics, camera, or AR rendering contends for the GPU queue.
public final class GPUContentionMonitor: Sendable {
    public struct TimingSample: Codable, Equatable, Sendable {
        public let queueWaitMS: Double
        public let gpuExecMS: Double
        public init(queueWaitMS: Double, gpuExecMS: Double) {
            self.queueWaitMS = max(0, queueWaitMS)
            self.gpuExecMS = max(0, gpuExecMS)
        }
    }

    public static let shared = GPUContentionMonitor()

    private struct State {
        var queueWaits = [Double]()
        var execTimes = [Double]()
        var foregroundRenderingHint = false
        var lastUpdated: ContinuousClock.Instant?
    }

    private let state = Mutex<State>(.init())
    private let windowSize = 12

    public init() {}

    public func record(commandBuffer: any MTLCommandBuffer) {
        let kStart = commandBuffer.kernelStartTime
        let gStart = commandBuffer.gpuStartTime
        let gEnd = commandBuffer.gpuEndTime
        guard gStart > 0, gEnd >= gStart else { return }
        let waitMS = kStart > 0 && gStart >= kStart ? (gStart - kStart) * 1000.0 : 0.0
        let execMS = (gEnd - gStart) * 1000.0
        record(TimingSample(queueWaitMS: waitMS, gpuExecMS: execMS))
    }

    public func record(_ sample: TimingSample) {
        guard sample.queueWaitMS.isFinite, sample.gpuExecMS.isFinite else { return }
        state.withLock { s in
            s.queueWaits.append(sample.queueWaitMS)
            if s.queueWaits.count > windowSize { s.queueWaits.removeFirst() }
            s.execTimes.append(sample.gpuExecMS)
            if s.execTimes.count > windowSize { s.execTimes.removeFirst() }
            s.lastUpdated = .now
        }
    }

    /// Optional hint from the app when high-priority GPU rendering (camera, AR,
    /// ProMotion scrolling, or Metal game view) is active.
    public func setForegroundRenderingHint(_ active: Bool) {
        state.withLock { $0.foregroundRenderingHint = active }
    }

    public func reset() {
        state.withLock { $0 = State() }
    }

    public func currentQueueWaitMS(staleAfter: Duration = .seconds(5)) -> Double? {
        state.withLock { s in
            guard let updated = s.lastUpdated, ContinuousClock.now - updated <= staleAfter,
                !s.queueWaits.isEmpty
            else { return s.foregroundRenderingHint ? 3.0 : nil }
            let med = median(s.queueWaits)
            return s.foregroundRenderingHint ? max(med, 2.0) : med
        }
    }

    public func recentGPUExecMS() -> Double? {
        state.withLock { s in s.execTimes.isEmpty ? nil : median(s.execTimes) }
    }

    /// True when GPU queue wait threatens a 120Hz ProMotion frame budget (8.33 ms).
    public func isContended(frameBudgetMS: Double = 8.33) -> Bool {
        guard let wait = currentQueueWaitMS() else { return false }
        let threshold = max(1.5, frameBudgetMS * 0.30)
        return wait >= threshold
    }

    /// Recommended maximum GPU command-buffer slice duration in milliseconds so
    /// CoreAnimation can preempt cleanly between inference chunks.
    public func recommendedGPUSliceMS(frameBudgetMS: Double = 8.33) -> Double {
        if isContended(frameBudgetMS: frameBudgetMS) {
            return min(3.5, frameBudgetMS * 0.42)
        }
        return min(6.0, frameBudgetMS * 0.72)
    }
}
