import CoreAI
import Darwin
import Foundation

public enum Specialization: String, Sendable, Codable {
    case systemHit, specialized, reopened, primed, invalidated
}

public enum Recovery: Sendable {
    case disabled
    #if os(macOS)
    case isolated(executable: URL, timeout: TimeInterval)
    #endif
    case invalidateOwnedEntry
    /// Mobile-safe recovery: combines CrashSentinel quarantine protection with
    /// targeted invalidation of owned cache entries (no subprocess spawning).
    case sentinelAndInvalidate(directory: URL)
}

public struct LoadedProgram: Sendable {
    public let program: Program
    public let specialization: Specialization
    public let loadMS: Double
    public let originalFailure: String?
}

/// Origin of an immutable handle. preparationMS is the original preparation
/// duration. waitMS is the cost paid by this caller, including a joined build.
public struct ProgramLoading: Sendable {
    public let reuse: Reuse
    public let source: Specialization
    public let preparationMS, waitMS: Double
    public let originalFailure: String?
}

public struct RecoveryFailure: Error, CustomStringConvertible, Sendable {
    public let original, action, diagnosis: String
    public let elapsedMS: Double
    public var description: String { "\(original), \(action) failed after \(elapsedMS) ms, \(diagnosis)" }
}

public struct ProbeResult: Codable, Sendable {
    public enum Status: String, Codable, Sendable { case passed, timeout, signal, failed }
    public let status: Status
    public let exitCode: Int32
    public let elapsedMS: Double
}

#if os(macOS)
/// Launch a trusted application helper. The executable is supplied by the
/// application, never by the artifact, its metadata or a persisted route.
public enum IsolatedProbe {
    public static func run(
        executable: URL, arguments: [String], timeout: TimeInterval,
        scratch: URL, isolateCache: Bool = true
    ) async throws -> ProbeResult {
        try require(
            timeout.isFinite && timeout > 0 && timeout < 86400 && executable.isFileURL
                && FileManager.default.isExecutableFile(atPath: executable.path),
            "invalid worker configuration")
        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .utility).async {
                continuation.resume(
                    with: Result {
                        try launch(executable, arguments, timeout, scratch, isolateCache)
                    })
            }
        }
    }

    private static func launch(
        _ executable: URL, _ arguments: [String], _ timeout: TimeInterval,
        _ scratch: URL, _ isolateCache: Bool
    ) throws -> ProbeResult {
        let home = scratch.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: home) }
        let child = Process()
        child.executableURL = executable
        child.arguments = arguments
        if isolateCache {
            try FileManager.default.createDirectory(
                at: home.appending(path: "Library/Caches"), withIntermediateDirectories: true)
            var env = ProcessInfo.processInfo.environment
            for name in ["HOME", "CFFIXED_USER_HOME", "TMPDIR", "XDG_CACHE_HOME"] { env[name] = home.path }
            if env["COREAI_JIT_CACHE_DIR"] != nil {
                env["COREAI_JIT_CACHE_DIR"] = home.appending(path: "Library/Caches").path
            }
            child.environment = env
        }
        child.standardInput = FileHandle.nullDevice
        child.standardOutput = FileHandle.nullDevice
        child.standardError = FileHandle.nullDevice
        let finished = DispatchSemaphore(value: 0)
        child.terminationHandler = { _ in finished.signal() }
        let started = ContinuousClock.now
        try child.run()
        let timeout = finished.wait(timeout: .now() + timeout) == .timedOut
        if timeout && child.isRunning {
            child.terminate()
            if finished.wait(timeout: .now() + 1) == .timedOut && child.isRunning {
                kill(child.processIdentifier, SIGKILL)
            }
        }
        child.waitUntilExit()
        let status: ProbeResult.Status =
            timeout
            ? .timeout
            : child.terminationReason == .uncaughtSignal
                ? .signal : child.terminationStatus == 0 ? .passed : .failed
        return ProbeResult(
            status: status, exitCode: child.terminationStatus, elapsedMS: milliseconds(.now - started))
    }
}
#endif

public struct ProgramStore: Sendable {
    private struct Key: Hashable, Sendable {
        let digest: String
        let path: String
        let preference: Preference
        let required: [String]
    }

    private let pool: PreparationPool<Key, LoadedProgram>
    private let evictionToken: MemoryWarningToken
    private let recovery: Recovery
    private let scratch: URL
    private let cache: AIModelCache
    private let sentinel: CrashSentinel?

    /// Default recovery policy: enables CrashSentinel quarantine + targeted cache
    /// invalidation automatically on iOS 27+, while keeping `.disabled` on macOS.
    public static var defaultRecovery: Recovery {
        #if os(iOS)
        return .sentinelAndInvalidate(directory: CrashSentinel.defaultDirectory())
        #else
        return .disabled
        #endif
    }

    public init(
        capacity: Int = 4, parallelism: Int = 1, recovery: Recovery = ProgramStore.defaultRecovery,
        scratch: URL = FileManager.default.temporaryDirectory,
        appGroup: String? = nil
    ) throws {
        let pool = try PreparationPool<Key, LoadedProgram>(capacity: capacity, parallelism: parallelism)
        self.pool = pool
        self.evictionToken = MemoryWarningToken {
            Task(priority: .utility) { _ = await pool.evictUnpinned() }
        }
        self.recovery = recovery
        self.scratch = scratch
        if let appGroup, let shared = AIModelCache(appGroup: appGroup) {
            self.cache = shared
        } else {
            self.cache = AIModelCache.default
        }
        if case .sentinelAndInvalidate(let dir) = recovery {
            self.sentinel = try CrashSentinel(directory: dir)
        } else {
            self.sentinel = nil
        }
    }

    /// Release all unpinned handles in response to an iOS memory warning.
    public func evictUnpinned() async -> Int {
        await pool.evictUnpinned()
    }

    /// The public specialization call returns an AIModel. It does not resolve
    /// any function here. The runtime alone controls how long its cache lasts.
    @discardableResult
    public static func specialize(_ asset: Artifact, preference: Preference) async throws -> Specialization {
        try asset.verify()
        let options = preference.options
        if try AIModelCache.default.model(for: asset.url, options: options) != nil { return .systemHit }
        _ = try await AIModel.specialize(contentsOf: asset.url, options: options)
        return .specialized
    }

    private func key(_ asset: Artifact, _ preference: Preference, _ required: Set<String>) throws -> Key {
        try require(required.isSubset(of: asset.entries), "unknown required entry")
        return Key(
            digest: asset.digest, path: asset.url.standardizedFileURL.path, preference: preference,
            required: required.sorted())
    }

    public func prewarm(
        _ asset: Artifact, preference: Preference,
        required: Set<String> = []
    ) async throws -> Task<LoadedProgram, Error> {
        try await pool.prewarm(key(asset, preference, required)) { try await load(asset, preference, required) }
    }

    public func withProgram<Result: Sendable>(
        _ asset: Artifact, preference: Preference,
        required: Set<String> = [], use: @Sendable (LoadedProgram, Reuse) async throws -> Result
    ) async throws -> Result {
        try await pool.withValue(
            key(asset, preference, required),
            build: { try await load(asset, preference, required) }, use: use)
    }

    /// A returned handle keeps the immutable program alive even if its LRU
    /// entry is subsequently removed. Mutable session state is never pooled.
    public func open(_ asset: Artifact, preference: Preference, required: Set<String> = []) async throws
        -> (program: Program, loading: ProgramLoading)
    {
        let start = ContinuousClock.now
        return try await withProgram(asset, preference: preference, required: required) { value, reuse in
            (
                value.program,
                ProgramLoading(
                    reuse: reuse, source: value.specialization,
                    preparationMS: value.loadMS, waitMS: milliseconds(.now - start),
                    originalFailure: value.originalFailure)
            )
        }
    }

    /// Never wait for specialization when an equivalent traversal can run now.
    public func withReady<Result: Sendable>(
        _ asset: Artifact, preference: Preference,
        required: Set<String> = [], use: @Sendable (LoadedProgram) async throws -> Result
    ) async throws -> Result? {
        try await pool.withReady(key(asset, preference, required), use: use)
    }

    static func canRepair(_ error: Error, entries: [String], preference: Preference) -> Bool {
        guard preference == .ane, case ProgramFailure.lookup(let issues) = error,
            !entries.isEmpty, Set(issues.keys) == Set(entries)
        else { return false }
        // A bare description or a nested mention is not sufficient evidence.
        // Match only the known complete type and the observed nil-error case.
        let kind = "Foundation._GenericObjCError"
        return issues.values.allSatisfy { $0 == kind || $0 == kind + ": nilError" }
    }

    private func load(_ asset: Artifact, _ preference: Preference, _ required: Set<String>) async throws
        -> LoadedProgram
    {
        let started = ContinuousClock.now
        try asset.verify()
        let options = preference.options
        let sentinelEntry = CrashSentinel.Entry(
            modelDigest: asset.physicalDigest, route: "coreai/\(preference.rawValue)",
            shapeKey: required.sorted().joined(separator: ","))
        if let sentinel, sentinel.isQuarantined(sentinelEntry) {
            throw AdmissionFailure.unavailable
        }
        // Drop the unsuccessful model and its autoreleased handles before a
        // repair transaction. The system refuses to purge an in-use asset.
        do {
            let loadCached: () throws -> Program? = {
                try autoreleasepool {
                    guard let hit = try cache.model(for: asset.url, options: options) else {
                        return nil
                    }
                    return try Program(
                        hit, preference: preference, required: required, artifactDigest: asset.digest, facts: asset.facts)
                }
            }
            let cached: Program?
            if let sentinel {
                cached = try sentinel.guardSync(sentinelEntry, operation: loadCached)
            } else {
                cached = try loadCached()
            }
            if let cached {
                return LoadedProgram(
                    program: cached, specialization: .systemHit,
                    loadMS: milliseconds(.now - started), originalFailure: nil)
            }
        } catch let error as ProgramFailure {
            return try await recover(
                asset, preference: preference, wasCached: true,
                failure: error, started: started
            ) {
                try asset.verify()
                let restored = try await AIModel(contentsOf: asset.url, options: preference.options)
                return try Program(
                    restored, preference: preference, required: Set(asset.entries),
                    artifactDigest: asset.digest, facts: asset.facts)
            }
        }
        let specializeCall: @Sendable () async throws -> AIModel = {
            try await AIModel.specialize(contentsOf: asset.url, options: options)
        }
        let model: AIModel
        if let sentinel {
            model = try await sentinel.guardOperation(sentinelEntry, operation: specializeCall)
        } else {
            model = try await specializeCall()
        }
        let instance = try Program(
            model, preference: preference, required: required, artifactDigest: asset.digest, facts: asset.facts)
        return LoadedProgram(
            program: instance, specialization: .specialized,
            loadMS: milliseconds(.now - started), originalFailure: nil)
    }

    /// The retry transaction takes the same lock as publication. Competing
    /// processes re-open first so only the first one needs to repair a hit.
    func recover(
        _ asset: Artifact, preference: Preference, wasCached: Bool, failure: Error,
        started: ContinuousClock.Instant,
        pressure: @Sendable () -> Int = { Resources.current().pressure },
        reopen: @Sendable () async throws -> Program
    ) async throws -> LoadedProgram {
        if case .disabled = recovery { throw failure }
        guard wasCached, Self.canRepair(failure, entries: asset.entries, preference: preference),
            pressure() == 1
        else {
            throw failure
        }
        let lockURL: URL
        if asset.owned {
            let folder = asset.url.deletingLastPathComponent()
            lockURL = folder.deletingLastPathComponent().appending(path: folder.lastPathComponent + ".lock")
        } else {
            let locks = scratch.appending(path: "Adaptive-recovery", directoryHint: .isDirectory)
            try FileManager.default.createDirectory(at: locks, withIntermediateDirectories: true)
            lockURL = locks.appending(path: asset.physicalDigest + ".lock")
        }
        let lock = try await FileLock.acquire(lockURL)
        defer { withExtendedLifetime(lock) {} }
        let original = String(describing: failure)
        var action = "recheck"
        do {
            try asset.verify()
            // FileLock.acquire may have waited for a repair by another process.
            try require(pressure() == 1, "cache repair requires normal memory pressure")
            // Recheck the whole family. A partially usable family is never evicted.
            do {
                let again = try await reopen()
                return LoadedProgram(
                    program: again, specialization: .reopened,
                    loadMS: milliseconds(.now - started), originalFailure: original)
            } catch {
                guard Self.canRepair(error, entries: asset.entries, preference: preference) else { throw error }
            }
            // Under pressure even a valid asset may report an empty lookup.
            // Avoid starting a second process or evicting a usable entry.
            try require(pressure() == 1, "cache repair requires normal memory pressure")
            let source: Specialization
            switch recovery {
            case .disabled: throw failure
            #if os(macOS)
            case .isolated(let tool, let timeout):
                action = "isolated prime"
                let probe = try await IsolatedProbe.run(
                    executable: tool,
                    arguments: [
                        "prime", asset.url.path, "--digest", asset.physicalDigest, "--unit", preference.rawValue,
                    ],
                    timeout: timeout, scratch: scratch)
                try require(probe.status == .passed, "child \(probe.status) (\(probe.exitCode))")
                source = .primed
            #endif
            case .invalidateOwnedEntry, .sentinelAndInvalidate:
                action = "targeted invalidation"
                try require(asset.owned, "cannot invalidate external model")
                try cache.deleteEntry(for: asset.url, options: preference.options)
                source = .invalidated
            }
            // Retry only loading, exactly once. No inference has been submitted.
            let restored = try await reopen()
            return LoadedProgram(
                program: restored, specialization: source,
                loadMS: milliseconds(.now - started), originalFailure: original)
        } catch {
            throw RecoveryFailure(
                original: original, action: action, diagnosis: String(describing: error),
                elapsedMS: milliseconds(.now - started))
        }
    }
}
