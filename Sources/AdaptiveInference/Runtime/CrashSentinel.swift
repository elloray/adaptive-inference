import Foundation
import Synchronization

/// Persistent crash-sentinel for mobile platforms (iOS/iPadOS) where child
/// processes are forbidden. Writes an atomic marker before risky specialization
/// or first-run probing and deletes it on clean return. If the app terminates
/// abnormally (Jetsam OOM or driver abort), the next launch quarantines that
/// specialization automatically to prevent boot/crash loops.
public final class CrashSentinel: Sendable {
    public struct Entry: Codable, Hashable, Sendable {
        public let modelDigest: String
        public let route: String
        public let shapeKey: String
        public let systemBuild: String

        public init(
            modelDigest: String, route: String, shapeKey: String = "default",
            systemBuild: String = HardwareProfile.current().systemBuild
        ) {
            self.modelDigest = modelDigest
            self.route = route
            self.shapeKey = shapeKey
            self.systemBuild = systemBuild
        }

        var token: String {
            Evidence.digest(Data("\(systemBuild)\t\(modelDigest)\t\(route)\t\(shapeKey)".utf8))
        }
    }

    private struct QuarantineStore: Codable {
        let systemBuild: String
        var entries: [Entry]
    }

    public let root: URL
    private let systemBuild: String
    private let state = Mutex<Set<Entry>>([])

    public init(
        directory: URL = CrashSentinel.defaultDirectory(),
        systemBuild: String = HardwareProfile.current().systemBuild
    ) throws {
        self.root = directory
        self.systemBuild = systemBuild
        var mutableRoot = directory
        try FileManager.default.createDirectory(at: mutableRoot, withIntermediateDirectories: true)
        var resourceValues = URLResourceValues()
        resourceValues.isExcludedFromBackup = true
        try? mutableRoot.setResourceValues(resourceValues)
        try FileManager.default.createDirectory(
            at: mutableRoot.appending(path: "active", directoryHint: .isDirectory),
            withIntermediateDirectories: true)
        var quarantined = loadQuarantine()
        let recovered = scanResidualSentinels()
        if !recovered.isEmpty {
            quarantined.formUnion(recovered)
            try? saveQuarantine(quarantined)
        }
        state.withLock { $0 = quarantined }
    }

    public static func defaultDirectory() -> URL {
        #if os(iOS)
        let base = URL.applicationSupportDirectory
        #else
        let base = URL.cachesDirectory
        #endif
        return base.appending(path: "AdaptiveInference/sentinel", directoryHint: .isDirectory)
    }

    private var activeDirectory: URL {
        root.appending(path: "active", directoryHint: .isDirectory)
    }

    private var quarantineURL: URL {
        root.appending(path: "quarantine.json")
    }

    private func markerURL(for entry: Entry) -> URL {
        activeDirectory.appending(path: "\(entry.token)-\(UUID().uuidString).json")
    }

    private func loadQuarantine() -> Set<Entry> {
        guard let stored = try? Evidence.read(QuarantineStore.self, at: quarantineURL),
            stored.systemBuild == systemBuild
        else { return [] }
        return Set(stored.entries)
    }

    private func saveQuarantine(_ entries: Set<Entry>) throws {
        let payload = QuarantineStore(
            systemBuild: systemBuild,
            entries: entries.sorted { $0.token < $1.token })
        try Evidence.save(payload, at: quarantineURL)
    }

    private func scanResidualSentinels() -> Set<Entry> {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: activeDirectory, includingPropertiesForKeys: nil) else {
            return []
        }
        var found = Set<Entry>()
        for item in items where item.pathExtension == "json" {
            if let entry = try? Evidence.read(Entry.self, at: item),
                entry.systemBuild == systemBuild
            {
                found.insert(entry)
            }
            try? fm.removeItem(at: item)
        }
        return found
    }

    public func isQuarantined(_ entry: Entry) -> Bool {
        state.withLock { $0.contains(entry) }
    }

    public var quarantinedEntries: Set<Entry> {
        state.withLock { $0 }
    }

    public func quarantine(_ entry: Entry) throws {
        let updated = state.withLock { set -> Set<Entry> in
            set.insert(entry)
            return set
        }
        try saveQuarantine(updated)
    }

    public func clear(_ entry: Entry) throws {
        let updated = state.withLock { set -> Set<Entry> in
            set.remove(entry)
            return set
        }
        try saveQuarantine(updated)
    }

    /// Arm the sentinel before a risky operation and disarm on clean completion.
    /// Does not catch thrown Swift errors as crashes; only process aborts leave
    /// a residual marker on disk.
    public func guardOperation<T>(
        _ entry: Entry, operation: () async throws -> T
    ) async throws -> T {
        if isQuarantined(entry) { throw AdmissionFailure.unavailable }
        let file = markerURL(for: entry)
        try Evidence.save(entry, at: file)
        defer { try? FileManager.default.removeItem(at: file) }
        return try await operation()
    }

    /// Synchronous variant of `guardOperation` for protecting cached model
    /// parsing/lookup inside `autoreleasepool` without an async suspension.
    public func guardSync<T>(
        _ entry: Entry, operation: () throws -> T
    ) throws -> T {
        if isQuarantined(entry) { throw AdmissionFailure.unavailable }
        let file = markerURL(for: entry)
        try Evidence.save(entry, at: file)
        defer { try? FileManager.default.removeItem(at: file) }
        return try operation()
    }
}
