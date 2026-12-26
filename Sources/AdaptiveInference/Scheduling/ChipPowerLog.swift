import Foundation

/// Optional reader for a caller-owned, append-only JSONL power log. Records
/// contain an ISO 8601 timestamp and chip_power in watts, as in macmon pipe.
/// A sample is a system observation, never an attribution to a device or op.
/// Open this actor before measurement. Call measure immediately after each
/// non-overlapping window and await the result before starting the next one.
public actor ChipPowerLog {
    private struct Sample: Decodable {
        let timestamp: String
        let chip_power: Double
    }

    private let file: FileHandle
    private var line = Data()
    private var skipPartial = false
    private var reading = false
    private var lastStamp: Date?
    private var previousEnd: Date?

    public init(_ url: URL) throws {
        guard try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw AdaptiveError("power log must be a regular JSONL file")
        }
        file = try FileHandle(forReadingFrom: url)
        // Do not mistake existing readings or a partially written line for
        // new observations attributable to this client.
        let offset = try file.seekToEnd()
        if offset > 0 {
            try file.seek(toOffset: offset - 1)
            skipPartial = try file.read(upToCount: 1)?.first != 10
        }
    }

    /// Keep observations in [start + 300 ms, end - 100 ms]. Fail closed on
    /// sparse, stale, reordered or unavailable samples. No process is started.
    public func measure(_ window: Calibrator.Window) async throws -> Calibrator.Power {
        guard !reading, window.ms >= 2000, previousEnd.map({ window.start >= $0 }) ?? true else {
            throw AdaptiveError("overlapping or short power window")
        }
        reading = true
        previousEnd = window.end
        defer { reading = false }
        try await Task.sleep(for: .milliseconds(220))
        let start = window.start.addingTimeInterval(0.3)
        let end = window.end.addingTimeInterval(-0.1)
        // Keep microseconds. The legacy formatter can round a sample across
        // the trimmed boundary by truncating its fractional seconds.
        let formatter = Date.ISO8601FormatStyle(includingFractionalSeconds: true)
        let decoder = JSONDecoder()
        var watts = 0.0, count = 0
        var previous = start
        let cursor = try file.offset()
        let limit = try file.seekToEnd()
        try require(cursor <= limit, "truncated power log")
        try file.seek(toOffset: cursor)
        var remaining = limit - cursor
        while remaining > 0 {
            try Task.checkCancellation()
            guard let chunk = try file.read(upToCount: Int(min(remaining, 65536))), !chunk.isEmpty else {
                throw AdaptiveError("power log changed during measurement")
            }
            remaining -= UInt64(chunk.count)
            line.append(chunk)
            while let boundary = line.firstIndex(of: 10) {
                let bytes = line.prefix(upTo: boundary)
                line = line.suffix(from: line.index(after: boundary))
                if skipPartial { skipPartial = false; continue }
                try require(bytes.count <= 1 << 20, "oversized meter row")
                let sample = try decoder.decode(Sample.self, from: bytes)
                guard let stamp = try? formatter.parse(sample.timestamp),
                    lastStamp.map({ stamp > $0 }) ?? true,
                    sample.chip_power.isFinite && sample.chip_power >= 0
                else { throw AdaptiveError("invalid or out of order meter row") }
                lastStamp = stamp
                guard stamp >= start && stamp <= end else { continue }
                try require(stamp.timeIntervalSince(previous) <= 0.55, "power sample gap")
                previous = stamp
                count += 1
                watts += sample.chip_power
            }
            try require(line.count <= 1 << 20, "oversized meter row")
        }
        try require(count >= 10 && end.timeIntervalSince(previous) <= 0.55, "insufficient live power coverage")
        return try Calibrator.Power(meanWatts: watts / Double(count), samples: count)
    }
}
