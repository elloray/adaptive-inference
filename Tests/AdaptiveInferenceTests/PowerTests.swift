import AdaptiveInference
import Foundation
import Testing

// Deterministic parser fixtures. Never used to produce calibration or benchmark results.
private let epoch = Date(timeIntervalSince1970: 1_700_000_000)
private func batch(_ offset: Double) throws -> Calibrator.Window {
    try .init(
        start: epoch.addingTimeInterval(offset), end: epoch.addingTimeInterval(offset + 2),
        ms: 2000, requests: 40)
}

private func sample(_ ms: Int, _ watts: Double = 3, microseconds: Int = 0) -> String {
    // Use exact six-digit input timestamps. Formatting a Date back to
    // milliseconds can round a 300 ms boundary down to 299 ms.
    let ticks = ms * 1000 + microseconds
    let time = String(format: "2023-11-14T22:13:%02d.%06d+00:00", 20 + ticks / 1_000_000, ticks % 1_000_000)
    return "{\"timestamp\":\"\(time)\",\"chip_power\":\(watts)}\n"
}

@Test func powerWindowBoundariesAndContinuations() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let file = root.appending(path: "power.jsonl")
    try Data("older record\npartial".utf8).write(to: file)
    let monitor = try ChipPowerLog(file)
    let stream = try FileHandle(forWritingTo: file)
    defer { try? stream.close() }
    try stream.seekToEnd()
    let records = (3...19).map { sample($0 * 100) }.joined()
    let final = sample(1940, 100)
    let start =
        " line\n" + sample(300, 40, microseconds: -1) + records + sample(1900, 40, microseconds: 1)
        + String(final.prefix(18))
    try stream.write(contentsOf: Data(start.utf8))
    let window = try batch(0)
    let reading = try await monitor.measure(window)
    #expect(reading.samples == 17 && reading.meanWatts == 3)
    #expect(window.meanMS == 50 && reading.meanMJ(in: window) == 150)
    await #expect(throws: AdaptiveError.self) { try await monitor.measure(window) }
    let more = String(final.dropFirst(18)) + (33...49).map { sample($0 * 100, 4) }.joined()
    try stream.write(contentsOf: Data(more.utf8))
    let other = try await monitor.measure(batch(3))
    #expect(other.meanWatts == 4 && other.samples == 17)
}

@Test func powerWindowRejectsIncompleteEvidence() async throws {
    #expect(throws: AdaptiveError.self) { try Calibrator.Window(start: epoch, end: epoch, ms: 1, requests: 1) }
    #expect(throws: AdaptiveError.self) {
        try Calibrator.Window(start: epoch, end: epoch.addingTimeInterval(2), ms: 1600, requests: 1)
    }
    #expect(throws: AdaptiveError.self) {
        try Calibrator.Window(start: epoch, end: epoch.addingTimeInterval(2), ms: 2000, requests: 0)
    }
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    for (i, stamps) in [
        Array(3...11), [3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19], Array(3...17) + [17, 18, 19],
    ].enumerated() {
        let url = root.appending(path: "\(i).jsonl")
        try Data().write(to: url)
        let log = try ChipPowerLog(url)
        let writer = try FileHandle(forWritingTo: url)
        try writer.write(contentsOf: Data(stamps.map { sample($0 * 100) }.joined().utf8))
        try writer.close()
        await #expect(throws: AdaptiveError.self) { try await log.measure(batch(0)) }
    }
}
