import Foundation

/// Aggregate counters for optional, externally metered chip-power feedback.
/// No recorded power is allocated to an individual request or device.
public struct PowerFeedback: Sendable, Codable {
    public internal(set) var observed = 0
    public internal(set) var uncorroborated = 0
    public internal(set) var missing = 0
    public internal(set) var ignored = 0
    public internal(set) var discarded = 0

    mutating func record(_ update: Scheduler.PowerUpdate) {
        switch update {
        case .observed: observed += 1
        case .uncorroborated: uncorroborated += 1
        case .missing: missing += 1
        case .ignored: ignored += 1
        }
    }
}

/// A window contains only serialized calls of the same kind on one route.
/// Its wall timestamps align an external sensor. Monotonic time is the
/// denominator. Reject gaps rather than subtracting estimated idle energy.
struct PowerIntervals {
    struct Segment {
        let request: RequestClass
        let decision: Decision
        let start: ContinuousClock.Instant
        let date: Date
        var end: ContinuousClock.Instant
        var count = 0
        var service = 0.0
    }

    private(set) var segment: Segment?
    private var active = 0
    private var overlap = false
    var status = PowerFeedback()

    mutating func begin() {
        active += 1
        if active > 1 { overlap = true }
    }
    mutating func end() {
        active -= 1
        if active == 0 { overlap = false }
    }

    mutating func discard() -> Segment? {
        guard let old = segment else { return nil }
        segment = nil
        status.discarded += 1
        return old
    }

    mutating func append(
        _ decision: Decision, request: RequestClass, date: Date, until: Date,
        start: ContinuousClock.Instant, end: ContinuousClock.Instant
    ) -> (dropped: Segment?, window: Calibrator.Window?) {
        guard !overlap, active == 1, end > start else { return (discard(), nil) }
        var dropped: Segment?
        if let prior = segment,
            prior.request != request || prior.decision.route != decision.route
                || start < prior.end || milliseconds(start - prior.end) > 60
        {
            dropped = discard()
        }
        var part = segment ?? Segment(request: request, decision: decision, start: start, date: date, end: end)
        part.end = end
        part.service += milliseconds(end - start)
        part.count += 1
        segment = part
        let duration = milliseconds(end - part.start)
        guard duration >= 2_000 else { return (dropped, nil) }
        guard part.service >= duration * 0.97,
            let result = try? Calibrator.Window(
                start: part.date, end: until, ms: duration, requests: part.count)
        else { return (discard(), nil) }
        segment = nil
        return (dropped, result)
    }
}
