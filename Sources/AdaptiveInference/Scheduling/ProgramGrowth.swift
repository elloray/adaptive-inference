import Foundation

/// Shape-only evidence from successfully completed, independently
/// reproduced steps. Fit a per-slot increment, never an input value or a
/// model-specific convention such as "sequence is axis two".
struct ProgramGrowth: Sendable {
    private struct Axis: Sendable {
        let index, stride: Int
    }
    private let initial: [String: [Int]]
    private let increments: [String: Axis]

    init?(_ frames: [[String: [Int]]]) {
        guard let first = frames.first else { return nil }
        var changes = [String: Axis]()
        if !first.isEmpty {
            guard frames.count >= 4, frames.allSatisfy({ $0.keys == first.keys }) else { return nil }
            for (name, start) in first {
                guard start.allSatisfy({ $0 > 0 }), let second = frames[1][name],
                    start.count == second.count else { return nil }
                let changed = start.indices.filter { start[$0] != second[$0] }
                guard changed.count <= 1 else { return nil }
                if let axis = changed.first {
                    guard second[axis] > start[axis] else { return nil }
                    changes[name] = Axis(index: axis, stride: second[axis] - start[axis])
                }
            }
        }
        initial = first
        increments = changes
        for (i, observed) in frames.enumerated() where shapes(after: i) != observed { return nil }
    }

    func shapes(after step: Int) -> [String: [Int]]? {
        guard step >= 0 else { return nil }
        var result = initial
        for (key, change) in increments {
            let axis = change.index
            guard var dims = initial[key], dims.indices.contains(axis),
                step <= (Int(Int32.max) - dims[axis]) / change.stride else { return nil }
            dims[axis] += step * change.stride
            result[key] = dims
        }
        return result
    }
}

extension ProgramStreamPlan {
    func state(after step: Int) -> [String: [Int]]? {
        if frames.indices.contains(step) { return frames[step].state }
        return growth?.shapes(after: step)
    }

    func matches(_ row: ProgramStepShape, at step: Int) -> Bool {
        guard let known = frames.last else { return false }
        if frames.indices.contains(step) { return frames[step] == row }
        // Only private feedback may extrapolate. A new public ABI needs
        // new qualification, even if its change looks linear.
        return known.input == row.input && known.output == row.output && state(after: step) == row.state
    }
}

extension ProgramPlacement {
    /// A shape trace can be evaluated on another preference without
    /// allocating state. Charge both old and next dynamic feedback.
    func statePeak(_ frames: [ProgramStepShape]) throws -> Int {
        guard !deferred.isEmpty else { return bytes }
        let seedBytes = try deferredSeedBytes
        var peak = bytes, previous: ProgramCarryLayout?
        for (i, frame) in frames.enumerated() {
            let bound = try resolving(frame.state, decoding: i > 0, previous: previous)
            let overlap = previous?.feedback ?? seedBytes
            guard overlap <= Int.max - bound.bytes else { throw AdmissionFailure.insufficientMemory }
            peak = max(peak, bound.bytes + overlap)
            previous = bound.live
        }
        return peak
    }
}
