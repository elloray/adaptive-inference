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
    private var inputStrides = [Int: Int]()

    init?(trace: [ProgramStepShape]) {
        self.init(trace.map(\.state))
        // Require three independently reproduced decode-to-decode
        // changes. The prompt itself has a different public signature.
        guard trace.count >= 5, !increments.isEmpty else { return }
        let rows = trace.dropFirst().map(\.input)
        guard let first = rows.first, rows.allSatisfy({ $0.count == first.count }) else { return }
        var lengths = Set<[Int]>()
        for (name, axis) in increments {
            let extents = trace.compactMap { $0.state[name]?[axis.index] }
            lengths.insert(Array(extents.dropFirst()))
            lengths.insert(Array(extents.dropLast()))
        }
        // Check the rank prefixes explicitly. A varying mask dimension
        // must exactly match a live state extent before or after each call.
        var position = 0, strides = [Int: Int]()
        while position < first.count {
            let width = first[position]
            guard width > 0, width <= first.count - position,
                rows.allSatisfy({ $0[position] == width }) else { return }
            for i in (position + 1)..<(position + width) {
                let series = rows.map { $0[i] }
                if series.allSatisfy({ $0 == first[i] }) { continue }
                guard lengths.contains(series), series[1] > first[i] else { return }
                strides[i] = series[1] - first[i]
            }
            position += width
        }
        inputStrides = strides
    }

    func input(extending last: [Int], by steps: Int) -> [Int]? {
        guard steps >= 0 else { return nil }
        var result = last
        for (index, stride) in inputStrides {
            guard result.indices.contains(index), result[index] > 0,
                steps <= (Int(Int32.max) - result[index]) / stride else { return nil }
            result[index] += steps * stride
        }
        return result
    }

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

    func matches(_ row: ProgramStepShape, at step: Int, extending last: ProgramStepShape, after count: Int) -> Bool {
        guard step > count else { return false }
        return input(extending: last.input, by: step - count) == row.input
            && last.output == row.output && shapes(after: step) == row.state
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

    func input(after step: Int) -> [Int]? {
        if frames.indices.contains(step) { return frames[step].input }
        guard let last = frames.last else { return nil }
        guard let growth else { return last.input }
        return growth.input(extending: last.input, by: step - steps)
    }

    func matches(_ row: ProgramStepShape, at step: Int) -> Bool {
        guard let known = frames.last else { return false }
        if frames.indices.contains(step) { return frames[step] == row }
        // Input shape prediction can veto a move. It never synthesizes
        // mask contents, position IDs or other application values.
        return growth?.matches(row, at: step, extending: known, after: steps) == true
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
