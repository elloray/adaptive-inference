/// Specializations for a causal model with a fixed set of input widths.
/// With no producer boundaries, overlap uses the same tiling as padded.
public enum Prefill: String, Sendable, Codable, CaseIterable {
    case greedy, padded, overlap

    public func blocks(length: Int, widths: [Int]) throws -> [(offset: Int, width: Int, take: Int)] {
        let options = Set(widths).sorted(by: >)
        guard let minimum = options.last, minimum > 0, length > 0,
            options.allSatisfy({ $0.isMultiple(of: minimum) })
        else { throw AdaptiveError("incompatible prefill sizes") }
        var result: [(Int, Int, Int)] = []
        var position = 0
        while position < length {
            let remaining = length - position
            let width: Int
            if self != .greedy && remaining <= options[0] {
                width = options.last(where: { $0 >= remaining }) ?? options[0]
            } else {
                width = options.first(where: { $0 <= remaining }) ?? minimum
            }
            let take = min(width, remaining)
            result.append((position, width, take))
            position += take
        }
        return result
    }

    public struct Step: Equatable, Sendable {
        /// Number of completed producers required before reading the prefix.
        public let after: Int
        /// Logical prefix location, entry width, and number of live rows.
        public let offset, width, take: Int
    }

    /// ready[i] is the cumulative number of live input rows after i independent
    /// producer calls. Only the final step can contain padding by default.
    /// Moving padding earlier requires aligned KV rewrites and a causal mask.
    /// A caller must explicitly verify that contract before opting in.
    public func schedule(
        ready: [Int], widths: [Int], capacity: Int, canRewrite: Bool = false
    ) throws -> [Step] {
        guard let length = ready.last, length > 0, length <= capacity,
            ready.allSatisfy({ $0 >= 0 }), zip(ready, ready.dropFirst()).allSatisfy({ $0 <= $1 })
        else { throw AdaptiveError("invalid prefix availability") }
        let layout = try blocks(length: length, widths: widths)
        if self != .overlap {
            return try layout.map { call in
                try require(call.width <= capacity - call.offset, "prefill exceeds context")
                return Step(after: ready.count - 1, offset: call.offset, width: call.width, take: call.take)
            }
        }
        guard let alignment = widths.min(), let tail = layout.last else {
            throw AdaptiveError("missing prefill entry")
        }
        // Keep the original width multiset. Move a small tail into a gap or
        // spend only existing tail padding. Never create extra decoder work.
        var remaining = layout.reversed().map(\.width)
        var slack = tail.width - tail.take
        var position = 0
        var steps = [Step]()
        for (index, available) in ready.enumerated() {
            while let first = remaining.last, position < available {
                let room = available - position
                var slot = remaining.count - 1
                var take = min(length - position, first)
                if take > room {
                    guard canRewrite else { break }
                    if remaining[0] <= room {
                        slot = 0
                        take = remaining[0]
                    } else {
                        take = room / alignment * alignment
                        guard take > 0, first - take <= slack else { break }
                        slack -= first - take
                    }
                }
                let width = remaining.remove(at: slot)
                try require(width <= capacity - position, "prefill exceeds context")
                steps.append(Step(after: index, offset: position, width: width, take: take))
                position += take
            }
        }
        try require(position == length && remaining.isEmpty, "incomplete causal prefill")
        return steps
    }
}
