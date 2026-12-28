import Foundation

/// A priority queue and a linked list of live pieces avoid quadratic scans
/// when an exporter encodes the entire sentence as one unsplit BPE span.
struct BPEMerges: Sendable {
    struct Merge: Decodable, Sendable {
        let left, right: String
        init(from decoder: Decoder) throws {
            let box = try decoder.singleValueContainer()
            let parts: [String]
            if let text = try? box.decode(String.self) { parts = text.components(separatedBy: " ") }
            else { parts = try box.decode([String].self) }
            try require(parts.count == 2 && !parts.contains(""), "malformed merge rule")
            left = parts[0]
            right = parts[1]
        }
    }

    private struct Pair: Hashable {
        let left, right: Int
    }
    private struct Rule {
        let rank, id: Int
    }
    private struct Candidate {
        let index, right: Int
        let rule: Rule
        func precedes(_ other: Candidate) -> Bool {
            rule.rank == other.rule.rank ? index < other.index : rule.rank < other.rule.rank
        }
    }
    private let rules: [Pair: Rule]

    init(_ merges: [Merge], tokens: [String: Int]) throws {
        var pairs = [Pair: Rule]()
        pairs.reserveCapacity(merges.count)
        for (rank, item) in merges.enumerated() {
            guard let a = tokens[item.left], let b = tokens[item.right],
                let joined = tokens[item.left + item.right],
                pairs.updateValue(Rule(rank: rank, id: joined), forKey: Pair(left: a, right: b)) == nil
            else { throw AdaptiveError("unknown or repeated BPE merge") }
        }
        rules = pairs
    }

    func apply(_ original: [Int]) -> [Int] {
        let end = original.count
        guard end > 1, !rules.isEmpty else { return original }
        var ids = original, next = Array(1...end), previous = Array(-1..<(end - 1))
        var heap = [Candidate]()
        func offer(_ i: Int) {
            guard i >= 0, i < end, next[i] < end,
                let rule = rules[Pair(left: ids[i], right: ids[next[i]])] else { return }
            heap.append(Candidate(index: i, right: next[i], rule: rule))
            var child = heap.count - 1
            while child > 0 {
                let parent = (child - 1) / 2
                if !heap[child].precedes(heap[parent]) { break }
                heap.swapAt(child, parent)
                child = parent
            }
        }
        for i in 0..<(end - 1) { offer(i) }
        while !heap.isEmpty {
            let item = heap[0]
            let last = heap.removeLast()
            if !heap.isEmpty {
                heap[0] = last
                var root = 0
                while root * 2 + 1 < heap.count {
                    var child = root * 2 + 1
                    if child + 1 < heap.count && heap[child + 1].precedes(heap[child]) { child += 1 }
                    if !heap[child].precedes(heap[root]) { break }
                    heap.swapAt(child, root)
                    root = child
                }
            }
            // Neighbour merges may already have removed or changed a piece.
            let i = item.index, j = item.right
            guard next[i] == j, rules[Pair(left: ids[i], right: ids[j])]?.rank == item.rule.rank else { continue }
            ids[i] = item.rule.id
            next[i] = next[j]
            next[j] = end
            if next[i] < end { previous[next[i]] = i }
            offer(previous[i])
            offer(i)
        }
        var result = [Int](), index = 0
        while index < end {
            result.append(ids[index])
            index = next[index]
        }
        return result
    }
}
