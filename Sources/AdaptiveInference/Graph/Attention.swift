import Accelerate
import Foundation

/// Inputs are [batch * sequence, heads * width]. Causal offsets refer to global key positions.
public struct Attention: Hashable, Codable, Sendable {
    public let heads, kvHeads, width: Int
    public var queryWidth: Int { heads * width }
    public var kvWidth: Int { kvHeads * width }

    public init(heads: Int, kvHeads: Int, width: Int) throws {
        _ = try product([heads, width])
        try require(kvHeads > 0 && heads.isMultiple(of: kvHeads), "invalid grouped query attention")
        self.heads = heads
        self.kvHeads = kvHeads
        self.width = width
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            heads: c.decode(Int.self, forKey: .heads), kvHeads: c.decode(Int.self, forKey: .kvHeads),
            width: c.decode(Int.self, forKey: .width))
    }

    public struct Strategy: Sendable {
        public enum Heads: Sendable { case batched, individual, groups(Int) }
        public var heads: Heads
        public var tile: Int?
        public var fourDimensional: Bool
        public var maxScoreElements: Int
        public init(
            heads: Heads = .batched, tile: Int? = nil, fourDimensional: Bool = false,
            maxScoreElements: Int = 1 << 26
        ) {
            self.heads = heads
            self.tile = tile
            self.fourDimensional = fourDimensional
            self.maxScoreElements = maxScoreElements
        }
    }

    /// The query tile never narrows the key axis. Four-dimensional storage is
    /// [group, key, 1, query] with softmax over axis 1, including the last tile.
    public func evaluate(
        query q: Matrix, key k: Matrix, value v: Matrix, batch: Int = 1,
        causalOffset: Int? = nil, validKeys: [Int]? = nil,
        strategy: Strategy = .init()
    ) throws -> Matrix {
        try require(
            batch > 0 && q.rows.isMultiple(of: batch) && k.rows.isMultiple(of: batch) && q.columns == queryWidth
                && k.columns == kvWidth && v.columns == kvWidth && v.rows == k.rows, "attention shape")
        let tokens = q.rows / batch, keys = k.rows / batch
        let valid = validKeys ?? Array(repeating: keys, count: batch)
        try require(valid.count == batch && valid.allSatisfy { (1...keys).contains($0) }, "invalid key mask")
        if let off = causalOffset {
            try require((0..<keys).contains(off) && tokens <= keys - off, "invalid causal offset")
        }
        let group: Int
        switch strategy.heads {
        case .batched: group = heads
        case .individual: group = 1
        case .groups(let n): group = n
        }
        let block = min(strategy.tile ?? tokens, tokens)
        try require(block > 0 && group > 0 && group <= heads, "invalid attention tile")
        let size = try product([group, block, keys])
        guard size <= strategy.maxScoreElements else { throw AdmissionFailure.insufficientMemory }
        var result = [Float](repeating: 0, count: q.elements.count)
        var scores = [Float](repeating: 0, count: size)
        let factor = 1 / sqrtf(Float(width))
        let perKey = heads / kvHeads
        for b in 0..<batch {
            for h0 in stride(from: 0, to: heads, by: group) {
                for q0 in stride(from: 0, to: tokens, by: block) {
                    let hs = min(group, heads - h0), nq = min(block, tokens - q0)
                    func address(_ h: Int, _ i: Int, _ j: Int) -> Int {
                        h * nq * keys + (strategy.fourDimensional ? j * nq + i : i * keys + j)
                    }
                    // Batch all independent score rows in the current head group.
                    for h in 0..<hs {
                        let head = h0 + h, kv = (head / perKey) * width
                        for i in 0..<nq {
                            let query = ((b * tokens + q0 + i) * heads + head) * width
                            let length = min(valid[b], causalOffset.map { $0 + q0 + i + 1 } ?? keys)
                            for j in 0..<length {
                                let key = (b * keys + j) * kvWidth + kv
                                var dot: Float = 0
                                for d in 0..<width { dot += q.elements[query + d] * k.elements[key + d] }
                                var scaled = dot * factor
                                if !dot.isFinite {
                                    // A legal scaled dot product can fit Float even when
                                    // the unscaled sum overflows. Keep the hot path FP32.
                                    var sum = 0.0
                                    for d in 0..<width {
                                        sum += Double(q.elements[query + d]) * Double(k.elements[key + d])
                                    }
                                    scaled = Float(sum / sqrt(Double(width)))
                                    try require(scaled.isFinite, "non-finite attention score")
                                }
                                scores[address(h, i, j)] = scaled
                            }
                        }
                    }
                    for h in 0..<hs {
                        let head = h0 + h, kv = (head / perKey) * width
                        for i in 0..<nq {
                            let query = ((b * tokens + q0 + i) * heads + head) * width
                            let length = min(valid[b], causalOffset.map { $0 + q0 + i + 1 } ?? keys)
                            var maximum = -Float.infinity, sum: Float = 0
                            for j in 0..<length { maximum = max(maximum, scores[address(h, i, j)]) }
                            for j in 0..<length {
                                let weight = expf(scores[address(h, i, j)] - maximum)
                                sum += weight
                                let value = (b * keys + j) * kvWidth + kv
                                for d in 0..<width { result[query + d] += weight * v.elements[value + d] }
                            }
                            for d in 0..<width { result[query + d] /= sum }
                        }
                    }
                }
            }
        }
        return try Matrix(rows: q.rows, columns: queryWidth, result)
    }
}

/// A numerically stable partial softmax. Chunks need no shared maximum and can
/// be combined in any order. Padding slots are never included in the partial.
struct SoftmaxPartial {
    var maximum = -Float.infinity
    var sum: Float = 0
    var weighted: [Float]

    init(width: Int) { weighted = Array(repeating: 0, count: width) }

    mutating func add(_ score: Float, value: [Float], at offset: Int) {
        let next = max(maximum, score)
        let prior = expf(maximum - next), weight = expf(score - next)
        sum = sum * prior + weight
        for i in weighted.indices { weighted[i] = weighted[i] * prior + weight * value[offset + i] }
        maximum = next
    }

    mutating func merge(_ page: Self) {
        if page.sum == 0 { return }
        let next = max(maximum, page.maximum)
        let a = expf(maximum - next), b = expf(page.maximum - next)
        sum = sum * a + page.sum * b
        for i in weighted.indices { weighted[i] = weighted[i] * a + page.weighted[i] * b }
        maximum = next
    }
}
