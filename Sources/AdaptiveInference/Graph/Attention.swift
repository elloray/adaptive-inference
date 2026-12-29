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

    /// Avoid overflowing an *unscaled* FP32 dot when its scaled result
    /// fits. The full graph and cached CPU paths must agree on this case.
    @inline(__always)
    func scaledScore(
        _ q: [Float], at i: Int, _ k: [Float], at j: Int, factor: Float
    ) throws -> Float {
        var dot: Float = 0
        q.withUnsafeBufferPointer { qp in
            k.withUnsafeBufferPointer { kp in
                guard let qb = qp.baseAddress, let kb = kp.baseAddress else { return }
                vDSP_dotpr(qb + i, 1, kb + j, 1, &dot, vDSP_Length(width))
            }
        }
        if dot.isFinite { return dot * factor }
        var sum = 0.0
        for d in 0..<width { sum += Double(q[i + d]) * Double(k[j + d]) }
        let scaled = Float(sum / sqrt(Double(width)))
        try require(scaled.isFinite, "non-finite attention score")
        return scaled
    }

    /// The query tile never narrows the key axis. Four-dimensional storage is
    /// [group, key, 1, query] with softmax over axis 1, including the last tile.
    public func evaluate(
        query q: Matrix, key k: Matrix, value v: Matrix, batch: Int = 1,
        causalOffset: Int? = nil, validKeys: [Int]? = nil, window: Int? = nil,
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
        if let window {
            try require(causalOffset != nil && window > 0, "invalid attention window")
        }
        let span = min(window ?? keys, keys)
        let group: Int
        switch strategy.heads {
        case .batched: group = heads
        case .individual: group = 1
        case .groups(let n): group = n
        }
        let block = min(strategy.tile ?? tokens, tokens)
        try require(block > 0 && group > 0 && group <= heads, "invalid attention tile")
        let size = try product([group, block, span])
        guard size <= strategy.maxScoreElements else { throw AdmissionFailure.insufficientMemory }
        var result = [Float](repeating: 0, count: q.elements.count)
        var scores = [Float](repeating: 0, count: size)
        let factor = 1 / sqrtf(Float(width))
        let perKey = heads / kvHeads
        for b in 0..<batch {
            for h0 in stride(from: 0, to: heads, by: group) {
                for q0 in stride(from: 0, to: tokens, by: block) {
                    try Task.checkCancellation()
                    let hs = min(group, heads - h0), nq = min(block, tokens - q0)
                    func address(_ h: Int, _ i: Int, _ j: Int) -> Int {
                        h * nq * span + (strategy.fourDimensional ? j * nq + i : i * span + j)
                    }
                    // Batch all independent score rows in the current head group.
                    for h in 0..<hs {
                        let head = h0 + h, kv = (head / perKey) * width
                        for i in 0..<nq {
                            let query = ((b * tokens + q0 + i) * heads + head) * width
                            let end = causalOffset.map { $0 + q0 + i + 1 } ?? keys
                            let first = max(0, end - span)
                            let length = min(valid[b], end) - first
                            guard length > 0 else { throw AdaptiveError("empty attention window after masking") }
                            for j in 0..<length {
                                let key = (b * keys + first + j) * kvWidth + kv
                                scores[address(h, i, j)] = try scaledScore(
                                    q.elements, at: query, k.elements, at: key, factor: factor)
                            }
                        }
                    }
                    for h in 0..<hs {
                        let head = h0 + h, kv = (head / perKey) * width
                        for i in 0..<nq {
                            let query = ((b * tokens + q0 + i) * heads + head) * width
                            let end = causalOffset.map { $0 + q0 + i + 1 } ?? keys
                            let first = max(0, end - span)
                            let length = min(valid[b], end) - first
                            guard length > 0 else { throw AdaptiveError("empty attention window after masking") }
                            var maximum = -Float.infinity, sum: Float = 0
                            for j in 0..<length { maximum = max(maximum, scores[address(h, i, j)]) }
                            for j in 0..<length {
                                let weight = expf(scores[address(h, i, j)] - maximum)
                                sum += weight
                                let value = (b * keys + first + j) * kvWidth + kv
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
        let count = vDSP_Length(weighted.count)
        if score > maximum {
            var prior = expf(maximum - score)
            sum = sum * prior + 1
            weighted.withUnsafeMutableBufferPointer { wp in
                value.withUnsafeBufferPointer { vp in
                    guard let wb = wp.baseAddress, let vb = vp.baseAddress else { return }
                    vDSP_vsma(wb, 1, &prior, vb + offset, 1, wb, 1, count)
                }
            }
            maximum = score
        } else {
            var weight = expf(score - maximum)
            sum += weight
            weighted.withUnsafeMutableBufferPointer { wp in
                value.withUnsafeBufferPointer { vp in
                    guard let wb = wp.baseAddress, let vb = vp.baseAddress else { return }
                    vDSP_vsma(vb + offset, 1, &weight, wb, 1, wb, 1, count)
                }
            }
        }
    }

    mutating func merge(_ page: Self) {
        if page.sum == 0 { return }
        let count = vDSP_Length(weighted.count)
        let next = max(maximum, page.maximum)
        var a = expf(maximum - next), b = expf(page.maximum - next)
        sum = sum * a + page.sum * b
        weighted.withUnsafeMutableBufferPointer { wp in
            page.weighted.withUnsafeBufferPointer { pp in
                guard let wb = wp.baseAddress, let pb = pp.baseAddress else { return }
                vDSP_vsmul(wb, 1, &a, wb, 1, count)
                vDSP_vsma(pb, 1, &b, wb, 1, wb, 1, count)
            }
        }
        maximum = next
    }
}
