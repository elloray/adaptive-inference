import Foundation
import Testing
@testable import AdaptiveInference

/// Independent FP64 reference with explicit key-axis softmax.
func attentionReference(
    _ g: Attention, _ q: Matrix, _ k: Matrix, _ v: Matrix,
    batch: Int = 1, prefix: Int? = nil, valid: [Int]? = nil
) throws -> Matrix {
    var values = [Float]()
    let n = k.rows / batch, m = q.rows / batch
    for b in 0..<batch {
        for t in 0..<m {
            let count = min(valid?[b] ?? n, prefix.map { $0 + t + 1 } ?? n)
            for head in 0..<g.heads {
                let x = ((b * m + t) * g.heads + head) * g.width
                let h = head * g.kvHeads / g.heads
                var logits = [Double]()
                for j in 0..<count {
                    var score = 0.0
                    for i in 0..<g.width {
                        score +=
                            Double(q.elements[x + i])
                            * Double(k.elements[((b * n + j) * g.kvHeads + h) * g.width + i])
                    }
                    logits.append(score / sqrt(Double(g.width)))
                }
                let maximum = logits.max()!
                let weights = logits.map { exp($0 - maximum) }
                for d in 0..<g.width {
                    var value = 0.0
                    for j in 0..<count {
                        value += weights[j] * Double(v.elements[((b * n + j) * g.kvHeads + h) * g.width + d])
                    }
                    values.append(Float(value / weights.reduce(0, +)))
                }
            }
        }
    }
    return try Matrix(rows: q.rows, columns: q.columns, values)
}

@Test func attentionAxesAndTiles() throws {
    let g = try Attention(heads: 6, kvHeads: 2, width: 3)
    let q = try fixture(26, 18), k = try fixture(34, 6), v = try fixture(34, 6, seed: 991)
    for offset in [nil, 4] as [Int?] {
        let expected = try attentionReference(g, q, k, v, batch: 2, prefix: offset, valid: [17, 11])
        for heads in [Attention.Strategy.Heads.batched, .individual, .groups(4)] {
            let y = try g.evaluate(
                query: q, key: k, value: v, batch: 2, causalOffset: offset,
                validKeys: [17, 11], strategy: .init(heads: heads, tile: 5, fourDimensional: true))
            #expect(try y.relativeError(to: expected) < 1e-5)
        }
    }
    let long = try fixture(515, 18)
    let truth = try attentionReference(g, long, k, v)
    for tile in [128, 256, 512] {
        let y = try g.evaluate(query: long, key: k, value: v, strategy: .init(heads: .individual, tile: tile))
        #expect(try y.relativeError(to: truth) < 1e-5)
    }
    #expect(throws: AdmissionFailure.self) {
        try g.evaluate(query: q, key: k, value: v, strategy: .init(maxScoreElements: 2))
    }
    #expect(throws: AdaptiveError.self) { try Attention(heads: 3, kvHeads: 2, width: 1) }
}

@Test func pageBoundariesAndLatePreparation() async throws {
    let g = try Attention(heads: 4, kvHeads: 2, width: 3)
    let q = try fixture(20, 12)
    let k = try fixture(20, 6, seed: 312)
    let v = try fixture(20, 6, seed: 716)
    let truth = try attentionReference(g, q, k, v, prefix: 0)
    let budget = try MemoryBudget(bytes: 20 * 6 * 8)
    let s = try PagedKV(attention: g, pageSize: 4, limit: 20, budget: budget)
    let first = try s.prefill(query: q.taking(0..<9), key: k.taking(0..<9), value: v.taking(0..<9))
    #expect(try first.relativeError(to: truth.taking(0..<9)) < 1e-5)
    let scheduler = try PageScheduler(session: s, lead: Lookahead(buildMS: 1, stepMS: 1))
    var from = 9
    for end in [10, 12, 13, 16, 19, 20] {
        let previous = s.pageIDs
        if end != 10 { _ = try await scheduler.prepare((end + 3) / 4).value }
        let r = from..<end
        let result = try await scheduler.step(query: q.taking(r), key: k.taking(r), value: v.taking(r))
        #expect(result.specialization == (end == 10 ? nil : (end + 3) / 4))
        #expect(try result.output.relativeError(to: truth.taking(r)) < 1e-5)
        #expect(result.length == end)
        #expect(s.pageIDs.starts(with: previous))
        from = end
    }
    #expect(s.pageIDs.count == 5 && budget.reserved == budget.limit)
    #expect(throws: AdaptiveError.self) {
        try s.decode(query: q.taking(0..<1), key: k.taking(0..<1), value: v.taking(0..<1))
    }
    s.reset()
    #expect(s.length == 0 && budget.reserved == 0)
}

@Test func budgetAndStateIsolation() throws {
    let g = try Attention(heads: 1, kvHeads: 1, width: 1)
    let budget = try MemoryBudget(bytes: 64)
    let a = try PagedKV(attention: g, pageSize: 2, limit: 16, budget: budget)
    let b = try PagedKV(attention: g, pageSize: 2, limit: 16, budget: budget)
    let q = try Matrix(rows: 2, columns: 1, [10000, -10000])
    let k = try Matrix(rows: 2, columns: 1, [10000, 10000])
    let v = try Matrix(rows: 2, columns: 1, [4, -7])
    #expect(throws: AdaptiveError.self) { try a.decode(query: q, key: k, value: v) }
    _ = try a.prefill(query: q, key: k, value: v, batch: 2)
    _ = try b.prefill(query: q, key: k, value: q, batch: 2)
    let x = try a.decode(query: q, key: q, value: q, batch: 2)
    let y = try b.decode(query: q, key: q, value: q, batch: 2)
    #expect(x.elements == [5002, -10000] && y == q)
    #expect(throws: AdmissionFailure.self) { try a.decode(query: q, key: q, value: q, batch: 2) }
    #expect(a.length == 2 && a.valid)
    b.reset()
    _ = try a.decode(query: q, key: q, value: q, batch: 2)
    a.invalidate()
    #expect(throws: AdaptiveError.self) { try a.decode(query: q, key: q, value: q, batch: 2) }
    _ = try a.prefill(query: q, key: q, value: v)
    #expect(a.valid && a.length == 2 && budget.reserved == 16)
}

@Test func denseAndWindowViews() throws {
    let windows = try WindowLayout(shape: [2, 3, 7, 5], tileH: 3, tileW: 2)
    let x = Array(0..<windows.count)
    let packed = try windows.pack(x, padding: -1)
    #expect(windows.packedShape == [2, 3, 3, 3, 6])
    #expect(try windows.unpack(packed) == x)
    #expect(try windows.alignedBytes(elementSize: 2, line: 64) == 54 * 64)
    let reversed = try DenseLayout(shape: [2, 3], strides: [4, -1])
    #expect(try reversed.pack([0, 1, 2, -1, 3, 4, 5], origin: 2) == [2, 1, 0, 5, 4, 3])
    #expect(throws: AdaptiveError.self) { try reversed.pack([1, 2]) }
    #expect(throws: AdaptiveError.self) { try DenseLayout(shape: [4], strides: [Int.max]) }
}
