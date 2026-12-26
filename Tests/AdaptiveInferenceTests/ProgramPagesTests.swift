import Foundation
import CoreAI
import Testing
@testable import AdaptiveInference

@Test(.enabled(if: hasFixtures)) func realCapacityHandoff() async throws {
    let g = try Attention(heads: 4, kvHeads: 2, width: 4)
    let q = try fixture(40, 16), k = try fixture(40, 8, seed: 32), v = try fixture(40, 8, seed: 334)
    let reference = try attentionReference(g, q, k, v, prefix: 0)
    let assets = try Dictionary(
        uniqueKeysWithValues: (3...5).map { count in
            (count, try Artifact.open(fixtures.appending(path: "pages-\(count).aimodel")))
        })
    let budget = try MemoryBudget(bytes: 8 * 8 * 8 * 5)
    let lead = try Lookahead(buildMS: 2, stepMS: 0.1)
    let owner = try ProgramStore(capacity: 3, parallelism: 1)
    for preference in [Preference.cpu, .gpu, .ane] {
        let session = try ProgramPages(
            attention: g, pageSize: 8, limit: 40, budget: budget, family: assets,
            preference: preference, store: owner, lead: lead)
        let first = try await session.prefill(
            query: q.taking(0..<14), key: k.taking(0..<14), value: v.taking(0..<14))
        #expect(try first.relativeError(to: reference.taking(0..<14)) < 1e-5)
        var used = Set<Int>()
        var worst = 0.0
        for i in 14..<40 {
            let count = i / 8 + 1
            if count >= 3 && i.isMultiple(of: 8) { _ = try await session.prepare(count).value }
            let old = await session.pageStorage()
            let step = try await session.decode(
                query: q.taking(i..<(i + 1)), key: k.taking(i..<(i + 1)),
                value: v.taking(i..<(i + 1)))
            let storage = await session.pageStorage()
            #expect(storage.starts(with: old))
            #expect(step.length == i + 1)
            if let actual = step.specialization {
                #expect(actual == count)
                used.insert(actual)
            } else {
                #expect(count == 2)
            }
            worst = try max(worst, step.output.relativeError(to: reference.taking(i..<(i + 1))))
        }
        print("Capacity handoff", preference, used.sorted(), "maximum relative L2", worst)
        #expect(worst < 0.005 && used == [3, 4, 5])
        #expect(budget.reserved == budget.limit)
        let row = try q.taking(0..<1), one = try k.taking(0..<1)
        await #expect(throws: AdaptiveError.self) { try await session.decode(query: row, key: one, value: one) }
        try await session.reset()
        #expect(budget.reserved == 0)
    }
}
