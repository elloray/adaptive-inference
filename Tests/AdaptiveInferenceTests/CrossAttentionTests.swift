import Testing
@testable import AdaptiveInference

@Test func requestScopedCrossAttention() async throws {
    let source = try fixture(14, 9, seed: 1), other = try fixture(14, 9, seed: 2)
    let attention = try Attention(heads: 6, kvHeads: 2, width: 3)
    let key = try fixture(6, 9, seed: 5), value = try fixture(6, 9, seed: 8)
    let valid = [7, 5]
    let memory = try MemoryBudget(bytes: 2 * 14 * 6 * 4 * 2)
    for (device, fused) in [(ProjectionDevice.cpu, false), (.cpu, true), (.gpu(try MetalExecutor()), true)] {
        let first = try CrossAttentionMemory(
            source: source, attention: attention, keyWeights: key, valueWeights: value,
            batch: 2, validKeys: valid, device: device, fused: fused, budget: memory)
        let second = try CrossAttentionMemory(
            source: other, attention: attention, keyWeights: key, valueWeights: value,
            batch: 2, validKeys: valid, device: device, fused: fused, budget: memory)
        #expect(memory.reserved == first.bytes + second.bytes)
        #expect(throws: AdmissionFailure.self) {
            try CrossAttentionMemory(
                source: source, attention: attention, keyWeights: key, valueWeights: value, budget: memory)
        }
        for i in [3, 1, 1, 5] {
            let query = try fixture(i * 2, 18, seed: 10 + i)
            for (bank, x) in [(first, source), (second, other)] {
                let y = try bank.evaluate(
                    query, strategy: .init(heads: .groups(2), tile: 2, fourDimensional: true))
                let ref = try attentionReference(
                    attention, query, naive(x, key), naive(x, value), batch: 2, valid: valid)
                #expect(try y.relativeError(to: ref) < 1e-5)
            }
        }
        let changed = try fixture(6, 9, seed: 6)
        let updated = try CrossAttentionMemory(
            source: source, attention: attention, keyWeights: changed,
            valueWeights: value, batch: 2, validKeys: valid)
        let query = try fixture(2, 18, seed: 72)
        #expect(try updated.evaluate(query) != first.evaluate(query))
    }
    #expect(memory.reserved == 0)
}
