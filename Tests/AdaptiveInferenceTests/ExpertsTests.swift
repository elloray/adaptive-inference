import Foundation
import Testing
@testable import AdaptiveInference

@Test func expertDispatchAndPrefetch() async throws {
    let gpu = try MetalExecutor()
    let x = try Matrix(rows: 4, columns: 2, [2, 1, -1, 3, -2, -1, 4, 0])
    let gate = try Matrix(rows: 3, columns: 2, [1, 0, 0, 1, -1, -1])
    let weights = try (1...3).map { try Matrix(rows: 2, columns: 2, [Float($0), 0, 0, Float($0)]) }
    let layer = try ExpertLayer(gate: gate, k: 2, outputWidth: 2, slots: 2, placement: [.cpu, .gpu(gpu), .cpu])
    {
        weights[$0]
    }
    let result = try await layer.run(x)
    let scores = try naive(x, gate)
    var expected = [Float]()
    for row in 0..<x.rows {
        let indices = (0..<3).sorted { scores.elements[row * 3 + $0] > scores.elements[row * 3 + $1] }
        let a = expf(scores.elements[row * 3 + indices[0]])
        let b = expf(scores.elements[row * 3 + indices[1]])
        let coeff = (Float(indices[0] + 1) * a + Float(indices[1] + 1) * b) / (a + b)
        expected += [coeff * x.elements[row * 2], coeff * x.elements[row * 2 + 1]]
    }
    #expect(try result.result.relativeError(to: Matrix(rows: 4, columns: 2, expected)) < 1e-5)
    let warmed = try await layer.warmHottest(limit: 2)
    #expect(warmed.count == 2)
    let again = try await layer.run(x)
    #expect(again.result == result.result)
    #expect(again.used.values.contains(.memory))
    #expect(again.wallMS > again.mergeMS)
}
