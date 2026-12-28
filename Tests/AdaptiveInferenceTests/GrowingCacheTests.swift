import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

/// A native Core AI asset with two different cache axes, arbitrary link
/// names and no stateShapes. No fixture or model generation at test time.
@Test(.enabled(if: configuration["ADAPTIVE_GROWING_MODEL"] != nil))
func growingAttentionKeepsEveryTokenAcrossTwoPreferenceChanges() async throws {
    let path = try #require(configuration["ADAPTIVE_GROWING_MODEL"])
    let asset = try Artifact.open(URL(fileURLWithPath: path))
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let store = try ProgramStore()
    let handle = try await Adaptive.load(
        model: asset.url, options: .init(programStore: store, plans: PlanDirectory(dir)))
    guard case .graph(let engine) = handle else { Issue.record("expected an asset"); return }
    let contract = try #require(engine.model.sequenceContract)
    #expect(contract.stateShapes.isEmpty && contract.links.count == 2)
    let automatic = try handle.stream()
    let reference = try engine.model.stateOwner()
    let cpu = try await store.open(asset, preference: .cpu).program
    let pool = engine.model.stateBudget
    let switched = try SequenceSession(program: reference, contract: contract, stateBudget: pool)
    let transfer = try ProgramTransfer(reference: reference, candidate: cpu, contract: contract, budget: pool)

    func shapes(_ count: Int) -> [String: [Int]] {
        ["a": [1, 4, count], "b": [1, count, 4]]
    }
    func row(_ n: Int) -> [Float] {
        (0..<4).map { channel in Float((n * 7 + channel * 11) % 31 - 15) / 16 }
    }
    // Independent scalar dot products, key-axis softmax and V = 2X.
    func attention(_ history: [[Float]], query: [Float]) throws -> [String: NDArray] {
        var scores = [Double]()
        for key in history {
            var dot = 0.0
            for i in 0..<4 { dot += Double(key[i]) * Double(query[i]) }
            scores.append(dot * 0.5)
        }
        let maximum = try #require(scores.max())
        let weights = scores.map { exp($0 - maximum) }
        let sum = weights.reduce(0, +)
        var y = [Double](repeating: 0, count: 4)
        for (i, token) in history.enumerated() {
            for j in 0..<4 { y[j] += 2 * Double(token[j]) * weights[i] / sum }
        }
        return ["y": try NDArray(y.map { Float($0) }, [1, 1, 4])]
    }

    // Exercise repeated automatic requests and prompt replacement. A
    // faster alternate is never required for this correctness comparison.
    for turn in 0..<5 {
        let prompt = turn == 4 ? 5 : 3
        var history = (0..<prompt).map { row($0 + turn) }
        let values = history.flatMap { $0 }
        let x = try NDArray(values, [1, prompt, 4])
        let first = try await automatic.prefill(["x": x])
        let other = try await switched.prefill(["x": x])
        #expect(try ProgramResponse.matches(first, other))
        #expect(try first.tensor("y").values(Float.self) == values.map { 3 * $0 })
        #expect(automatic.dynamicStateShapes == shapes(prompt))
        for i in 0..<12 {
            let count = history.count
            if i == 3 || i == 9 {
                let bytes = try await switched.transferForProbe(
                    transfer, resources: .current(), nextState: shapes(count + 1))
                #expect(bytes == count * 2 * 4 * MemoryLayout<Float>.stride)
                #expect(switched.preference == (i == 3 ? .cpu : reference.preference))
            }
            let next = row(count + turn)
            let token = try NDArray(next, [1, 1, 4])
            let result = try await automatic.decode(["x": token])
            let resumed = try await switched.decode(["x": token])
            history.append(next)
            let expected = try attention(history, query: next)
            #expect(try ProgramResponse.matches(result, expected))
            #expect(try ProgramResponse.matches(resumed, expected))
            #expect(automatic.dynamicStateShapes == shapes(count + 1))
            #expect(switched.dynamicStateShapes == shapes(count + 1))
        }
    }
    try await automatic.reset()
    try await switched.reset()
    #expect(pool.reserved == 0)
}
