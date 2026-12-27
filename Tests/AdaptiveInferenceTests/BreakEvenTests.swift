import AdaptiveInference
import Testing

// Synthetic costs isolate graph accounting from the runtime scheduler.
private func comparePlacements(
    _ goal: Goal, uses: Int = 2, resident: Bool = false,
    loadMJ: Double? = 4, returnMJ: Double? = 4, splitOnly: Bool = false, available: Int = .max
) throws -> Dataflow.Ranking {
    let graph = try Dataflow(
        [
            .init("x", .input(TensorShape([1, 2]))),
            .init("a", .linear(channels: 2), inputs: ["x"]),
            .init("b", .activation, inputs: ["a"]),
        ], outputs: ["b"])
    let placements: [[String: Backend]] = [
        ["x": .accelerate, "a": .metal, "b": .accelerate],
        ["x": .accelerate, "a": .metal, "b": .metal],
        ["x": .accelerate, "a": .accelerate, "b": .accelerate],
    ]
    let costs: [String: [RouteEstimate.Stage]] = [
        "x": [.init(device: .accelerate, ms: 0, mj: 0)],
        "a": [
            .init(device: .accelerate, ms: 10, mj: 7, scratch: 16),
            .init(device: .metal, ms: 2, mj: 2, loadMS: 4, loadMJ: loadMJ),
        ],
        "b": [.init(device: .accelerate, ms: 2, mj: 5), .init(device: .metal, ms: 9, mj: 9)],
    ]
    return try graph.rank(
        splitOnly ? [placements[0]] : placements, costs: costs, goal: goal,
        uses: uses, resident: resident ? ["a"] : [], available: available
    ) { cut, _, _, bytes in
        if cut.source == "x" { return (1, 1, bytes) }
        return (2, returnMJ, bytes)
    }
}

@Test func splitMustCoverBothDirectionsAndColdSetup() throws {
    let rank = try comparePlacements(.performance)
    #expect(rank.wholeIndex == 2 && rank.candidates.map(\.index) == [0, 2, 1])
    let first = try #require(rank.candidates.first)
    let latency = try #require(first.comparison)
    #expect(first.isSplit && latency.coversTransfer)
    #expect(first.estimate.amortizedLoadMS == 2 && first.estimate.transferMS == 3)
    #expect(latency.score == 9 && latency.wholeScore == 12 && latency.improvement == 0.25)
    #expect(latency.transferBudgetMS == 6 && latency.transferBudgetMJ == nil)

    let energy = try comparePlacements(.energy)
    let split = try #require(energy.candidates.first { $0.isSplit })
    let cost = try #require(split.comparison)
    #expect(energy.wholeIndex == 2 && cost.score == 14 && cost.wholeScore == 12)
    #expect(split.estimate.executionMJ == 7 && split.estimate.amortizedLoadMJ == 2)
    #expect(split.estimate.transferMJ == 5 && cost.transferBudgetMJ == 3)
    #expect(cost.transferBudgetMS == nil && !cost.coversTransfer && cost.improvement < 0)

    let cold = try comparePlacements(.energy, uses: 1, loadMJ: 10)
    let over = try #require(cold.candidates.first { $0.isSplit }?.comparison)
    #expect(over.transferBudgetMJ == -5 && !over.coversTransfer)
}

@Test func inputBoundaryAloneDoesNotMakeAPlacementSplit() throws {
    let rank = try comparePlacements(.energy, resident: true, loadMJ: nil)
    // Both uniform choices cost 12 mJ. The earlier placement wins the tie.
    #expect(rank.wholeIndex == 1 && rank.objective == .energy)
    let whole = try #require(rank.candidates.first { $0.index == 1 })
    #expect(!whole.isSplit && whole.estimate.transferMJ == 1)
    #expect(whole.estimate.amortizedLoadMJ == 0 && whole.estimate.mj == 12)
    let split = try #require(rank.candidates.first { $0.isSplit }?.comparison)
    #expect(split.coversTransfer && split.improvement == 0 && split.transferBudgetMJ == 5)

    // Disqualify the faster whole route by its working set.
    let constrained = try comparePlacements(.performance, available: 24)
    #expect(constrained.excluded[2] != nil && constrained.wholeIndex == 1)
    #expect(constrained.candidates.first?.comparison?.wholeScore == 14)
}

@Test func balancedBudgetsHoldTheOtherTotalFixed() throws {
    let rank = try comparePlacements(.balanced)
    let split = try #require(rank.candidates.first { $0.isSplit }?.comparison)
    #expect(split.score == 126 && split.wholeScore == 144 && split.improvement == 0.125)
    let ms = try #require(split.transferBudgetMS)
    let mj = try #require(split.transferBudgetMJ)
    #expect(abs((6 + ms) * 14 - 144) < 1e-10)
    #expect((9 + mj) * 9 == 144)
}

@Test func missingEnergyFallsBackForAllAndMissingWholeDoesNotInventAGain() throws {
    for rank in [
        try comparePlacements(.energy, loadMJ: nil),
        try comparePlacements(.balanced, returnMJ: nil),
    ] {
        #expect(rank.objective == .performance && rank.wholeIndex == 2)
        let split = try #require(rank.candidates.first { $0.isSplit })
        #expect(split.estimate.mj == nil && split.comparison?.wholeScore == 12)
        #expect(rank.candidates.allSatisfy { $0.comparison?.transferBudgetMJ == nil })
    }
    let split = try comparePlacements(.performance, splitOnly: true)
    #expect(split.wholeIndex == nil && split.candidates.count == 1)
    #expect(split.candidates.first?.comparison == nil)
}
