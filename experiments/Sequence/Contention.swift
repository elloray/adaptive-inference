import AdaptiveInference
import Foundation

private struct Record: Encodable {
    let reserved: Int
    let route: String
    let declined: [String: String]
    let worst: Double
}

private struct SessionTest: Encodable {
    let plan: String
    let budget: Int
    let owner: String
    let slots: [String: Int]
    let enforced: Bool
    let results: [Record]
}

/// Exercise a real competing prefill, with a bounded application state budget.
/// No change to measured scores, device availability or the inference clock.
extension SequenceLab {
    static func compete(
        variants: [Recurrent.Variant], baseline: String, samples: [Features],
        planURL: URL, destination: URL
    ) async throws {
        let pool = try ProgramStore(capacity: variants.count)
        // The owner needs a single native, self-contained prefill. Keep that
        // real state resident while a separate request competes for storage.
        var candidates = [(String, SequenceSession.Contract, Program, Int)]()
        for v in variants where !v.contract.native.isEmpty && v.contract.retained.isEmpty {
            try v.artifact.summary.checkRecurrent(on: v.unit)
            let item = try await pool.open(
                v.artifact, preference: v.unit, required: [v.contract.prefill, v.contract.decode])
            let bytes = try item.program.stateBytes(for: v.contract.prefill)
            candidates.append((v.id, v.contract, item.program, bytes))
        }
        guard let owner = candidates.max(by: { $0.3 < $1.3 }), owner.3 > 0 else {
            throw AdaptiveError("no resident state for the contention study")
        }
        let budget = try MemoryBudget(bytes: owner.3)
        let session = try SequenceSession(program: owner.2, contract: owner.1, stateBudget: budget)
        let model = try await Recurrent(
            revision: "causal-layer-v1", baseline: baseline, variants: variants,
            store: pool, stateBudget: budget
        ) {
            RequestClass("layer", shape: [$0.features.n], expectedSteps: $0.steps)
        }
        try check(
            model.failures.isEmpty && model.stateBytes.values.allSatisfy { $0 <= budget.limit },
            "a candidate does not fit the free budget")
        let plan = try Calibration.load(from: planURL, identity: model.identity)
        let engine = try Adaptive.load(model: model, goal: .energy, calibration: plan)
        let sample = samples[1]
        var records = [Record]()
        var enforced = false
        for turn in 0..<7 {
            if turn == 1 {
                try await session.prefill(["x": samples[0].prompt])
                try check(budget.remaining == 0, "owner did not hold the state budget")
                let explicit = try Adaptive.load(model: model, mode: .fixed(owner.0))
                do { _ = try await explicit.run(.init(features: sample, steps: 16)) } catch AdmissionFailure
                    .insufficientMemory
                { enforced = true }
                try check(enforced, "explicit execution bypassed the state budget")
            } else if turn == 2 {
                try await session.reset()
            }
            let trace = Trace()
            let before = budget.reserved
            let result = try await engine.run(.init(features: sample, steps: 16, trace: trace))
            let receipt = result.receipt
            var values = trace.values.withLock { $0 }
            values.append(try sample.error(result.output.value, after: 16))
            try check(
                values.count == 17 && budget.reserved == before && receipt.decision.calibrated,
                "request leaked state or ignored its plan")
            let name = receipt.decision.route
            records.append(
                Record(reserved: before, route: name, declined: receipt.declined, worst: values.max() ?? 1))
            try check(before == 0 || model.stateBytes[name] == 0, "state budget exceeded")
        }
        try Evidence.save(
            SessionTest(
                plan: Evidence.digest(file: planURL), budget: budget.limit, owner: owner.0,
                slots: model.stateBytes, enforced: enforced, results: records), at: destination)
    }
}
