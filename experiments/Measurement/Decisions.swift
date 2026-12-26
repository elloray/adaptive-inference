import AdaptiveInference
import Foundation

extension Experiment {
    /// Recompute every automatic decision from observations available *before*
    /// that call. Warmup can alter the controller, so a trace without it cannot
    /// be used here. No audio, model files or measured device access are needed.
    static func verifyDecisions(_ evaluation: URL, plan source: URL) throws {
        let batch = try Evidence.read(Batch.self, at: evaluation)
        guard try batch.planDigest == Evidence.digest(file: source) else {
            throw AdaptiveError("wrong replay plan")
        }
        let plan = try Calibration.load(from: source, identity: batch.identity)
        var verified = 0
        var preparation = 0
        for window in batch.windows where ["frozen", "dynamic"].contains(window.trial.arm) {
            guard let warm = window.warmResults, warm.count == window.warmup, !warm.isEmpty else {
                throw AdaptiveError("missing warmup trace")
            }
            var control = try Scheduler(
                identity: plan.identity, baseline: plan.baseline, calibration: plan,
                adaptive: window.trial.arm == "dynamic")
            for row in warm + window.results {
                guard let request = row.request, let resources = row.resources,
                    let decision = row.decision, let ms = row.requestMS
                else {
                    throw AdaptiveError("incomplete observation")
                }
                let predicted = try control.choose(
                    request, goal: window.trial.goal, resources: resources,
                    resident: plan.qualified, allowed: plan.qualified)
                guard predicted.route == row.route,
                    try Evidence.data(predicted) == Evidence.data(decision)
                else {
                    throw AdaptiveError("controller decision changed")
                }
                let duration = control.observe(
                    predicted, for: request, ms: row.executionMS ?? ms,
                    work: VariableWork(units: row.tokens, elapsedMS: row.decodeMS))
                if batch.tracksPlacement == true { control.recordCompletion(predicted, for: request) }
                guard duration == row.feedbackMS else { throw AdaptiveError("feedback changed") }
            }
            preparation += warm.count
            verified += window.results.count
        }
        guard verified > 0 else { throw AdaptiveError("no decisions to check") }
        print("Verified \(verified) automatic decisions and \(preparation) warmup decisions")
    }
}
