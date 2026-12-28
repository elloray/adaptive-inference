import AdaptiveInference
import Foundation

/// Deliberately refuse one admission. Only the admission event is injected.
/// Every completed request executes the real model and is checked end to end.
private actor AdmissionExperiment: Workload {
    nonisolated let base: StudySubject
    nonisolated var identity: PlanIdentity { base.identity }
    nonisolated var baseline: String { base.baseline }
    nonisolated var resident: Set<String> { base.resident }
    nonisolated var availableRoutes: Set<String> { base.availableRoutes }
    private var blocked: String?
    private(set) var submissions = 0

    init(_ base: StudySubject) { self.base = base }
    func deny(_ route: String?) { blocked = route }
    nonisolated func classify(_ input: Waveform) throws -> RequestClass { try base.classify(input) }
    nonisolated func variableWork(_ output: Transcript) -> VariableWork? { base.variableWork(output) }
    func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        if route == blocked { throw AdmissionFailure.insufficientMemory }
        try await base.admit(request, route: route, resources: resources)
    }
    func execute(_ input: Waveform, route: String) async throws -> Transcript {
        submissions += 1
        return try await base.execute(input, route: route)
    }
}

private struct ReplayEvidence: Encodable {
    let injection: String
    let clip: Int
    let ids: String
    let sequenceDigest: String?
    let forcedRejected: Bool
    let submissions: Int
    let receipts: [Receipt]
}

extension Experiment {
    static func replay(
        _ runner: SpeechRunner, clip: Clip, plan: URL, destination: URL, qualified: Bool
    ) async throws {
        let baseline = SpeechRoute(encoder: .system, decoder: runner.decoderPreference)
        let workload = try StudySubject(
            SpeechWorkload(
                runner: runner,
                candidates: SpeechRoute.candidates(decoder: runner.decoderPreference).filter {
                    qualified || $0.prefill != .overlap
                },
                baseline: baseline), qualified: qualified)
        let evidence = try Calibration.load(from: plan, identity: workload.identity)
        let expected = try await runner.transcribe(
            clip.waveform, encoder: baseline.encoder, prefill: baseline.prefill)
        let task = AdmissionExperiment(workload)
        let live = try Adaptive.load(model: task, goal: .performance, mode: .dynamic, calibration: evidence)
        var receipts = [Receipt]()
        let first = try await live.run(clip.waveform)
        guard first.receipt.decision.calibrated, first.output.tokens == expected.tokens,
            first.output.stopToken == expected.stopToken
        else {
            throw AdaptiveError("need a correctly calibrated request")
        }
        let preferred = first.receipt.decision.route
        receipts.append(first.receipt)
        await task.deny(preferred)
        let fixed = try Adaptive.load(model: task, goal: .performance, mode: .fixed(preferred))
        do {
            _ = try await fixed.run(clip.waveform)
            throw AdaptiveError("explicit override was silently changed")
        } catch AdmissionFailure.insufficientMemory {}
        for step in 0..<6 {
            if step == 1 { await task.deny(nil) }
            let item = try await live.run(clip.waveform)
            guard item.output.tokens == expected.tokens, item.output.stopToken == expected.stopToken,
                item.receipt.decision.calibrated, evidence.qualified.contains(item.receipt.decision.route)
            else {
                throw AdaptiveError("reselected path changed output or was not qualified")
            }
            if step < 4 && (item.receipt.decision.route == preferred || item.receipt.declined[preferred] == nil)
            {
                throw AdaptiveError("missing admission backoff")
            }
            receipts.append(item.receipt)
        }
        let submissions = await task.submissions
        guard submissions == receipts.count else { throw AdaptiveError("an inference was replayed") }
        let data = ReplayEvidence(
            injection: "pre-submit refusal followed by release", clip: clip.id,
            ids: fingerprint(expected.tokens),
            sequenceDigest: qualified ? fingerprint(expected.tokens + [expected.stopToken]) : nil,
            forcedRejected: true, submissions: submissions,
            receipts: receipts)
        try Evidence.save(data, at: destination)
        print("Controlled admission, real transcriptions:", receipts.map { $0.decision.route })
    }
}
