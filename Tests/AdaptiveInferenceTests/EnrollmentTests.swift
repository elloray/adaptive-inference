import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private func sampleFile(_ root: URL, model: String, rows: String) throws {
    let source = TuningInputs.sampleURL(for: root)
    try Data(#"{"version":1,"model":"\#(model)","batches":\#(rows)}"#.utf8).write(to: source)
}

private let promptBatch = """
    [{"examples":[{"tokens":[3,7,9],"maximum":2}],
      "qualification":[{"tokens":[4,8,2],"maximum":2}]}]
    """

@Test func automaticEnrollmentPrecedenceAndIsolation() async throws {
    let base = try folder()
    defer { try? FileManager.default.removeItem(at: base) }
    let identity = try mockIdentity()
    let plans = PlanDirectory(base.appending(path: "plans"))
    let session = LocalLearning()
    let options = LoadOptions(plans: plans, learning: .local(session))
    func attempt(
        _ mode: ExecutionMode = .dynamic, pressure: Int = 1, _ settings: LoadOptions? = nil
    ) async throws -> PlanSource {
        try await (settings ?? options).enroll(
            base, identity: identity, baseline: "a", mode: mode,
            resources: simulated(identity.hardware, pressure: pressure)
        ) { _ in
            Issue.record("unexpected sweep")
            throw AdaptiveError("no measurements")
        }.source
    }
    #expect(try await attempt(.fixed("a")) == .fixed)
    #expect(try await attempt(.frozen) == .baseline)
    #expect(try await attempt() == .collecting)
    #expect(!FileManager.default.fileExists(atPath: plans.root.path))
    try sampleFile(base, model: "different", rows: promptBatch)
    #expect(try await attempt() == .invalidSamples)
    try sampleFile(base, model: identity.model, rows: promptBatch)
    #expect(try await attempt(pressure: 2) == .deferred)
    #expect(try await attempt(.dynamic, pressure: 1, .init(plans: plans, learning: .disabled)) == .baseline)
    let held = try FileLock(plans.path(for: identity).appendingPathExtension("lock"))
    #expect(try await attempt() == .deferred)
    withExtendedLifetime(held) {}
    let noFile = base.appending(path: "missing-plan")
    await #expect(throws: (any Error).self) {
        try await attempt(.dynamic, pressure: 1, .init(plan: noFile, plans: plans))
    }
}

@Test func automaticEnrollmentRequiresIndependentMaterializedInputs() throws {
    let base = try folder()
    defer { try? FileManager.default.removeItem(at: base) }
    let directory = base.appending(path: "one.aimodel")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    let url = TuningInputs.sampleURL(for: directory)
    #expect(url.lastPathComponent == "one.aimodel.samples.json")
    #expect(url.deletingLastPathComponent().path == base.path)
    let sameAtRuntime = """
        [{"examples":[{"entry":"f","inputs":{"x":{"dtype":"float16","shape":[1],"values":[1.00001]}}}],
        "qualification":[{"entry":"f","inputs":{"x":{"dtype":"float16","shape":[1],"values":[1.00002]}}}]}]
        """
    try sampleFile(directory, model: "m", rows: sameAtRuntime)
    #expect(throws: AdaptiveError.self) { try TuningInputs.bundled(for: directory, digest: "m") }
    try sampleFile(directory, model: "m", rows: sameAtRuntime.replacingOccurrences(of: "1.00002", with: "2"))
    guard case .graph(let sets) = try TuningInputs.bundled(for: directory, digest: "m") else {
        Issue.record("wrong sample kind")
        return
    }
    #expect(sets.count == 1)
    #expect(try sets[0].qualification[0].tensors.tensor("x").values(Float16.self) == [2])
    let another = base.appending(path: "other.aimodel")
    try FileManager.default.createSymbolicLink(
        at: TuningInputs.sampleURL(for: another), withDestinationURL: url)
    #expect(throws: AdaptiveError.self) { try TuningInputs.bundled(for: another, digest: "m") }
}

@Test func automaticEnrollmentRestrictsAudioPaths() throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    try Data().write(to: root.appending(path: "echo-model.json"))
    try Data([1]).write(to: root.appending(path: "target.wav"))
    try FileManager.default.createSymbolicLink(
        at: root.appending(path: "linked.wav"), withDestinationURL: root.appending(path: "target.wav"))
    for name in ["/private.wav", "../private.wav", "linked.wav"] {
        try sampleFile(root, model: "m", rows: #"[{"examples":["\#(name)"],"qualification":["other.wav"]}]"#)
        do {
            _ = try TuningInputs.bundled(for: root, digest: "m")
            Issue.record("unsafe path")
        } catch let error as AdaptiveError {
            #expect(
                error.description
                    == (name == "linked.wav" ? "package contains a symlink" : "unsafe package path"))
        }
    }
}

@Test func automaticEnrollmentPublishesOnceAndDoesNotSavePrivateDiagnostics() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let identity = try mockIdentity()
    let plans = PlanDirectory(root.appending(path: "bank"))
    let learner = LocalLearning()
    let options = LoadOptions(plans: plans, learning: .local(learner))
    let safe = simulated(identity.hardware)
    try sampleFile(root, model: identity.model, rows: promptBatch)
    let initPlan = try await options.enroll(
        root, identity: identity, baseline: "a", mode: .dynamic, resources: safe
    ) { inputs in
        guard case .text(let sets) = inputs else { throw AdaptiveError("wrong input") }
        #expect(sets.first?.examples.first?.tokens == [3, 7, 9])
        return try table(records("a", [10, 10, 10]), [], failures: ["b": "private text from native error"])
    }
    #expect(initPlan.source == .bundled)
    #expect(initPlan.collector == nil)
    #expect(initPlan.plan?.qualified == ["a"])
    let path = try plans.path(for: identity)
    let bytes = try String(contentsOf: path, encoding: .utf8)
    #expect(!bytes.contains("private") && !bytes.contains("tokens"))
    try Data("invalid".utf8).write(to: TuningInputs.sampleURL(for: root))
    let reload = try await options.enroll(
        root, identity: identity, baseline: "a", mode: .dynamic, resources: safe
    ) { _ in throw AdaptiveError("cached plan should win") }
    #expect(reload.source == .cached)
    try Data("broken".utf8).write(to: path)
    let broken = try await options.enroll(
        root, identity: identity, baseline: "a", mode: .dynamic, resources: safe
    ) { _ in throw AdaptiveError("invalid input") }
    #expect(broken.source == .invalidSamples)
    try sampleFile(root, model: identity.model, rows: promptBatch)
    await #expect(throws: CancellationError.self) {
        try await options.enroll(root, identity: identity, baseline: "a", mode: .dynamic, resources: safe) {
            _ in throw CancellationError()
        }
    }
    let rejected = try await options.enroll(
        root, identity: identity, baseline: "a", mode: .dynamic, resources: safe
    ) { _ in throw AdaptiveError("failed calibration") }
    #expect(rejected.source == .calibrationFailed && rejected.plan == nil)
    #expect(try plans.load(for: identity) == nil)
}

@Test func automaticEnrollmentLimitsRetentionAndBindsToModel() async throws {
    let first = try mockIdentity()
    let other = try mockIdentity("other")
    let sample = LearningSample.text(Prompt([11, 12], maximum: 3))
    let second = LearningSample.text(Prompt([11, 13], maximum: 3))
    let collector = LocalLearning(maximumBytes: 32)
    await collector.record(sample, request: forward, identity: first)
    await collector.record(sample, request: forward, identity: first)
    await collector.record(second, request: forward, identity: other)
    #expect(await collector.retainedBytes == 16)
    #expect(await !collector.ready)
    await collector.record(second, request: forward, identity: first)
    #expect(await collector.ready)
    #expect(try await collector.take(for: other) == nil)
    guard case .text(let sets) = try await collector.take(for: first) else {
        Issue.record("missing local examples")
        return
    }
    #expect(sets.first?.examples[0].tokens == [11, 12])
    #expect(sets.first?.qualification[0].tokens == [11, 13])
    #expect(sets.first?.digest != Prompt([11, 12], maximum: 3).sampleDigest)
    #expect(await collector.retainedBytes == 0)
    #expect(await !collector.accepts(first))
    let small = LocalLearning(maximumBytes: 4)
    await small.record(sample, request: forward, identity: first)
    #expect(await small.retainedBytes == 0)
    let cancelled = LocalLearning()
    await cancelled.record(sample, request: forward, identity: first)
    await cancelled.stop()
    await cancelled.record(second, request: forward, identity: first)
    #expect(await cancelled.retainedBytes == 0)
}

@Test(.enabled(if: hasFixtures)) func automaticEnrollmentRequiresOptInAndSuccessfulRequests() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let path = fixtures.appending(path: "family")
    let plans = PlanDirectory(root)
    let settings = LoadOptions(plans: plans)
    let first = try await Adaptive.load(model: path, goal: .energy, options: settings)
    func input(_ v: Float) throws -> FunctionInput {
        try FunctionInput("residual", ["x": NDArray([Float](repeating: v, count: 56), [1, 8, 7])])
    }
    let a = try await first.call(input(0.1))
    #expect(a.receipt.planSource == .baseline)
    #expect(!a.receipt.decision.calibrated)
    let local = LocalLearning()
    let options = LoadOptions(plans: plans, learning: .local(local))
    let handle = try await Adaptive.load(model: path, goal: .performance, options: options)
    await #expect(throws: AdaptiveError.self) { try await handle.call(FunctionInput("none", [:])) }
    #expect(await local.retainedBytes == 0)
    for _ in 0..<2 {
        let b = try await handle.call(input(0.1))
        #expect(b.receipt.planSource == .collecting)
        #expect(try TensorValues.equivalent(a.output, b.output))
    }
    #expect(await !local.ready)
    _ = try await handle.call(input(0.2))
    #expect(await local.ready)
    #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).isEmpty)
    await local.stop()
}

/// Uses full production calibration windows. Run separately from fast tests.
@Test(.enabled(if: hasFixtures && configuration["ADAPTIVE_TEST_LEARNING"] == "1"))
func automaticEnrollmentFromLocalPairs() async throws {
    let path = fixtures.appending(path: "family")
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let plans = PlanDirectory(root)
    let collector = LocalLearning()
    let options = LoadOptions(plans: plans, learning: .local(collector))
    func input(_ n: Int, _ seed: Int) throws -> FunctionInput {
        let data = try fixture(n, 7, seed: seed)
        return try FunctionInput("residual", ["x": NDArray(data.elements, [1, n, 7])])
    }
    let first = try await Adaptive.load(model: path, goal: .energy, options: options)
    let a = try input(8, 1)
    let b = try input(8, 2)
    for x in [a, b] {
        let item = try await first.call(x)
        #expect(item.receipt.planSource == .collecting && !item.receipt.decision.calibrated)
        #expect(item.receipt.decision.route == "reference")
    }
    #expect(await collector.ready)
    let second = try await Adaptive.load(model: path, goal: .energy, options: options)
    #expect(await collector.retainedBytes == 0)
    guard case .family(let engine) = second else { throw AdaptiveError("wrong handle") }
    let saved = try #require(try plans.load(for: engine.model.identity))
    #expect(saved.qualified == ["reference", "n8"])
    #expect(saved.failures.keys.sorted() == ["bad-math", "missing"])
    #expect(saved.observations.count == 6)
    let bytes = try String(contentsOf: plans.path(for: engine.model.identity), encoding: .utf8)
    for sample in [a, b] {
        let key = try sample.sampleDigest()
        #expect(!bytes.contains(key))
    }
    let x = try input(8, 3)
    let original = try await first.call(x)
    let warmed = try await second.call(x)
    #expect(original.receipt.decision.route == "reference")
    #expect(warmed.receipt.planSource == .local)
    #expect(!warmed.receipt.decision.calibrated && warmed.receipt.decision.objective == .performance)
    #expect(try TensorValues.equivalent(warmed.output, original.output))
    let third = try await Adaptive.load(model: path, goal: .performance, options: .init(plans: plans))
    let measured = try await third.call(x)
    #expect(measured.receipt.planSource == .cached && measured.receipt.decision.calibrated)
    #expect(try TensorValues.equivalent(measured.output, original.output))
    let unknown = try await third.call(input(11, 4))
    #expect(!unknown.receipt.decision.calibrated && unknown.receipt.decision.route == "reference")
    #expect(await collector.retainedBytes == 0)
    if let folder = configuration["ADAPTIVE_LEARNING_EVIDENCE"] {
        let destination = URL(fileURLWithPath: folder)
        try saved.save(at: destination.appending(path: "plan.json"))
        try Evidence.save(
            [original.receipt, warmed.receipt, measured.receipt, unknown.receipt],
            at: destination.appending(path: "receipts.json"))
    }
}
