import Foundation
import Testing
@testable import AdaptiveInference

@Test func encodedErrorThreshold() throws {
    #expect(try SpeechWorkload.relativeError([1, 0], [1, 0]) == 0)
    #expect(try SpeechWorkload.relativeError([0, 0], [0, 0]) == 0)
    #expect(try SpeechWorkload.relativeError([1, 0.008], [1, 0]) >= 0.005)
    #expect(try SpeechWorkload.relativeError([1, 0.002], [1, 0]) < 0.005)
    #expect(throws: AdaptiveError.self) { try SpeechWorkload.relativeError([.nan], [1]) }
    #expect(throws: AdaptiveError.self) { try SpeechWorkload.relativeError([1], [1, 2]) }
}

/// Opt-in integration test. Reuse an existing model and two user-supplied,
/// independent utterances. No audio, token IDs or text are printed.
@Test(.enabled(if: configuration["ADAPTIVE_SPEECH_MODEL"] != nil))
func interleavedSpeechRequests() async throws {
    func file(_ key: String) throws -> URL {
        URL(fileURLWithPath: try #require(configuration["ADAPTIVE_SPEECH_" + key]))
    }
    let pin: String = try #require(configuration["ADAPTIVE_SPEECH_PIN"])
    let package = try QwenASR(at: file("MODEL"), trustedDigest: pin)
    let a = try Waveform(url: file("FIRST")), b = try Waveform(url: file("SECOND"))
    let directory = try folder()
    defer { try? FileManager.default.removeItem(at: directory) }
    let store = try ProgramStore(capacity: 3)
    let options = LoadOptions(programStore: store, plans: PlanDirectory(directory), preference: .ane)
    let production = try SpeechWorkload.identity(for: package, routes: SpeechRoute.candidates(decoder: .ane))
    let old = try PlanIdentity(
        model: production.model, revision: "speech-v1", routes: production.routes, hardware: production.hardware
    )
    let ref = SpeechRoute(encoder: .system, decoder: .ane).id
    let records = (0..<3).map {
        RequestMeasurement(
            ref, request: SpeechWorkload.shape(a), round: $0, sequence: "r\($0)", ms: 1, correct: true)
    }
    let legacy = try Calibration(identity: old, observations: records, rounds: 3, baseline: ref)
    let legacyFile = try options.plans.install(legacy)
    #expect(try options.plans.load(for: production) == nil)
    var stale = options
    stale.plan = legacyFile
    await #expect(throws: AdaptiveError.self) {
        try await Adaptive.loadSpeech(package, goal: .energy, options: stale)
    }
    #expect(try options.plans.load(for: old) != nil)
    let first = try await Adaptive.loadSpeech(package, goal: .energy, options: options)
    let second = try await Adaptive.loadSpeech(package, goal: .performance, options: options)
    #expect(first.model.decoderLoading?.reuse == .prepared)
    #expect(second.model.decoderLoading?.reuse == .memory)
    #expect(second.model.encoderLoading[.system]?.reuse == .memory)
    let bytes = first.model.stateBytes
    #expect(bytes > 0)
    let budget = try MemoryBudget(bytes: bytes)
    var bounded = options
    bounded.stateBudget = budget
    let third = try await Adaptive.loadSpeech(package, goal: .energy, options: bounded)
    do {
        let other = try budget.reserve(1)
        defer { withExtendedLifetime(other) {} }
        await #expect(throws: AdmissionFailure.self) { try await third.run(a) }
    }
    #expect(budget.remaining == bytes)
    let expectedA = try await first.run(a)
    let expectedB = try await first.run(b)
    #expect(expectedA.output.tokens != expectedB.output.tokens)
    #expect(try await third.run(a).output.tokens == expectedA.output.tokens)
    #expect(budget.reserved == 0)
    async let left = first.run(a)
    async let right = second.run(b)
    let (one, two) = try await (left, right)
    #expect(one.output.tokens == expectedA.output.tokens)
    #expect(two.output.tokens == expectedB.output.tokens)
    #expect(!one.receipt.decision.calibrated && !two.receipt.decision.calibrated)
    #expect(one.receipt.decision.route == first.model.baseline)
    #expect(two.receipt.decision.route == second.model.baseline)
    let optimized = SpeechRoute(encoder: .system, decoder: .ane, prefill: .overlap)
    var fixed = options
    fixed.mode = .fixed(optimized.id)
    let pipelined = try await Adaptive.loadSpeech(package, goal: .performance, options: fixed)
    async let replayA = pipelined.run(a)
    async let replayB = pipelined.run(b)
    let (a2, b2) = try await (replayA, replayB)
    for (expected, actual) in [(expectedA, a2), (expectedB, b2)] {
        #expect(expected.output.tokens == actual.output.tokens)
        #expect(expected.output.stopToken == actual.output.stopToken)
        #expect(actual.output.overlapMS >= 0 && actual.output.overlapMS <= actual.output.encoderMS)
        #expect(actual.receipt.decision.route == optimized.id)
    }
    print("Shared speech programs, independent states, matching sequential and concurrent outputs")
    if let source = configuration["ADAPTIVE_SPEECH_CORPUS"] {
        let runner = try await SpeechRunner(
            package, encoders: Set(Preference.allCases), decoder: .ane, store: store)
        try await checkEmbeddings(runner, file: URL(fileURLWithPath: source))
    }
}
