import Foundation
import CoreAI
import Synchronization
import Testing
@testable import AdaptiveInference

@Test(.enabled(if: hasFixtures)) func familyDispatch() async throws {
    let directory = fixtures.appending(path: "family")
    let package = try GraphFamily(at: directory)
    #expect(package.summaries.count == 3)
    #expect(throws: AdaptiveError.self) {
        try GraphFamily(at: directory, trustedDigest: "bad")
    }
    let store = try ProgramStore(capacity: 4)
    let names = Set(package.identity.routes.map(\.id))
    let work = try await FamilyWorkload(package, selected: names, required: "reference", store: store)
    #expect(work.failures.keys.sorted() == ["missing"])
    #expect(work.loading["n12"]?.first?.reuse == .memory)
    func sample(_ rows: Int, _ seed: Int) throws -> FunctionInput {
        let data = try fixture(rows, 7, seed: seed)
        return try FunctionInput("residual", ["x": NDArray(data.elements, [1, rows, 7])])
    }
    let sets = try [8, 12].map { n in
        try CalibrationSet(examples: [sample(n, 1)], qualification: [sample(n, 2)], sequenceDigest: "test-\(n)")
    }
    let plan = try await Calibrator.fit(
        work, sets: sets, minimumMS: 2, warmupMS: 1, minimumWarmups: 1,
        excluded: work.failures
    ) { try TensorValues.equivalent($0, $1) }
    #expect(plan.failures.keys.sorted() == ["bad-math", "missing"])
    #expect(plan.qualified == ["reference", "n8", "n12"])
    #expect(plan.observations.count == 12)
    for result in plan.observations where result.route != "reference" {
        #expect(result.request.shape == (result.route == "n8" ? [4, 1, 8, 7] : [4, 1, 12, 7]))
    }
    let path = try folder()
    defer { try? FileManager.default.removeItem(at: path) }
    let plans = PlanDirectory(path)
    try plans.install(plan)
    let options = LoadOptions(digest: package.identity.model, programStore: store, plans: plans)
    let session = try await Adaptive.load(model: directory, options: options)
    for n in [8, 12, 11] {
        let x = try sample(n, 77)
        let actual = try await session.call(x)
        let d = actual.receipt.decision
        let expected = try await work.execute(x, route: work.baseline)
        #expect(try TensorValues.equivalent(actual.output, expected))
        #expect(d.calibrated == (n != 11))
        #expect(d.route == "reference" || d.route == "n\(n)")
    }
    await #expect(throws: AdaptiveError.self) {
        try await Adaptive.load(model: directory, options: .init(plans: plans, mode: .fixed("missing")))
    }
    let fixed = try await Adaptive.load(model: directory, options: .init(plans: plans, mode: .fixed("n12")))
    let wrong = try sample(8, 3)
    await #expect(throws: AdaptiveError.self) { try await fixed.call(wrong) }
    let token = try await fixed.call(sample(12, 4))
    #expect(token.receipt.decision.route == "n12")
    #expect(token.receipt.energyMJ == nil)
    // The URL importer must forward application sensor readings. Counter
    // wrap, unavailable data, and non-finite readings are never a saving.
    let readings = Mutex<[Double?]>([4, 14, 30, 1, 1, .infinity, nil, 40])
    let sampled = try await Adaptive.load(
        model: directory, goal: .energy,
        options: .init(plans: plans, mode: .fixed("n12"), meter: { readings.withLock { $0.removeFirst() } }))
    for (i, expected) in ([10.0, nil, nil, nil] as [Double?]).enumerated() {
        let item = try await sampled.call(sample(12, i + 1))
        #expect(item.receipt.energyMJ == expected)
    }
}
