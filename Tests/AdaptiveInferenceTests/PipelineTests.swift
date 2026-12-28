import Foundation
import CoreAI
import Testing
@testable import AdaptiveInference

@Test(.enabled(if: hasFixtures)) func enumerateCutsAndRejectBrokenEdges() async throws {
    let path = fixtures.appending(path: "pipeline")
    func read(_ name: String) throws -> [Float] {
        let data = try Data(contentsOf: path.appending(path: name + ".f32"))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    let package = try GraphFamily(at: path)
    let routes = Set(package.identity.routes.map(\.id))
    #expect(routes.count == 8)
    let family = try await FamilyWorkload(package, selected: routes, required: "whole", store: nil)
    #expect(family.failures["broken/cpu/cpu"] != nil)
    #expect(
        family.resident.isSuperset(of: ["whole", "two/cpu/cpu", "two/cpu/gpu", "two/gpu/cpu", "two/gpu/gpu"]))
    let x = try FunctionInput("classify", ["x": NDArray(read("input"), [1, 8, 7])])
    let reference = try Matrix(rows: 8, columns: 5, read("reference"))
    var accepted = Set<String>()
    for id in family.resident.sorted() {
        let y = try await family.execute(x, route: id)
        let actual = try Matrix(rows: 8, columns: 5, y.tensor("scores").values(Float.self, shape: [1, 8, 5]))
        let error = try actual.relativeError(to: reference)
        print("Fused / pipeline", id, error)
        if error < 0.005 { accepted.insert(id) }
        #expect(family.loading[id]?.count == (id == "whole" ? 1 : 2))
    }
    #expect(accepted.contains("whole"))
    let other = try FunctionInput("classify", ["x": NDArray(fixture(8, 7, seed: 4).elements, [1, 8, 7])])
    let examples = try CalibrationSet(examples: [x], qualification: [other], sequenceDigest: "held-apart")
    let plan = try await Calibrator.fit(
        family, sets: [examples], minimumMS: 2, warmupMS: 1,
        minimumWarmups: 1, excluded: family.failures
    ) {
        try TensorValues.equivalent($0, $1)
    }
    #expect(plan.qualified.isSubset(of: accepted))
    #expect(plan.qualified.contains("two/cpu/gpu") && plan.qualified.contains("two/gpu/cpu"))
    #expect(plan.failures["broken/cpu/cpu"] != nil)
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    try plan.save(at: root.appending(path: "plan.json"))
    let result = try await Adaptive.load(model: path, options: .init(plan: root.appending(path: "plan.json")))
        .call(x)
    let picked = result.receipt.decision
    #expect(picked.calibrated && plan.qualified.contains(picked.route))
    #expect(try TensorValues.equivalent(result.output, ["scores": NDArray(reference.elements, [1, 8, 5])]))
}

@Test func candidateCountIsBounded() throws {
    let ids: [Preference] = [.cpu, .system, .gpu, .ane]
    var parts: [GraphFamily.Pipeline.Part] = []
    for i in 0..<4 {
        parts.append(
            .init(
                asset: "model.aimodel", digest: "hash", entry: "f", units: ids,
                bindings: i == 0 ? nil : ["a": "x"]))
    }
    let definition = GraphFamily.Manifest(
        version: 1, function: "f", baseline: "r",
        variants: [
            .init(id: "r", asset: "model.aimodel", digest: "hash", entry: "ref", unit: .system)
        ], pipelines: [.init(id: "excess", stages: parts)])
    #expect(throws: AdaptiveError.self) { try GraphFamily.expand(definition) }
}

private func openPipeline(_ count: Int) -> GraphFamily.Manifest {
    let parts: [GraphFamily.Pipeline.Part] = (0..<count).map { index in
        .init(
            asset: "model.aimodel", digest: "hash", entry: "f", units: nil,
            bindings: index == 0 ? nil : ["a": "x"])
    }
    return .init(
        version: 1, function: "f", baseline: "r",
        variants: [.init(id: "r", asset: "model.aimodel", digest: "hash", entry: "ref", unit: nil)],
        pipelines: [.init(id: "path", stages: parts)])
}

@Test func inferCandidatesFromVisibleDevicesAndModelEdges() throws {
    let pair = openPipeline(2)
    let cpu = try GraphFamily.expand(pair, preferences: [.system, .cpu])
    #expect(
        cpu.map(\.id) == [
            "r", "r/cpu", "path/system/system", "path/system/cpu", "path/cpu/system", "path/cpu/cpu",
        ])
    let ids = try GraphFamily.expand(pair, preferences: [.cpu, .gpu, .system])
    #expect(ids.count == 12)
    #expect(ids.allSatisfy { !$0.id.contains("ane") })
    #expect(ids.contains { $0.id == "path/cpu/gpu" })
    let graph = openPipeline(16)
    let full = try GraphFamily.expand(graph, preferences: Set(Preference.allCases))
    #expect(full.count == 64)
    #expect(full.map(\.id) == (try GraphFamily.expand(graph, preferences: Set(Preference.allCases))).map(\.id))
    for unit in Preference.allCases {
        #expect(full.contains { $0.steps.count == 16 && $0.steps.allSatisfy { $0.unit == unit } })
    }
    let split = Array(repeating: Preference.ane, count: 8) + Array(repeating: Preference.gpu, count: 8)
    #expect(full.contains { $0.steps.map(\.unit) == split })
}

@Test func inferredRoutesNeverExceedExplicitPermissions() throws {
    let fixed = GraphFamily.Pipeline.Part(
        asset: "model.aimodel", digest: "hash", entry: "first", units: [.cpu], bindings: nil)
    let variable = GraphFamily.Pipeline.Part(
        asset: "model.aimodel", digest: "hash", entry: "next", units: nil, bindings: ["a": "x"])
    let sample = openPipeline(2)
    let definition = GraphFamily.Manifest(
        version: 1, function: "f", baseline: "r", variants: sample.variants,
        pipelines: [.init(id: "mix", stages: [fixed] + Array(repeating: variable, count: 15))])
    let actual = try GraphFamily.expand(definition, preferences: Set(Preference.allCases))
    #expect(actual.count <= 64)
    #expect(actual.filter { $0.id.hasPrefix("mix/") }.allSatisfy { $0.steps[0].unit == .cpu })
    let duplicates = GraphFamily.Manifest(
        version: 1, function: "f", baseline: "r",
        variants: sample.variants + [
            .init(id: "r/cpu", asset: "model.aimodel", digest: "hash", entry: "f", unit: .system)
        ], pipelines: nil)
    #expect(throws: AdaptiveError.self) {
        try GraphFamily.expand(duplicates, preferences: [.cpu, .system])
    }
}
