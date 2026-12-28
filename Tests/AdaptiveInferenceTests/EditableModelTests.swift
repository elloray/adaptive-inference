import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private let residualManifest = """
    {"version":1,"inputWidth":2,"output":"out",
     "steps":[{"name":"out","op":"add","inputs":["p","input"]},
              {"name":"p","op":"projection","inputs":["input"],"weight":"w"}],
     "weights":{"w":{"rows":2,"columns":2,"values":[1,0,0,1]}}}
    """

private func editableInput(_ values: [Float] = [1, -2]) throws -> FunctionInput {
    try FunctionInput("forward", ["input": NDArray(values, [values.count / 2, 2])])
}

@Test func editablePackageUsesGraphEntryPoint() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let data = Data(residualManifest.utf8)
    try data.write(to: root.appending(path: EditableModel.filename))
    let plans = PlanDirectory(root.appending(path: "plans"))
    let options = LoadOptions(digest: Evidence.digest(data), plans: plans)
    let handle = try await Adaptive.load(model: root, goal: .energy, options: options)
    guard case .editable(let engine) = handle else {
        Issue.record("wrong importer")
        return
    }
    let model = engine.model
    #expect(model.parameterBytes == 16 && model.summary.outputWidth == 2)
    #expect(model.summary.peakLiveBytesPerRow == 24)
    #expect(model.summary.values.map(\.readers) == [2, 1, 0])
    #expect(model.summary.boundaryBytesPerRow["host"] == 0)
    if model.resident.contains("mps") { #expect(model.summary.boundaryBytesPerRow["mps"] == 16) }
    #expect(model.identity.routes == model.graph.identity.routes)
    #expect(model.identity.hardware == model.graph.identity.hardware)
    let item = try await handle.call(editableInput([1, -2, 4, 3]))
    let output = try TensorValues(item.output.tensor("out"))
    #expect(output.shape == [2, 2] && output.values == [2, -4, 8, 6])
    #expect(item.receipt.planSource == .baseline && item.receipt.decision.route == model.baseline)
    #expect(item.receipt.request == RequestClass("forward", shape: [2, 2]))
    #expect(item.receipt.decision.measuredGoal == nil && item.receipt.energyMJ == nil)
    let fixed = try await Adaptive.load(model: root, options: .init(plans: plans, mode: .fixed("host")))
    let pinned = try await fixed.call(editableInput())
    #expect(pinned.receipt.planSource == .fixed && pinned.receipt.decision.route == "host")
    for rejected in [
        LoadOptions(preference: .ane), LoadOptions(programIndexDigest: "external"),
        LoadOptions(budget: 15), LoadOptions(mode: .fixed("unknown")),
    ] {
        await #expect(throws: AdaptiveError.self) { try await Adaptive.load(model: root, options: rejected) }
    }
}

@Test func editableAttentionAndCallValidation() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let data = """
        {"version":1,"inputWidth":2,"weights":{},"output":"y",
         "steps":[{"name":"y","op":"silu","inputs":["a"]},
                  {"name":"a","op":"attention","inputs":["input","input","input"],
                   "attention":{"heads":1,"kvHeads":1,"width":2},"causal":true}]}
        """
    try Data(data.utf8).write(to: root.appending(path: EditableModel.filename))
    let model = try EditableModel(at: root)
    let result = try await model.execute(editableInput([0, 0, 1, 1]), route: model.baseline)
    let values = try result.tensor("y").values(Float.self)
    #expect(values.count == 4 && values.prefix(2).allSatisfy { $0 == 0 } && values[2] > 0)
    let x = try NDArray([Float(0), 0], [1, 2])
    let half = try NDArray([Float16(0), 0], [1, 2])
    let wide = try NDArray([Float(1), 2], [2, 1])
    for invalid in [
        FunctionInput("other", ["input": x]), FunctionInput("forward", ["input": x, "extra": x]),
        FunctionInput("forward", ["input": half]), FunctionInput("forward", ["input": wide]),
        try editableInput([Float](repeating: 0, count: 2 * (model.summary.maxRows + 1))),
    ] {
        #expect(throws: AdaptiveError.self) { try model.classify(invalid) }
    }
    await #expect(throws: AdaptiveError.self) {
        try await model.execute(editableInput([.nan, 1]), route: model.baseline)
    }
}

@Test func editableTrustCoversWeightsAndSteps() throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let path = root.appending(path: EditableModel.filename)
    try Data(residualManifest.utf8).write(to: path)
    let original = try EditableModel(at: root)
    for (old, new) in [("[1,0,0,1]", "[2,0,0,1]"), ("[\"p\",\"input\"]", "[\"p\",\"p\"]")] {
        try Data(residualManifest.replacingOccurrences(of: old, with: new).utf8).write(to: path)
        #expect(throws: AdaptiveError.self) {
            try EditableModel(at: root, trustedDigest: original.identity.model)
        }
        #expect(try EditableModel(at: root).identity.model != original.identity.model)
    }
    for (old, new) in [
        ("projection", "custom"), ("\"columns\":2", "\"columns\":3"), ("[1,0,0,1]", "[1e99,0,0,1]"),
        ("\"inputWidth\":2", "\"inputWidth\":65537"), ("[\"p\",\"input\"]", "[\"out\",\"input\"]"),
    ] {
        try Data(residualManifest.replacingOccurrences(of: old, with: new).utf8).write(to: path)
        #expect(throws: (any Error).self) { try EditableModel(at: root) }
    }
    let other = root.appending(path: "other.json")
    try Data(residualManifest.utf8).write(to: other)
    try FileManager.default.removeItem(at: path)
    try FileManager.default.createSymbolicLink(at: path, withDestinationURL: other)
    #expect(throws: AdaptiveError.self) { try EditableModel(at: root) }
}

private let editableSets = """
    [{"examples":[{"entry":"forward","inputs":{"input":{"dtype":"float32","shape":[1,2],"values":[1,2]}}}],
      "qualification":[{"entry":"forward","inputs":{"input":{"dtype":"float32","shape":[1,2],"values":[3,4]}}}]}]
    """

@Test func editableBundlesRemainOptionalAndBoundToModel() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    try Data(residualManifest.utf8).write(to: root.appending(path: EditableModel.filename))
    let digest = try EditableModel(at: root).identity.model
    let bundle = """
        {"version":1,"model":"\(digest)","batches":\(editableSets)}
        """
    let url = TuningInputs.sampleURL(for: root)
    try Data(bundle.utf8).write(to: url)
    guard case .graph(let sets) = try TuningInputs.bundled(for: root, digest: digest) else {
        Issue.record("expected graph samples")
        return
    }
    #expect(sets.count == 1)
    #expect(throws: AdaptiveError.self) { try TuningInputs.bundled(for: root, digest: "wrong") }
    let options = LoadOptions(plans: PlanDirectory(root.appending(path: "plans")), learning: .disabled)
    let model = try await Adaptive.load(model: root, options: options)
    let item = try await model.call(editableInput())
    #expect(item.receipt.planSource == .baseline)
    try Data(bundle.replacingOccurrences(of: "[3,4]", with: "[1,2]").utf8).write(to: url)
    #expect(throws: AdaptiveError.self) { try TuningInputs.bundled(for: root, digest: digest) }
}

@Test(.enabled(if: configuration["ADAPTIVE_TEST_LEARNING"] == "1"))
func editableExplicitCalibrationAndReload() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    try Data(residualManifest.utf8).write(to: root.appending(path: EditableModel.filename))
    let url = root.appending(path: "sets.json")
    try Data(editableSets.utf8).write(to: url)
    let samples = try TuningInputs.read(from: url, for: root)
    let plans = PlanDirectory(root.appending(path: "plans"))
    let options = LoadOptions(plans: plans, learning: .disabled)
    let plan = try await Adaptive.calibrate(model: root, samples: samples, options: options)
    try plans.install(plan)
    let model = try await Adaptive.load(model: root, goal: .energy, options: options)
    let hit = try await model.call(editableInput())
    #expect(hit.receipt.planSource == .cached && hit.receipt.decision.measuredGoal == .performance)
    let miss = try await model.call(editableInput([1, 2, 3, 4]))
    #expect(miss.receipt.decision.measuredGoal == nil && miss.receipt.decision.route == plan.baseline)
}
