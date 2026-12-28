import CoreAI
import CoreML
import Foundation
import Testing
@testable import AdaptiveInference

@Test func coreMLDirectAndBorrowedCompiledAssets() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let spec = dir.appending(path: "Scalar.mlmodel")
    let region = TensorRegion(
        input: "a", output: "b", inputWidth: 2, outputWidth: 2, steps: [.init("b", .relu, inputs: ["a"])],
        weights: [:], widths: ["a": 2, "b": 2])
    let bytes = try ANEGraph.encode(region, rows: 2, fused: false)
    try bytes.write(to: spec)
    let digest = Evidence.digest(bytes)
    let report = try await Adaptive.inspectCoreML(model: spec, options: .init(digest: digest))
    #expect(report.digest == digest && report.interface.states.isEmpty)
    #expect(report.interface.inputs.map(\.name) == ["x"])
    #expect(report.interface.outputs.map(\.name) == ["y"])
    #expect(report.candidates.contains { $0.id == "cpu" })
    #expect(TuningInputs.sampleURL(for: spec).lastPathComponent == "Scalar.mlmodel.samples.json")
    await #expect(throws: AdaptiveError.self) {
        try await Adaptive.load(model: spec, options: .init(digest: digest + "x"))
    }
    await #expect(throws: AdaptiveError.self) {
        try await Adaptive.load(model: spec, options: .init(budget: bytes.count - 1))
    }

    let compiled = try await MLModel.compileModel(at: spec)
    defer { try? FileManager.default.removeItem(at: compiled) }
    for url in [spec, compiled] {
        let handle = try await Adaptive.load(model: url, goal: .energy, options: .init(preference: .cpu))
        #expect(handle.coreMLInterface == report.interface)
        #expect(throws: AdaptiveError.self) { try handle.coreMLSession() }
        let x = try NDArray([Float(2), -4, 5, -1], [1, 2, 1, 2])
        let item = try await handle.call(FunctionInput("main", ["x": x]))
        let inferred = try await handle.call(["x": x])
        #expect(try TensorValues.equivalent(inferred.output, item.output))
        #expect(throws: AdaptiveError.self) { try handle.stream() }
        let y = try item.output.tensor("y").values(Float.self)
        #expect(y == [2, 0, 5, 0])
        #expect(item.receipt.decision.route == "cpu" && item.receipt.planSource == .fixed)
        #expect(item.receipt.residency == nil)
        await #expect(throws: AdaptiveError.self) { try await handle.call(FunctionInput("unknown", ["x": x])) }
        await #expect(throws: AdaptiveError.self) { try await handle.call(FunctionInput("main", ["wrong": x])) }
        await #expect(throws: AdaptiveError.self) {
            try await handle.call(FunctionInput("main", ["x": NDArray([Float(1), 2], [1, 2])]))
        }
        await #expect(throws: AdaptiveError.self) {
            try await handle.call(FunctionInput("main", ["x": NDArray([Int32(1), 2, 3, 4], x.shape)]))
        }
        await #expect(throws: AdaptiveError.self) {
            try await handle.call(.recurrent(prefill: ["x": x], decode: []))
        }
    }
    #expect(FileManager.default.fileExists(atPath: compiled.path))
    #expect(try Data(contentsOf: spec) == bytes)
}

// A self-contained, one-element FP16 accumulator. Tags follow the public
// Core ML protobufs at apple/coremltools a207b1a (Model, FeatureTypes, MIL).
// The only shared test helpers are the three protobuf wire primitives.
private func accumulatorPackage(in dir: URL) throws -> URL {
    let int = ONNXWire.int, field = ONNXWire.bytes, text = ONNXWire.text
    let array = int(1, 1) + int(2, 65552)
    let ordinary = field(3, field(5, array))
    let state = field(3, field(8, field(1, array)))
    var ports = field(1, text(1, "x") + ordinary)
    ports += field(10, text(1, "y") + ordinary)
    ports += field(13, text(1, "memory") + state)

    let dim = field(3, field(1, int(1, 1)))
    let tensor = field(1, int(1, 10) + int(2, 1) + dim)
    func named(_ name: String, state: Bool = false) -> Data {
        text(1, name) + field(2, state ? field(5, field(1, tensor)) : tensor)
    }
    func op(_ type: String, _ inputs: [(String, String)], _ output: String?) -> Data {
        var node = text(1, type)
        for (port, name) in inputs {
            node += field(2, text(1, port) + field(2, field(1, text(1, name))))
        }
        if let output { node += field(3, named(output)) }
        let scalar = field(2, field(1, int(1, 2)))
        let immediate = field(3, field(1, field(4, text(1, output ?? "store"))))
        let attribute = text(1, "name") + field(2, scalar + immediate)
        return field(3, node + field(5, attribute))
    }
    var block = text(2, "y")
    block += op("read_state", [("input", "memory")], "previous")
    block += op("add", [("x", "x"), ("y", "previous")], "y")
    block += op("write_state", [("input", "memory"), ("data", "y")], nil)
    var function = field(1, named("x")) + field(1, named("memory", state: true))
    function += text(2, "CoreML8") + field(3, text(1, "CoreML8") + field(2, block))
    let program = int(1, 1) + field(2, text(1, "main") + field(2, function))
    let spec = int(1, 9) + field(2, ports) + field(502, program)

    let url = dir.appending(path: "Accumulator.mlpackage")
    let data = url.appending(path: "Data/com.apple.CoreML")
    try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
    try spec.write(to: data.appending(path: "model.mlmodel"))
    let key = UUID().uuidString
    let manifest = """
        {"fileFormatVersion":"1.0.0","rootModelIdentifier":"\(key)",
         "itemInfoEntries":{"\(key)":{"author":"com.apple.CoreML","description":"Accumulator",
          "name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"}}}
        """
    try Data(manifest.utf8).write(to: url.appending(path: "Manifest.json"))
    return url
}

@Test func coreMLStateIsolationReplacementAndClosedSequences() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let package = try accumulatorPackage(in: dir)
    let digest = try fingerprintAsset(package)
    let budget = try MemoryBudget(bytes: 6)
    let options = LoadOptions(digest: digest, preference: .cpu, stateBudget: budget)
    let model = try await Adaptive.load(model: package, options: options)
    let interface = try #require(model.coreMLInterface)
    #expect(interface.stateBytes == 2 && interface.states.map(\.name) == ["memory"])
    let a = try model.coreMLSession(), b = try model.coreMLSession()
    func x(_ value: Float16) throws -> [String: NDArray] { ["x": try NDArray([value], [1])] }
    func y(_ values: [String: NDArray], _ name: String = "y") throws -> [Float16] {
        try values.tensor(name).values(Float16.self)
    }
    await #expect(throws: AdaptiveError.self) { try await a.decode(x(1)) }
    let first = try await a.prefill(x(2))
    let other = try await b.prefill(x(10))
    #expect(try y(first) == [2])
    #expect(try y(other) == [10])
    #expect(budget.reserved == 4)
    await #expect(throws: AdaptiveError.self) { try await a.decode(["x": NDArray([Float(3)], [1])]) }
    await #expect(throws: AdaptiveError.self) { try await a.prefill([:]) }
    let second = try await a.decode(x(3))
    let independent = try await b.decode(x(-1))
    #expect(try y(second) == [5])
    #expect(try y(independent) == [9])
    #expect(await a.calls == 2)
    let replace = try await a.prefill(x(8))
    #expect(try y(replace) == [8])
    #expect(await a.calls == 1)
    let input = try FunctionInput.recurrent(prefill: x(5), decode: [x(2), x(4)])
    for _ in 0..<2 {
        let item = try await model.call(input)
        #expect(item.receipt.request.expectedSteps == 2)
        #expect(try y(item.output, "prefill/y") == [5])
        #expect(try y(item.output, "decode/0/y") == [7])
        #expect(try y(item.output, "decode/1/y") == [11])
        #expect(budget.reserved == 4)
    }
    try await a.reset()
    #expect(await a.calls == 0)
    #expect(budget.reserved == 2)
    try await b.reset()
    #expect(budget.reserved == 0)
    let session = try model.stream()
    let fresh = try await session.prefill(x(7))
    let next = try await session.decode(x(-2))
    #expect(try y(fresh) == [7])
    #expect(try y(next) == [5])
    try await session.reset()
    #expect(budget.reserved == 0)
    #expect(try fingerprintAsset(package) == digest)
}
