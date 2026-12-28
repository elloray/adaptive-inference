import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private typealias Wire = ONNXWire

private func nchw(_ body: [Data], channels: Int = 1, output: [Int]? = nil) -> Data {
    func port(_ name: String, _ dimensions: [Int]) -> Data {
        let shape = dimensions.reduce(into: Data()) { $0.append(Wire.bytes(1, Wire.int(1, $1))) }
        let tensor = Wire.int(1, 1) + Wire.bytes(2, shape)
        return Wire.text(1, name) + Wire.bytes(2, Wire.bytes(1, tensor))
    }
    let input = [1, channels, 2, 3]
    var graph = Wire.text(2, "image")
    for item in body { graph.append(item) }
    graph.append(Wire.bytes(11, port("X", input)))
    graph.append(Wire.bytes(12, port("Y", output ?? input)))
    return Wire.int(1, 9) + Wire.bytes(7, graph) + Wire.bytes(8, Wire.int(2, 19))
}

@Test func importedImageKeepsRowsDistinctAtTheLeftBorder() async throws {
    let weights = Wire.weight("W", [1, 1, 1, 2], [2, 1])
    let pad = Wire.integers("pads", [0, 1, 0, 0])
    let op = Wire.node("Conv", ["X", "W"], "Y", pad)
    let data = nchw([weights, op])
    let graph = try ONNX.decode(data, budget: 8)
    #expect(graph.image?.pixels == 6 && graph.stateSchema == nil)
    #expect(graph.steps.map(\.kernel.operation) == ["patches", "projection"])
    #expect(try graph.analyze(rows: 6).multiplyAccumulates["Y"] == 12)
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = dir.appending(path: "edge.onnx")
    try data.write(to: file)
    let handle = try await Adaptive.load(model: file, options: .init(plans: PlanDirectory(dir)))
    let input: [Float] = [1, 2, 3, 4, 5, 6]
    let result = try await handle.call(["X": NDArray(input, [1, 1, 2, 3])])
    let y = try result.output.tensor("Y").values(Float.self, shape: [1, 1, 2, 3])
    #expect(y == [1, 4, 7, 4, 13, 16])
    await #expect(throws: AdaptiveError.self) { try await handle.call(["X": NDArray(input, [1, 1, 3, 2])]) }
    #expect(throws: AdaptiveError.self) { try ONNX.decode(nchw([weights, op], output: [1, 1, 3, 2]), budget: 8) }
    let cropped = Wire.node("Conv", ["X", "W"], "Y")
    #expect(throws: AdaptiveError.self) { try ONNX.decode(nchw([weights, cropped]), budget: 8) }
    let stride = Wire.node("Conv", ["X", "W"], "Y", pad + Wire.integers("strides", [1, 2]))
    #expect(throws: AdaptiveError.self) { try ONNX.decode(nchw([weights, stride]), budget: 8) }
}

@Test func depthwiseDilationAndPoolPaddingContracts() async throws {
    let filter = Wire.weight("W", [2, 1, 1, 2], [1, 2, 3, 4])
    let attrs = Wire.attr("group", 2) + Wire.integers("dilations", [1, 2]) + Wire.integers("pads", [0, 0, 0, 2])
    let op = Wire.node("Conv", ["X", "W"], "Y", attrs)
    let model = try EditableModel(program: ONNX.decode(nchw([filter, op], channels: 2), budget: 16))
    let x = try NDArray((1...12).map { Float($0) }, [1, 2, 2, 3])
    let answer = try await model.execute(.init("forward", ["X": x]), route: model.baseline)
    let actual = try answer.tensor("Y").values(Float.self)
    #expect(actual == [7, 2, 3, 16, 5, 6, 57, 24, 27, 78, 33, 36])

    let config = Wire.integers("kernel_shape", [1, 2]) + Wire.integers("pads", [0, 1, 0, 0])
    let rows = try Matrix(rows: 6, columns: 1, [-2, -4, -6, -8, -10, -12])
    for (name, include, values) in [
        ("MaxPool", false, [-2, -2, -4, -8, -8, -10] as [Float]),
        ("AveragePool", false, [-2, -3, -5, -8, -9, -11]),
        ("AveragePool", true, [-1, -3, -5, -4, -9, -11]),
    ] {
        let attributes = include ? config + Wire.attr("count_include_pad", 1) : config
        let pool = Wire.node(name, ["X"], "Y", attributes)
        let program = try ONNX.decode(nchw([pool]), budget: 0)
        let graph = try TensorGraph(program: program, metal: nil)
        let result = try await graph.execute(rows, route: graph.baseline)
        #expect(result.tensor.elements == values)
    }
}

@Test func affineContractionsAndChannelReductionsPreserveAxes() async throws {
    let x = try Matrix(rows: 2, columns: 2, [1, -2, 3, 4])
    func run(_ body: [Data], width: Int = 2, version: Int = 18) async throws -> [Float] {
        let program = try ONNX.decode(Wire.model(body, width: width, opset: version), budget: 512)
        let graph = try TensorGraph(program: program, metal: nil)
        return try await graph.execute(x, route: graph.baseline).tensor.elements
    }
    let weights = Wire.weight("W", [2, 2], [1, 2, 3, 4])
    let scale = Wire.scale("alpha", 2) + Wire.scale("beta", -1)
    let gemm = Wire.node("Gemm", ["X", "W", "B"], "Y", scale)
    let affine = try await run([gemm, weights, Wire.weight("B", [2], [1, 2])])
    #expect(affine == [-11, -14, 29, 42])
    let equation = Wire.bytes(5, Wire.text(1, "equation") + Wire.int(20, 3) + Wire.text(4, "si,oi->so"))
    let projected = try await run([Wire.node("Einsum", ["X", "W"], "Y", equation), weights])
    #expect(projected == [-3, -5, 11, 25])
    let renorm = Wire.node("PRelu", ["X", "slope"], "u")
    let activated = try await run([
        renorm, Wire.weight("slope", [2], [2, -0.5]), Wire.node("Mean", ["X", "u"], "Y"),
    ])
    #expect(activated == [1, -0.5, 3, 4])
    let reduce = Wire.node("ReduceL2", ["X", "axes"], "Y")
    let norms = try await run([reduce, Wire.index("axes", [-1])], width: 1)
    #expect(norms == [Float(5).squareRoot(), 5])
    let old = Wire.node("ReduceL2", ["X"], "Y", Wire.integers("axes", [1]))
    let legacy = try await run([old], width: 1, version: 17)
    #expect(legacy == norms)
    await #expect(throws: AdaptiveError.self) { try await run([reduce, Wire.index("axes", [0])], width: 1) }
}
