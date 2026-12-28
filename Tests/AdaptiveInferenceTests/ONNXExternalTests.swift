import CoreAI
import CryptoKit
import Foundation
import Testing
@testable import AdaptiveInference

private func member(
    _ name: String, _ shape: [Int], path: String, fields: [(String, String)] = [],
    inline: Data? = nil, location: Int = 1
) -> Data {
    var value = ONNXWire.text(8, name) + ONNXWire.int(2, 1)
    for size in shape { value += ONNXWire.int(1, size) }
    for (key, text) in [("location", path)] + fields {
        value += ONNXWire.bytes(13, ONNXWire.text(1, key) + ONNXWire.text(2, text))
    }
    value += ONNXWire.int(14, location)
    if let inline { value += ONNXWire.bytes(9, inline) }
    return ONNXWire.bytes(5, value)
}

@Test func externalONNXSnapshotAndIdentity() async throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = dir.appending(path: "layer.onnx")
    let data = dir.appending(path: "layer.onnx.data")
    let initial = ONNXWire.floats([3, 0, 0, 2, 1, -1])
    try initial.write(to: data)
    let graph = ONNXWire.model([
        member("W", [2, 2], path: data.lastPathComponent, fields: [("length", "16")]),
        member("B", [2], path: data.lastPathComponent, fields: [("offset", "16")]),
        ONNXWire.node("MatMul", ["X", "W"], "z"), ONNXWire.node("Add", ["z", "B"], "Y"),
    ])
    try graph.write(to: file)
    #expect(throws: AdaptiveError.self) { try ONNX.decode(graph, budget: 24) }
    #expect(throws: AdaptiveError.self) { try EditableModel(at: file, budget: 23) }
    let options = LoadOptions(mode: .fixed("host"), budget: 24)
    let original = try await Adaptive.load(model: file, options: options)
    guard case .editable(let engine) = original else { throw AdaptiveError("wrong ONNX route") }
    let digest = engine.model.identity.model
    #expect(digest != Evidence.digest(graph))
    let matched = try EditableModel(at: file, trustedDigest: digest)
    #expect(matched.identity.model == digest)
    let x = try FunctionInput("forward", ["X": NDArray([Float(2), 3], [1, 2])])
    let changed = ONNXWire.floats([4, 0, 0, 1, 5, 6])
    try changed.write(to: data, options: .atomic)
    #expect(throws: AdaptiveError.self) { try EditableModel(at: file, trustedDigest: digest) }
    let updated = try await Adaptive.load(model: file, options: options)
    let first = try await original.call(x), second = try await updated.call(x)
    #expect(try first.output.tensor("Y").values(Float.self) == [7, 5])
    #expect(try second.output.tensor("Y").values(Float.self) == [13, 9])
}

@Test func externalONNXRejectsEscapesAndAmbiguousStorage() throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = dir.appending(path: "model.onnx")
    let payload = ONNXWire.floats([1, 0, 0, 2])
    let name = "weights.bin"
    let path = dir.appending(path: name)
    try payload.write(to: path)
    try FileManager.default.createSymbolicLink(at: dir.appending(path: "alias"), withDestinationURL: path)
    let sha1 = Evidence.hex(Insecure.SHA1.hash(data: payload))
    func read(
        _ path: String, _ fields: [(String, String)] = [], inline: Data? = nil, location: Int = 1
    ) throws -> EditableModel {
        let w = member("W", [2, 2], path: path, fields: fields, inline: inline, location: location)
        try ONNXWire.model([ONNXWire.node("MatMul", ["X", "W"], "Y"), w]).write(to: file)
        return try EditableModel(at: file)
    }
    _ = try read(name, [("checksum", sha1)])
    for invalid in ["/" + name, "../" + name, path.path, "alias", "x/../" + name, "file:" + name] {
        #expect(throws: (any Error).self) { try read(invalid) }
    }
    for fields in [
        [("offset", "1")], [("offset", "-1")], [("offset", String(Int.max))], [("length", "15")],
        [("length", "16"), ("length", "16")], [("length", "0")], [("checksum", "wrong")],
        [("basepath", "alternate")], [("location", name)],
    ] {
        #expect(throws: AdaptiveError.self) { try read(name, fields) }
    }
    #expect(throws: AdaptiveError.self) { try read(name, inline: payload) }
    #expect(throws: AdaptiveError.self) { try read(name, location: 0) }
    #expect(throws: AdaptiveError.self) { try read(name, location: 2) }
}
