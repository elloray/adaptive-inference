import Foundation
import CoreAI
import Testing
@testable import AdaptiveInference

@Test func transportBoundary() throws {
    let types: [TensorValues.DType] = [
        .float32, .float16, .int8, .int16, .int32, .int64, .uint8, .uint16, .uint32, .uint64,
    ]
    for dtype in types {
        let data = try TensorValues(shape: [2, 2], dtype: dtype, values: [0, 1, 7, 9])
        let tensor = try data.materialize()
        #expect(try TensorValues(tensor).values == data.values)
        #expect(try TensorValues.equivalent(["x": tensor], ["x": tensor]))
        #expect(try !TensorValues.equivalent(["y": tensor], ["x": tensor]))
    }
    #expect(throws: AdaptiveError.self) {
        try TensorValues(shape: [2], dtype: .uint16, values: [0, -1]).materialize()
    }
    #expect(throws: AdaptiveError.self) {
        try TensorValues(shape: [1], dtype: .float16, values: [1e5]).materialize()
    }
    #expect(throws: AdaptiveError.self) {
        try TensorValues(shape: [1], dtype: .int32, values: [0.5]).materialize()
    }
    #expect(throws: AdaptiveError.self) { try TensorValues(shape: [2, 2], dtype: .float16, values: [1, 2]) }
    #expect(throws: AdaptiveError.self) { try TensorValues(shape: [1], dtype: .float16, values: [.infinity]) }
    for v in [0.25, 9_007_199_254_740_992.0, -9_007_199_254_740_992.0] {
        #expect(throws: AdaptiveError.self) { try TensorValues(shape: [1], dtype: .int64, values: [v]) }
    }
    for v in [-1.0, 0.125, 9_007_199_254_740_992.0] {
        #expect(throws: AdaptiveError.self) { try TensorValues(shape: [1], dtype: .uint64, values: [v]) }
    }
    #expect(throws: AdaptiveError.self) {
        try TensorValues(shape: [1], dtype: .int8, values: [128]).materialize()
    }
    let safe = 9_007_199_254_740_991.0
    for (dtype, values) in [(TensorValues.DType.int64, [-safe, safe]), (.uint64, [0.0, safe])] {
        let data = try TensorValues(shape: [2], dtype: dtype, values: values)
        let encoded = try JSONEncoder().encode(TensorValues(data.materialize()))
        let decoded = try JSONDecoder().decode(TensorValues.self, from: encoded)
        #expect(decoded.dtype == dtype && decoded.values == values)
    }
    #expect(throws: AdaptiveError.self) { try TensorValues(NDArray([UInt64.max], [1])) }
    let empty = Data(#"{"dtype":"float16","shape":[9],"values":[]}"#.utf8)
    let bad = try JSONDecoder().decode(TensorValues.self, from: empty)
    #expect(throws: AdaptiveError.self) { try bad.materialize() }
}

@Test(.enabled(if: hasFixtures)) func melAndMask() throws {
    let list = try Evidence.read([[Int]].self, at: fixtures.appending(path: "mel.json"))
    var worst = 0.0
    for (i, sizes) in list.enumerated() {
        let wave = try Waveform(url: fixtures.appending(path: "pcm\(i).wav"))
        let blocks = try MelBank.shared.blocks(wave.samples)
        #expect(blocks.map(\.valid) == sizes)
        for block in blocks {
            #expect(block.mask.count == 104)
            #expect(block.mask.prefix(block.valid).allSatisfy { $0 == 0 })
            #expect(block.mask.dropFirst(block.valid).allSatisfy { $0 == -40000 })
        }
        let bytes = try Data(contentsOf: fixtures.appending(path: "pcm\(i).f16"))
        let reference = try Matrix(
            rows: blocks.count, columns: 800 * 128,
            bytes.withUnsafeBytes { $0.bindMemory(to: Float16.self).map(Float.init) })
        let actual = try Matrix(
            rows: blocks.count, columns: 800 * 128, blocks.flatMap(\.chunks).map(Float.init))
        worst = try max(worst, actual.relativeError(to: reference))
    }
    print("Maximum log-Mel relative L2 vs NumPy FFT", worst)
    #expect(worst < 0.005)
}

@Test func prefillTailCoverage() throws {
    for strategy in Prefill.allCases {
        for length in 1...1024 {
            let blocks = try strategy.blocks(length: length, widths: [16, 8, 64])
            var position = 0
            for b in blocks {
                try require(
                    b.offset == position && b.take > 0 && b.take <= b.width && b.offset + b.width <= 1024,
                    "non-contiguous prompt")
                position += b.take
            }
            try require(position == length, "unfinished prompt")
        }
        #expect(throws: AdaptiveError.self) { try strategy.blocks(length: 10, widths: [8, 15]) }
        #expect(throws: AdaptiveError.self) { try strategy.blocks(length: 10, widths: []) }
    }
}

@Test(.enabled(if: hasFixtures)) func checksIndexedPrograms() async throws {
    let work = try folder()
    defer { try? FileManager.default.removeItem(at: work) }
    // Link-free copy of the tiny local test model. No application assets are copied.
    let model = work.appending(path: "model")
    try FileManager.default.copyItem(at: denseRoot, to: model)
    let root = model.appending(path: "programs")
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    let directory = root.appending(path: "p8")
    try FileManager.default.copyItem(at: fixtures.appending(path: "dense-8"), to: directory)
    let digest = try Evidence.digest(file: directory.appending(path: "program.json"))
    let manifest = root.appending(path: "index.json")
    try Evidence.save([["name": "p8", "digest": digest, "preference": "cpu"]], at: manifest)
    let weights = try Qwen2(at: model)
    let pin = try Evidence.digest(file: manifest)
    let options = LoadOptions(digest: weights.identity, programIndexDigest: pin)
    let handle = try await Adaptive.load(model: model, options: options)
    guard case .text(let adapter) = handle else { throw AdaptiveError("text importer") }
    let prompt = Prompt([1, 2, 3, 4, 5, 6, 7, 8], maximum: 4)
    let actual = try await adapter.model.execute(prompt, route: "coreai/cpu/8/24/f32")
    let target = try await handle.generate(prompt)
    #expect(actual.tokens == target.output.tokens)
    try Data("[]".utf8).write(to: manifest)
    await #expect(throws: AdaptiveError.self) { try await Adaptive.load(model: model, options: options) }
}
