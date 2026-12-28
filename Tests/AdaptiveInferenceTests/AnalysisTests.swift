import AdaptiveInference
import Testing

@Test func importBranchesDeterministicallyAndRetainPublicOutputs() throws {
    let input = try TensorShape([-1, 4], .f16)
    let nodes: [Dataflow.Node] = [
        .init("result", .multiply, inputs: ["projection", "repeat"]),
        .init("repeat", .residual, inputs: ["x", "x"]),
        .init("unused", .activation, inputs: ["other"]),
        .init("projection", .linear(channels: 4), inputs: ["x"]),
        .init("other", .input(input)),
        .init("x", .input(input)),
    ]
    for order in [nodes, Array(nodes.reversed())] {
        let graph = try Dataflow.ordered(order, outputs: ["result", "x"])
        #expect(graph.nodes.map(\.name) == ["x", "projection", "repeat", "result"])
        let trace = try graph.analyze(specializations: ["x": [2, 4]])
        #expect(trace.fanOut["x"] == 2)
        #expect(trace.fanOut["result"] == 0)
        #expect(trace.depth == ["x": 0, "projection": 1, "repeat": 1, "result": 2])
        #expect(trace.operationCounts == ["input": 1, "linear": 1, "residual": 1, "multiply": 1])
        #expect(trace.multiplyAccumulates["projection"] == 32)
        #expect(trace.liveBytes == [16, 32, 48, 64])
        #expect(trace.peakBytes == 64)
    }
}

@Test func checkSpecializationsAcrossTensorEdges() throws {
    let graph = try Dataflow(
        [
            .init("left", .input(TensorShape([-1, 3]))),
            .init("right", .input(TensorShape([-1, 4]))),
            .init("joined", .concatenate, inputs: ["left", "right"]),
            .init("projected", .linear(channels: 2), inputs: ["joined"]),
            .init("y", .activation, inputs: ["projected"]),
        ], outputs: ["y"])
    let inputs = ["left": [3, 3], "right": [3, 4]]
    let trace = try graph.analyze(specializations: inputs)
    #expect(trace.shapes["joined"]?.dimensions == [3, 7])
    #expect(trace.bytes["projected"] == 24)
    #expect(trace.multiplyAccumulates["projected"] == 42)
    #expect(trace.liveBytes == [36, 84, 168, 108, 48])
    #expect(trace.peakBytes == 168)
    #expect(try graph.peakBytes(specializations: trace.shapes.mapValues(\.dimensions)) == trace.peakBytes)
    #expect(throws: AdaptiveError.self) { try graph.analyze() }
    for (name, dimensions) in [
        ("left", [3, 4]), ("right", [4, 4]), ("left", [-1, 3]), ("y", [8, 2]), ("unknown", [3]),
    ] {
        var mismatched = inputs
        mismatched[name] = dimensions
        #expect(throws: AdaptiveError.self) { try graph.analyze(specializations: mismatched) }
    }
}

@Test func attentionAnalysisUsesAllKeysAndIndependentQueryLength() throws {
    let g = try Attention(heads: 4, kvHeads: 2, width: 2)
    let query = try TensorShape([-1, -1, 8])
    let kv = try TensorShape([-1, -1, 4])
    let graph = try Dataflow(
        [
            .init("q", .input(query)), .init("k", .input(kv)), .init("v", .input(kv)),
            .init("out", .attention(g), inputs: ["q", "k", "v"]),
        ], outputs: ["out"])
    var inputs = ["q": [2, 3, 8], "k": [2, 5, 4], "v": [2, 5, 4]]
    let trace = try graph.analyze(specializations: inputs)
    #expect(trace.multiplyAccumulates["out"] == 480)
    #expect(trace.shapes["out"]?.dimensions == [2, 3, 8])
    inputs["v"] = [2, 6, 4]
    #expect(throws: AdaptiveError.self) { try graph.analyze(specializations: inputs) }
    inputs["k"] = [2, 6, 4]
    inputs["q"] = [1, 3, 8]
    #expect(throws: AdaptiveError.self) { try graph.analyze(specializations: inputs) }
}

@Test func unorderedStateRequiresAnExplicitDependency() throws {
    let shape = try TensorShape([-1, 2])
    let x = Dataflow.Node("x", .input(shape))
    let first = Dataflow.Node("first", .region(shape), inputs: ["x"], state: "session")
    let next = Dataflow.Node("next", .activation, inputs: ["first"])
    let write = Dataflow.Node("write", .activation, inputs: ["next"], state: "session")
    let graph = try Dataflow.ordered([write, next, x, first], outputs: ["x"])
    #expect(graph.nodes.map(\.name) == ["x", "first", "next", "write"])
    #expect(throws: AdaptiveError.self) { try graph.analyze(specializations: ["x": [3, 2]]) }
    let trace = try graph.analyze(specializations: ["x": [3, 2], "first": [5, 2]])
    #expect(trace.multiplyAccumulates["first"] == nil)
    #expect(trace.shapes["write"]?.dimensions == [5, 2])
    let sibling = Dataflow.Node("sibling", .activation, inputs: ["x"], state: "session")
    #expect(throws: AdaptiveError.self) { try Dataflow.ordered([first, x, sibling], outputs: ["x"]) }
    let explicit = try Dataflow([x, first, sibling], outputs: ["x"])
    let serial = try explicit.analyze(specializations: ["x": [3, 2], "first": [5, 2]])
    #expect(serial.depth["sibling"] == 2)
}

@Test func invalidDeadBranchesAndCostOverflowAreRejected() throws {
    let x = Dataflow.Node("x", .input(try TensorShape([2])))
    let y = Dataflow.Node("y", .activation, inputs: ["z"])
    let z = Dataflow.Node("z", .activation, inputs: ["y"])
    let wrong = Dataflow.Node("unused", .multiply, inputs: ["x"])
    for declarations in [[x, x], [x, y], [x, y, z], [x, wrong]] {
        #expect(throws: AdaptiveError.self) { try Dataflow.ordered(declarations, outputs: ["x"]) }
    }
    let liveOverflow = try Dataflow(
        [.init("x", .input(TensorShape([Int.max / 8 + 1]))), .init("y", .activation, inputs: ["x"])],
        outputs: ["y"])
    #expect(throws: AdaptiveError.self) { try liveOverflow.analyze() }
    let workOverflow = try Dataflow(
        [
            .init("x", .input(TensorShape([1 << 32]))),
            .init("y", .linear(channels: 1 << 32), inputs: ["x"]),
        ], outputs: ["y"])
    #expect(throws: AdaptiveError.self) { try workOverflow.analyze() }
}
