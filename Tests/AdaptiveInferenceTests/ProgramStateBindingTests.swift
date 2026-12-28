import CoreAI
import Testing
@testable import AdaptiveInference

private typealias Shapes = [String: [Int]]

private func binding(
    _ first: Shapes, _ next: Shapes? = nil, sibling: Shapes? = nil,
    pins: Shapes = [:], facts: ProgramFacts = .init()
) throws -> ProgramStateBinding {
    func fn(_ shapes: Shapes) -> ProgramInterface.Function {
        .init(inputs: [:], outputs: [:], states: shapes.mapValues { ProgramTensor(shape: $0, type: .float16) })
    }
    var entries = ["prefill": fn(first), "decode": fn(next ?? first)]
    if let sibling { entries["inspect"] = fn(sibling) }
    let contract = SequenceSession.Contract(limit: 4, native: Set(first.keys), stateShapes: pins)
    return try ProgramStateBinding(contract, in: .init(functions: entries), facts: facts)
}

@Test func nativeBoundsUseOnlyCompatibleStateNamespaces() throws {
    let a = ["acc": [1, -1, 8], "gate": [1, 2]]
    let b = ["acc": [1, 64, -1], "gate": [1, 2]]
    let pair = try binding(a, b)
    #expect(pair.shapes["acc"] == [1, 64, 8] && pair.sources["acc"] == .endpoints)
    let extra = try binding(a, sibling: b)
    #expect(extra.shapes["acc"] == [1, 64, 8] && extra.sources["acc"] == .siblingFunctions)
    #expect(throws: ProgramInference.Issue.self) { try binding(a, sibling: ["acc": [1, 64, 8]]) }
    #expect(throws: AdaptiveError.self) {
        try binding(a, sibling: ["acc": [1, 64, 8], "gate": [1, 3]])
    }
    let explicit = try binding(a, sibling: b, pins: ["acc": [1, 128, 8]])
    #expect(explicit.shapes["acc"] == [1, 128, 8] && explicit.sources["acc"] == .declaration)
    #expect(throws: AdaptiveError.self) { try binding(a, b, pins: ["acc": [1, 128, 8]]) }
}

@Test func namedAxesCanBindDifferentRanksWithoutEquatingAnonymousWildcards() throws {
    let a = ["a": [-1, 8], "b": [1, 4, 27], "other": [1, -1, 3]]
    let facts = ProgramFacts(["config": .string("""
        {"state_shapes":{"a":["history",8],"b":[1,4,"history"],"other":[1,"batch_size",3]},"batch_size":2}
        """)])
    let result = try binding(a, facts: facts)
    #expect(result.shapes["a"] == [27, 8])
    #expect(result.shapes["other"] == [1, 2, 3])
    #expect(result.sources["a"] == .modelMetadata && result.sources["b"] == .endpoints)
    #expect(throws: ProgramInference.Issue.self) { try binding(a) }
    let conflicting = ProgramFacts(["stateShapes": .dictionary([
        "a": .array([.string("history"), .integer(8)]),
        "b": .array([.integer(1), .string("history"), .string("history")]),
    ])])
    #expect(throws: ProgramInference.Issue.self) { try binding(a, facts: conflicting) }
}

@Test func nativeShapeCombinesPeerAndDeclaredAxesOnlyWhenConsistent() throws {
    let a = ["acc": [-1, -1, 8]]
    let peer = ["acc": [1, -1, 8]]
    let facts = ProgramFacts(["mutable_buffers": .dictionary([
        "acc": .dictionary(["shape": .array([.integer(-1), .integer(96), .integer(8)])]),
    ])])
    let result = try binding(a, sibling: peer, facts: facts)
    #expect(result.shapes["acc"] == [1, 96, 8] && result.sources["acc"] == .combined)
    let invalid = ProgramFacts(["state_shapes": .string(#"{"acc":[1,0,8]}"#)])
    #expect(throws: ProgramInference.Issue.self) { try binding(a, facts: invalid) }
    let pinned = try binding(a, pins: ["acc": [1, 3, 8]], facts: invalid)
    #expect(pinned.shapes["acc"] == [1, 3, 8])
}

@Test func cacheLayoutNeedsPairedGeometryAndAnActualCapacity() throws {
    let slots = ["layer.3.k_cache": [1, 4, -1, 8], "layer.3.v_cache": [1, 4, -1, 8]]
    let geometry: ProgramFacts.Fields = [
        "num_key_value_heads": .integer(4), "hidden_size": .integer(64), "num_attention_heads": .integer(8),
    ]
    var config = geometry
    config["max_context_length"] = .integer(128)
    let result = try binding(slots, facts: ProgramFacts(config))
    #expect(result.shapes.values.allSatisfy { $0 == [1, 4, 128, 8] })
    var oneSide = slots
    oneSide["layer.3.v_cache"] = [1, 4, 32, 8]
    let inferred = try binding(oneSide, facts: ProgramFacts(geometry))
    #expect(inferred.shapes["layer.3.k_cache"] == [1, 4, 32, 8])
    #expect(inferred.sources["layer.3.k_cache"] == .pairedBuffer)
    var positions = geometry
    positions["max_position_embeddings"] = .integer(8192)
    #expect(throws: ProgramInference.Issue.self) { try binding(slots, facts: ProgramFacts(positions)) }
    #expect(throws: ProgramInference.Issue.self) {
        try binding(slots, facts: ProgramFacts(["max_context_length": .integer(64)]))
    }
    #expect(throws: ProgramInference.Issue.self) {
        try binding(["k_cache": [1, 4, -1, 8]], facts: ProgramFacts(config))
    }
    config["sliding_window"] = .integer(16)
    #expect(throws: ProgramInference.Issue.self) { try binding(slots, facts: ProgramFacts(config)) }
    config["cache_capacity"] = .integer(24)
    let fixed = try binding(slots, facts: ProgramFacts(config))
    #expect(fixed.shapes["layer.3.v_cache"] == [1, 4, 24, 8])
}

@Test func bundledFiveAxisLanguageCacheDoesNotGeneralizeToArbitraryStates() throws {
    let settings: ProgramFacts.Fields = ["max_context_length": .integer(96)]
    let shape = [2, 1, 4, -1, 8]
    let kv = ["k_cache": shape, "v_cache": shape]
    let main = ProgramFacts(language: settings, component: .main, packedLanguageCache: true)
    let packed = try binding(kv, facts: main)
    #expect(packed.shapes["k_cache"] == [2, 1, 4, 96, 8])
    #expect(throws: ProgramInference.Issue.self) { try binding(kv, facts: ProgramFacts(language: settings)) }
    #expect(throws: ProgramInference.Issue.self) { try binding(["left": shape, "right": shape], facts: main) }
}

@Test func cacheCapacityPropagatesToNamedAuxiliaryDimensions() throws {
    let states = ["k_cache": [1, 4, -1, 8], "v_cache": [1, 4, -1, 8], "gate": [-1, 1]]
    let facts = ProgramFacts(["config": .string("""
        {"head_dim":8,"num_key_value_heads":4,"cache_capacity":48,
         "state_shapes":{"k_cache":[1,4,"history",8],"gate":["history",1]}}
        """)])
    let bound = try binding(states, facts: facts)
    #expect(bound.shapes["gate"] == [48, 1])
    let conflict = ProgramFacts(["state_shapes": .string(#"{"a":["n"],"b":[4,"n"]}"#)])
    #expect(throws: ProgramInference.Issue.self) {
        try binding(["a": [-1], "b": [5, 23]], facts: conflict)
    }
}

@Test func nativeBatchNeedsAnExplicitSymbolAndStaticInputWitness() throws {
    func resolve(_ first: Int, _ next: Int, label: String = "batch") throws -> ProgramStateBinding {
        func fn(_ batch: Int, _ time: Int) -> ProgramInterface.Function {
            .init(
                inputs: ["ids": .init(shape: [batch, time], type: .int32)],
                outputs: [:], states: ["history": .init(shape: [-1, 16, 8], type: .float16)])
        }
        let model = ProgramInterface(functions: ["prefill": fn(first, 9), "decode": fn(next, 1)])
        let facts = ProgramFacts([
            "state_shapes": .string(#"{"history":["batch",16,8]}"#),
            "input_shapes": .dictionary(["ids": .array([.string(label), .string("time")])]),
        ])
        return try ProgramStateBinding(.init(limit: 4, native: ["history"]), in: model, facts: facts)
    }
    let bound = try resolve(3, -1)
    #expect(bound.shapes["history"] == [3, 16, 8])
    #expect(bound.sources["history"] == .modelMetadata)
    #expect(throws: ProgramInference.Issue.self) { try resolve(-1, -1) }
    #expect(throws: ProgramInference.Issue.self) { try resolve(3, 2) }
    #expect(throws: ProgramInference.Issue.self) { try resolve(3, 3, label: "different") }
}

@Test func nativeGeometryPropagatesAcrossMultiplePairsBeforeUsingContext() throws {
    let unknown = [1, 4, -1, 8]
    var shapes = [
        "layer0.k_cache": unknown, "layer0.v_cache": [1, 4, 24, 8],
        "layer1.k_cache": unknown, "layer1.v_cache": unknown,
        "layer2.k_cache": unknown, "layer2.v_cache": unknown, "aux": [-1, 8],
    ]
    let facts = ProgramFacts([
        "num_kv_heads": .integer(4), "head_dim": .integer(8), "max_context_length": .integer(256),
        "state_shapes": .string("""
            {"layer0.k_cache":[1,4,"a",8],"layer1.k_cache":[1,4,"a",8],
             "layer1.v_cache":[1,4,"b",8],"layer2.k_cache":[1,4,"b",8],
             "layer2.v_cache":[1,4,"c",8],"aux":["c",8]}
            """),
    ])
    let result = try binding(shapes, facts: facts)
    #expect(result.shapes["aux"] == [24, 8])
    #expect(result.shapes["layer2.v_cache"] == [1, 4, 24, 8])
    #expect(result.sources["layer2.v_cache"] == .pairedBuffer)
    shapes["aux"] = [48, 8]
    #expect(throws: ProgramInference.Issue.self) { try binding(shapes, facts: facts) }
}

@Test func dynamicSharedAxisIsSpecializedPerPromptAndNotBySequenceLength() throws {
    let states = [
        "k_cache": ProgramTensor(shape: [-1, 4, -1, 8], type: .float16),
        "v_cache": ProgramTensor(shape: [-1, 4, -1, 8], type: .float16),
    ]
    func entry(_ time: Int) -> ProgramInterface.Function {
        .init(
            inputs: ["ids": .init(shape: [-1, time], type: .int32)],
            outputs: ["y": .init(shape: [-1, 8], type: .float16)], states: states)
    }
    let interface = ProgramInterface(functions: ["prefill": entry(-1), "decode": entry(1)])
    let c = SequenceSession.Contract(limit: 4, native: Set(states.keys))
    let facts = ProgramFacts([
        "state_shapes": .string(#"{"k_cache":["B",4,-1,8],"v_cache":["B",4,-1,8]}"#),
        "input_shapes": .string(#"{"ids":["B","time"]}"#),
        "num_kv_heads": .integer(4), "head_dim": .integer(8), "cache_capacity": .integer(64),
    ])
    let plan = try #require(ProgramPromptBinding(c, in: interface, facts: facts))
    #expect(plan.axes == ["ids": [0]])
    let native = try NativeSequence(c, entries: ["prefill", "decode"].map {
        .init(name: $0, inputs: ["ids"], states: Array(states.keys), outputs: ["y"])
    }, binding: plan)
    let pair = try plan.bind(c, shapes: ["ids": [2, 13]])
    let key = RequestClass(NativeSequence.phase, shape: [3, 2, 13, 3, 2, 1], expectedSteps: 1)
    #expect(try native.boundContract(for: key) == pair)
    #expect(pair.stateShapes["k_cache"] == [2, 4, 64, 8])
    let another = try plan.bind(c, shapes: ["ids": [5, 2]])
    #expect(another.stateShapes["v_cache"] == [5, 4, 64, 8])
    #expect(c.stateShapes.isEmpty && pair.stateShapes != another.stateShapes)
    let check = try ProgramInputExtents(states: pair.stateShapes, facts: facts)
    try check.validate { _ in [2, 1] }
    #expect(throws: AdaptiveError.self) { try check.validate { _ in [1, 1] } }
    #expect(throws: AdaptiveError.self) { try plan.bind(c, shapes: ["ids": [0, 7]]) }
    #expect(throws: AdmissionFailure.self) {
        try native.boundContract(for: .init(NativeSequence.phase, shape: [Int.max, 1]))
    }
    #expect(ProgramPromptBinding(c, in: interface, facts: .init()) == nil)
}

@Test func conflictingDynamicInputSymbolsDoNotProducePartialState() throws {
    let spec = ProgramTensor(shape: [-1, 7], type: .float32)
    let fn = ProgramInterface.Function(inputs: ["a": spec, "b": spec], outputs: ["y": spec], states: ["h": spec])
    let model = ProgramInterface(functions: ["update": fn])
    let c = SequenceSession.Contract(prefill: "update", decode: "update", limit: 3, native: ["h"])
    let facts = ProgramFacts([
        "input_shapes": .string(#"{"a":["streams",7],"b":["streams",7]}"#),
        "state_shapes": .string(#"{"h":["streams",7]}"#),
    ])
    let binding = try #require(ProgramPromptBinding(c, in: model, facts: facts))
    #expect(throws: ProgramInference.Issue.self) {
        try binding.bind(c, shapes: ["a": [3, 7], "b": [2, 7]])
    }
    let pins = try binding.bind(c, shapes: ["a": [3, 7], "b": [3, 7]])
    #expect(pins.stateShapes["h"] == [3, 7])
}

@Test func incompleteSharedAxesCannotAdvertiseADeferredBinding() {
    let c = SequenceSession.Contract(prefill: "p", decode: "p", limit: 2, native: ["acc"])
    let sig = ProgramInterface.Function(
        inputs: ["x": .init(shape: [-1, -1], type: .float32)], outputs: [:],
        states: ["acc": .init(shape: [-1, -1, 8], type: .float32)])
    let model = ProgramInterface(functions: ["p": sig])
    for description in [#"{"acc":["batch",-1,8]}"#, #"{"acc":["batch","unbound",8]}"#] {
        let facts = ProgramFacts([
            "input_shapes": .string(#"{"x":["batch","steps"]}"#), "state_shapes": .string(description),
        ])
        #expect(ProgramPromptBinding(c, in: model, facts: facts) == nil)
    }
}

@Test func cacheNamespaceIsDistinctFromItsKeyOrValueRole() throws {
    let shape = [1, 4, -1, 8]
    let facts = ProgramFacts([
        "num_kv_heads": .integer(4), "head_dim": .integer(8), "cache_capacity": .integer(32),
    ])
    let names = ["key_values.3.key_cache": shape, "key_values.3.value_cache": shape]
    let resolved = try binding(names, facts: facts)
    #expect(resolved.shapes["key_values.3.value_cache"] == [1, 4, 32, 8])
    #expect(throws: ProgramInference.Issue.self) {
        try binding(["key_values.3.key_cache": shape, "key_values.4.value_cache": shape], facts: facts)
    }
}
