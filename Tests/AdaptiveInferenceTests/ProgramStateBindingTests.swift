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
