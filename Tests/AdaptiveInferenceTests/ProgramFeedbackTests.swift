import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private typealias Signature = ProgramInterface.Function
private let row = ProgramTensor(shape: [1, 1, 4], type: .float32)
private let rows = ProgramTensor(shape: [1, -1, 4], type: .float32)
private let columns = ProgramTensor(shape: [1, 4, -1], type: .float32)

@Test func feedbackDistinguishesLayerRolePhaseAndRetainedState() throws {
    let a = Signature(
        inputs: ["x": rows], outputs: [
            "y": rows, "initial.0.key": columns, "initial.1.key": columns,
            "initial.0.value": columns, "memory": row,
        ])
    let b = Signature(
        inputs: [
            "past_key_values.0.value": columns, "memory": row, "x": row, "past_key_values.0.key": columns,
            "past_key_values.1.key": columns, "position_ids": .init(shape: [1], type: .int32),
        ],
        outputs: [
            "present.1.key": columns, "present.0.value": columns, "present.0.key": columns, "y": row,
        ])
    let model = ProgramInterface(functions: ["decoder_decode": b, "decoder_prefill": a])
    let proposal = try ProgramFeedback.infer(model)
    let c = proposal.contract
    #expect(c.prefill == "decoder_prefill" && c.decode == "decoder_decode")
    #expect(c.links["past_key_values.0.key"] == "present.0.key")
    #expect(c.links["past_key_values.1.key"] == "present.1.key")
    #expect(c.links["past_key_values.0.value"] == "present.0.value")
    #expect(c.initialLinks["past_key_values.0.value"] == "initial.0.value")
    #expect(c.retained == ["memory": "memory"])
    #expect(c.hiddenPrompt == ["initial.0.key", "initial.1.key", "initial.0.value", "memory"])
    #expect(proposal.sources["memory"] == .sharedName)
    #expect(proposal.sources["position_ids"] == nil)
    #expect(c.stateShapes.isEmpty && c.zeroed.isEmpty)
}

@Test func anonymousDynamicLinksRequireAUniqueCompleteMatching() throws {
    let a = Signature(inputs: ["x": rows], outputs: ["y": rows, "columns": columns, "rows": rows])
    let b = Signature(inputs: ["x": row, "b": rows, "a": columns], outputs: ["rows": rows, "y": row, "columns": columns])
    let graph = ProgramInterface(functions: ["start": a, "step": b])
    let proposal = try ProgramFeedback.infer(graph)
    #expect(proposal.contract.links == ["a": "columns", "b": "rows"])
    #expect(proposal.sources["a"] == .uniqueSignature && proposal.sources["b"] == .uniqueSignature)

    // Two identically shaped anonymous slots have no observable order.
    let first = Signature(inputs: ["x": rows], outputs: ["y": rows, "a0": rows, "a1": rows])
    let next = Signature(inputs: ["x": row, "a": rows, "b": rows], outputs: ["a0": rows, "a1": rows, "y": row])
    #expect(throws: ProgramInference.Issue.self) {
        try ProgramFeedback.infer(.init(functions: ["step": next, "start": first]))
    }
    #expect(throws: ProgramInference.Issue.self) {
        try ProgramFeedback.infer(.init(functions: ["unknown": a, "other": b]))
    }
}

@Test func oneFunctionWithExplicitPriorStateNeverGetsAnInventedZero() throws {
    let update = Signature(inputs: ["past_state": rows, "x": row], outputs: ["present_state": rows, "y": row])
    let c = try ProgramFeedback.infer(.init(functions: ["update": update])).contract
    #expect(c.prefill == "update" && c.decode == c.prefill)
    #expect(c.links == ["past_state": "present_state"] && c.zeroed.isEmpty)
    let binder = try NativeSequence(c, entries: [
        .init(name: "update", inputs: ["x", "past_state"], states: [], outputs: ["y", "present_state"]),
    ])
    let x = try NDArray([Float(0), 1, 2, 3], [1, 1, 4])
    let good = FunctionInput.recurrent(prefill: ["x": x, "past_state": x], decode: [["x": x]])
    #expect(try binder.classify(good).expectedSteps == 1)
    #expect(throws: AdaptiveError.self) {
        try binder.classify(.recurrent(prefill: ["x": x], decode: [["x": x]]))
    }
    let pure = Signature(inputs: ["x": row], outputs: ["y": row])
    #expect(throws: ProgramInference.Issue.self) { try ProgramFeedback.infer(.init(functions: ["main": pure])) }
}

@Test func nativePairsNeedUniquePhasesAndIdenticalOwnership() throws {
    let native = Signature(inputs: ["x": row], outputs: ["y": row], states: ["state": rows])
    let c = try ProgramFeedback.infer(.init(functions: ["decode": native, "prefill": native])).contract
    #expect(c.native == ["state"] && c.links.isEmpty)
    for signatures in [
        ["prefill": native, "step": native, "decode": native], ["first": native, "other": native],
        ["prefill": native, "decode": Signature(inputs: ["x": row], outputs: ["y": row], states: ["other": rows])],
        ["prefill": native, "decode": native, "adaptive.sequence/0": native],
    ] {
        #expect(throws: ProgramInference.Issue.self) { try ProgramFeedback.infer(.init(functions: signatures)) }
    }
}

@Test func incompatibleOrDuplicatedFeedbackIsNeverPartiallyInstalled() {
    let start = Signature(inputs: ["x": rows], outputs: ["y": rows, "present_key": columns, "present_value": rows])
    let inputs = ["x": row, "past_key": columns, "past_value": rows]
    let bad = ProgramTensor(shape: rows.shape, type: .float16)
    for outputs in [
        ["y": row, "present_key": columns, "present_value": bad],
        ["y": row, "present_key": columns],
        ["y": row, "present_key": columns, "present_value": rows, "next_value": rows],
    ] {
        let decode = Signature(inputs: inputs, outputs: outputs)
        #expect(throws: ProgramInference.Issue.self) {
            try ProgramFeedback.infer(.init(functions: ["prefill": start, "decode": decode]))
        }
    }
}

@Test func declarationsCanOverrideJustThePromptProducer() throws {
    let entries: [ProgramSummary.Entry] = [
        .init(name: "p", inputs: ["x"], states: [], outputs: ["first", "context", "y"]),
        .init(name: "d", inputs: ["x", "slot", "memory"], states: [], outputs: ["new", "y"]),
    ]
    let json = """
        {"version":1,"limit":8,"prefill":"p","decode":"d","links":{"slot":"new"},
         "promptLinks":{"slot":"first"},"retained":{"memory":"context"}}
        """
    let c = try SequenceSession.Contract.parse(json, entries: entries)
    #expect(c.initialLinks == ["slot": "first"] && c.links == ["slot": "new"])
    #expect(c.hiddenPrompt == ["first", "context"])
    for replacement in [#""slot":"context""#, #""slot":"absent""#, #""other":"first""#] {
        let invalid = json.replacingOccurrences(of: #""slot":"first""#, with: replacement)
        #expect(throws: AdaptiveError.self) { try SequenceSession.Contract.parse(invalid, entries: entries) }
    }
}

@Test func ordinaryControlsStayPublicEvenWhenBothProducersReuseTheirNames() throws {
    let ids = ProgramTensor(shape: [1, 1], type: .int32)
    let seed = Signature(
        inputs: ["x": rows], outputs: ["y": rows, "present_key": columns, "token": ids, "mask": row])
    let step = Signature(
        inputs: ["x": row, "past_key": columns, "token": ids, "mask": row],
        outputs: ["y": row, "present_key": columns, "token": ids])
    let c = try ProgramFeedback.infer(.init(functions: ["prefill": seed, "decode": step])).contract
    #expect(c.links == ["past_key": "present_key"] && c.retained.isEmpty)
    #expect(c.hiddenPrompt == ["present_key"])
}

@Test func indexedNamesKeepTheirNamespaceAndRejectHalfBoundHistory() throws {
    let a = Signature(
        inputs: ["x": rows], outputs: [
            "y": rows, "block3.initial.0.key": columns, "block4.initial.0.key": columns,
        ])
    let b = Signature(
        inputs: ["x": row, "block3.past_key_values.0.key": columns, "block4.past_key_values.0.key": columns],
        outputs: ["y": row, "block4.present.0.key": columns, "block3.present.0.key": columns])
    let contract = try ProgramFeedback.infer(.init(functions: ["prefill": a, "decode": b])).contract
    #expect(contract.links["block4.past_key_values.0.key"] == "block4.present.0.key")
    #expect(contract.initialLinks["block3.past_key_values.0.key"] == "block3.initial.0.key")
    let incomplete = Signature(
        inputs: ["x": row, "block3.past_key_values.0.key": columns, "value_cache": rows], outputs: b.outputs)
    #expect(throws: ProgramInference.Issue.self) {
        try ProgramFeedback.infer(.init(functions: ["prefill": a, "decode": incomplete]))
    }
}

@Test func anonymousSlotsMayHaveFixedSeedsAndAUniqueGlobalAssignment() throws {
    let r8 = ProgramTensor(shape: [1, -1, 8], type: .float32)
    let broad = ProgramTensor(shape: [1, -1, -1], type: .float32)
    let first = Signature(
        inputs: ["x": rows], outputs: [
            "y": rows, "initial_state": columns, "left": .init(shape: [1, 9, 4], type: .float32),
            "right": .init(shape: [1, 9, 8], type: .float32),
        ])
    func proposal(_ spec: ProgramTensor) throws -> ProgramFeedback {
        let next = Signature(
            inputs: ["x": row, "past_state": columns, "a": broad, "b": spec],
            outputs: ["y": row, "present_state": columns, "right": r8, "left": rows])
        return try ProgramFeedback.infer(.init(functions: ["prefill": first, "decode": next]))
    }
    let solved = try proposal(rows)
    #expect(solved.contract.links == ["a": "right", "b": "left", "past_state": "present_state"])
    #expect(solved.contract.initialLinks["past_state"] == "initial_state")
    #expect(solved.sources["a"] == .uniqueSignature)
    #expect(throws: ProgramInference.Issue.self) { try proposal(broad) }
    #expect(throws: ProgramInference.Issue.self) { try proposal(columns) }
}
