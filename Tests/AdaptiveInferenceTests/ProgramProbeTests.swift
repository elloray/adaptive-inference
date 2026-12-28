import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

@Test func probeRulesResolveDynamicIntegerAndFloatingControls() throws {
    let rules = try ProgramProbes.parse("""
        {"version":1,"inputs":{"next":{
            "id":{"kind":"range","lower":4,"upper":23},
            "rows":{"kind":"coordinate","axis":1,"start":2},
            "width":{"kind":"extent","input":"id","axis":1},
            "pos":{"kind":"position","prompt":"audio","axis":2},
            "step":{"kind":"step","start":5,"stride":3},
            "indices":{"kind":"vector","values":[0,1,0],"stepAt":1,"stride":2},
            "slot":{"kind":"oneHot","axis":1,"prompt":"audio","promptAxis":2},
            "mask":{"kind":"prefixMask","axis":1,"prompt":"audio","promptAxis":2,
                    "masked":-10000,"appendCurrent":true}
        }}}
        """)
    func pattern(_ name: String, _ shape: [Int]) throws -> IntegerPattern {
        let rule = try #require(rules.inputs["next"]?[name])
        return try rule.resolve(shape: shape, inputs: ["id": [1, 5]], prompt: ["audio": [1, 8, 3]], step: 2)
    }
    var seed: UInt64 = 13
    let ids = try pattern("id", [1, 5]).tensor(UInt16.self, shape: [1, 5], seed: &seed)
    #expect(try ids.values(UInt16.self).allSatisfy { (4...23).contains($0) })
    let axes = try pattern("rows", [1, 3, 2]).tensor(Int32.self, shape: [1, 3, 2], seed: &seed)
    #expect(try axes.values(Int32.self) == [2, 2, 3, 3, 4, 4])
    for (name, value) in ["width": Int64(5), "pos": 5, "step": 11] {
        let tensor = try pattern(name, [1]).tensor(Int64.self, shape: [1], seed: &seed)
        #expect(try tensor.values(Int64.self) == [value])
    }
    let indices = try pattern("indices", [3]).tensor(Int32.self, shape: [3], seed: &seed)
    #expect(try indices.values(Int32.self) == [0, 5, 0])
    let slot = try pattern("slot", [1, 7]).tensor(Float.self, shape: [1, 7], seed: &seed)
    #expect(try slot.values(Float.self) == [0, 0, 0, 0, 0, 1, 0])
    let mask = try pattern("mask", [1, 8, 1]).tensor(Float16.self, shape: [1, 8, 1], seed: &seed)
    #expect(try mask.values(Float16.self) == [0, 0, 0, 0, 0, -10000, -10000, 0])
    #expect(throws: AdaptiveError.self) { try pattern("slot", [1, 5]) }
    #expect(throws: AdaptiveError.self) { try pattern("indices", [2]) }
}

@Test func unknownDomainsAndUnrepresentableControlsFailClosed() throws {
    #expect(ProgramProbes.permitsBinaryData(["const": 1, "add": 1, "cast": 1]))
    for op in ["gather", "slice_update", "reshape", "div", "custom"] {
        #expect(!ProgramProbes.permitsBinaryData(["const": 1, "add": 1, op: 1]))
    }
    #expect(!ProgramProbes.permitsBinaryData([:]))
    for metadata in [
        #"{"version":2,"inputs":{}}"#,
        #"{"version":1,"inputs":{"run":{"ids":{"kind":"range","lower":8,"upper":4}}}}"#,
        #"{"version":1,"inputs":{"run":{"ids":{"kind":"constant","value":1,"unit":"gpu"}}}}"#,
    ] {
        #expect(throws: AdaptiveError.self) { try ProgramProbes.parse(metadata) }
    }
    #expect(throws: AdaptiveError.self) {
        try ProgramProbes.Rule.position(prompt: "x", axis: 0).resolve(
            shape: [1], inputs: [:], prompt: ["x": [2]], step: nil)
    }
    #expect(throws: AdaptiveError.self) {
        try ProgramProbes.Rule.step(start: .max, stride: 1).resolve(
            shape: [1], inputs: [:], prompt: [:], step: 1)
    }
    #expect(throws: AdaptiveError.self) {
        var seed: UInt64 = 1
        return try IntegerPattern.range(-1, 1).tensor(UInt16.self, shape: [3], seed: &seed)
    }
    #expect(throws: AdaptiveError.self) {
        var seed: UInt64 = 1
        return try IntegerPattern.range(2049, 2049).tensor(Float16.self, shape: [1], seed: &seed)
    }
}

@Test func stridedStateUsesLogicalElementsAndExactIntegerComparison() throws {
    let high: Int64 = 1 << 54
    let values: [Int64] = [high, high + 1, 2, 3, 4, 5]
    let source = try NDArray(values, [2, 3])
    var padded = NDArray(shape: [2, 3], scalarType: .int64, strides: [4, 1])
    try ProgramBlocks.copy(source, into: &padded)
    #expect(try padded.values(Int64.self) == values)
    #expect(try ProgramResponse.matches(["state": padded], ["state": source]))
    try padded.update([high + 1, high + 1, 2, 3, 4, 5])
    #expect(try !ProgramResponse.matches(["state": padded], ["state": source]))
    let ones = try NDArray([Float(1), 1], [1, 2])
    let invalid = try NDArray([Float(1), .infinity], [1, 2])
    #expect(try !ProgramResponse.matches(["value": invalid], ["value": ones]))
    let near = try NDArray([Float(1.001), 1], [1, 2])
    #expect(try ProgramResponse.matches(["value": near], ["value": ones]))
    let differentShape = try NDArray([Float(1), 1], [2, 1])
    #expect(try !ProgramResponse.matches(["value": differentShape], ["value": ones]))
}

@Test func streamHistoryRequiresComparableFramesAndSeparatesPromptClasses() throws {
    let history = ProgramHistory()
    let key = ProgramStreamKey(
        contract: .init(prefill: "start", decode: "next", limit: 32, native: ["context"]),
        prompt: [3, 1, 6])
    func record(length: Int, extra: Int = 0) throws {
        var trace = ProgramTrace(
            key: key, plan: nil, initial: .system, goal: .energy,
            reason: "observing", status: .awaitingReuse)
        for i in 0...length {
            let count = i == 0 ? 6 : 6 + i + extra
            let result = try NDArray([Int32](repeating: 1, count: count), [1, count])
            trace.record(input: [3, 1, i + 6], output: ["y": result], ms: 1)
        }
        let status = trace.report(owner: .system)
        #expect(status.steps == length && status.decision.objective == .performance)
        #expect(status.decision.estimatedMJ == nil)
        history.finish(trace, reference: .system)
    }
    try record(length: 2)
    try record(length: 4)
    #expect(history.read(key)?.probeFrames == nil)
    try record(length: 7)
    let frames = try #require(history.read(key)?.probeFrames)
    let (request, response) = try ProgramStepShape.request(frames)
    #expect(request.expectedSteps == 2 && request.shape == [3, 1, 6, 3, 1, 7, 3, 1, 8])
    #expect(response.ports["decode/1/y"]?.shape == [1, 8])
    #expect(history.successor(first: "start", prompt: key.prompt, native: ["context"]) == "next")
    #expect(history.read(.init(contract: key.contract, prompt: [3, 1, 8])) == nil)
    try record(length: 2, extra: 1)
    #expect(history.read(key)?.declined != nil)
    #expect(history.read(key)?.probeFrames == nil)
}

@Test func repeatingNativeEntryCanUseDifferentPromptAndDecodeRules() throws {
    let rules = try ProgramProbes.parse("""
        {"version":1,"inputs":{"step":{"p":{"kind":"coordinate","axis":1,"start":0}}},
         "decode":{"step":{"p":{"kind":"position","prompt":"p","axis":1}}}}
        """)
    let a = try #require(rules.rule(entry: "step", input: "p", step: nil))
    let b = try #require(rules.rule(entry: "step", input: "p", step: 0))
    let prompt = ["p": [1, 4]]
    var seed: UInt64 = 10
    let x = try a.resolve(shape: [1, 4], inputs: prompt, prompt: prompt, step: nil)
        .tensor(Int32.self, shape: [1, 4], seed: &seed)
    let y = try b.resolve(shape: [1, 1], inputs: ["p": [1, 1]], prompt: prompt, step: 2)
        .tensor(Int32.self, shape: [1, 1], seed: &seed)
    #expect(try x.values(Int32.self) == [0, 1, 2, 3])
    #expect(try y.values(Int32.self) == [6])
}

@Test func dynamicStateNeedsOneConsistentBoundPerAxis() throws {
    #expect(try ProgramDimensions.unify([[1, -1, 8], [1, 64, -1]], with: nil) == [1, 64, 8])
    #expect(try ProgramDimensions.unify([[-1, -1]], with: [1, 16]) == [1, 16])
    #expect(throws: AdaptiveError.self) { try ProgramDimensions.unify([[-1, 8]], with: nil) }
    #expect(throws: AdaptiveError.self) { try ProgramDimensions.unify([[1, 8], [1, 16]], with: nil) }
    #expect(throws: AdaptiveError.self) { try ProgramDimensions.unify([[1, -1]], with: [1, 0]) }
    #expect(throws: AdaptiveError.self) { try ProgramDimensions.unify([[-1, 8]], with: [8]) }

    let entry = ProgramSummary.Entry(name: "update", inputs: ["x"], states: ["state"], outputs: ["y"])
    let metadata = """
        {"version":1,"prefill":"update","decode":"update","limit":8,"stateShapes":{"state":[1,16]}}
        """
    let c = try SequenceSession.Contract.parse(metadata, entries: [entry])
    #expect(c.stateShapes["state"] == [1, 16])
    let unknown = metadata.replacingOccurrences(of: "\"state\":", with: "\"absent\":")
    #expect(throws: AdaptiveError.self) { try SequenceSession.Contract.parse(unknown, entries: [entry]) }
}

@Test func dynamicSliceIndicesAreRelativeToTheSyntheticPrompt() throws {
    let rules = try ProgramProbes.parse("""
        {"version":1,"decode":{"append":{
            "end":{"kind":"vector","values":[1,16,1,1],"stepAt":3,"stride":1,"prompt":"x","promptAxis":2}
        }}}
        """)
    let rule = try #require(rules.rule(entry: "append", input: "end", step: 3))
    var seed: UInt64 = 10
    for length in [5, 64] {
        let pattern = try rule.resolve(
            shape: [4], inputs: ["end": [4]], prompt: ["x": [1, 16, length]], step: 3)
        let indices = try pattern.tensor(Int32.self, shape: [4], seed: &seed)
        #expect(try indices.values(Int32.self) == [1, 16, 1, Int32(length + 4)])
    }
    #expect(throws: AdaptiveError.self) {
        try rule.resolve(shape: [4], inputs: [:], prompt: ["x": [1, 2]], step: 0)
    }
}

@Test func programHistoryChargesLiveCopyTimeAndIsolatesBoundStateShapes() throws {
    let ledger = ProgramHistory()
    func key(_ n: Int) -> ProgramStreamKey {
        ProgramStreamKey(
            contract: .init(limit: 64, native: ["cache"], stateShapes: ["cache": [1, n, 8]]),
            prompt: [2, 8])
    }
    let y = try NDArray([Float(0)], [1])
    func trace() -> ProgramTrace {
        var t = ProgramTrace(
            key: key(32), plan: nil, initial: .system, goal: .performance, reason: "reference", status: .reference)
        t.record(input: [2, 8], output: ["y": y], ms: 1)
        for _ in 0..<3 { t.record(input: [2, 1], output: ["y": y], ms: 1) }
        return t
    }
    for _ in 0..<3 { ledger.finish(trace(), reference: .system) }
    #expect(ledger.read(key(32))?.probeFrames?.count == 4)
    #expect(ledger.read(key(64)) == nil)
    #expect(ledger.successor(first: "prefill", prompt: [2, 8], native: ["cache"]) == nil)
    let prices = TransitionRates(
        route: "gpu", hostMS: 1, deviceMS: 0.1, uploadMS: 0.3, downloadMS: 0.8,
        uploadBytes: 1024, downloadBytes: 1024, qualificationMS: 3)
    let offer = try #require(prices.offer(
        toDevice: true, host: "system", recent: [1, 1, 1], remaining: 10,
        bytes: 1024, uses: 3, observedMS: nil))
    #expect(offer.profitable)
    for i in 1...2 {
        var moved = trace()
        moved.progress.moved(offer, ms: 2, after: 3)
        moved.record(input: [2, 1], output: ["y": y], ms: 0.1)
        ledger.finish(moved, reference: .system)
        #expect(ledger.read(key(32))?.uploadMS == 2)
        #expect(ledger.read(key(32))?.losses == i)
    }
    #expect(ledger.read(key(32))?.declined != nil)
    #expect(ledger.read(key(32))?.probeFrames == nil)
    #expect(ledger.read(key(64)) == nil)
}
