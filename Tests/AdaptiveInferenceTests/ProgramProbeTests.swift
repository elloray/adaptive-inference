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

@Test func directLookupsInferSeparateLanesAndRespectIntegerWidth() throws {
    func proof(_ table: [Int], _ dtype: NDArray.ScalarType, depth: Int) throws -> ProgramIntegerInput {
        let inputs = [
            "bias": ProgramTensor(shape: [4, depth], type: dtype),
            "tokens": ProgramTensor(shape: table, type: .float16),
        ]
        let result = ProgramTensor(shape: [4] + Array(table.dropFirst(depth)), type: .float16)
        let evidence = try ProgramIntegerInput.infer(
            operations: ["gather_nd": 1], inputs: inputs, outputs: ["y": result], complete: true)
        return try #require(evidence["bias"])
    }
    let a = try proof([5, 37, 8], .int32, depth: 2)
    #expect(a.basis == .gatherND)
    #expect(a.ranges.map(\.upper) == [4, 36])
    var seed: UInt64 = 31
    let ids = try a.pattern.tensor(Int32.self, shape: [4, 2], seed: &seed).values(Int32.self)
    #expect(ids.enumerated().allSatisfy { i, value in value >= 0 && value < (i.isMultiple(of: 2) ? 5 : 37) })
    let b = try proof([2, 1, 8], .uint16, depth: 2)
    #expect(b.ranges.map(\.upper) == [1, 0])
    let c = try proof([1000, 3], .int8, depth: 1)
    #expect(c.ranges.map(\.upper) == [127])
    let d = try proof([1000, 3], .uint8, depth: 1)
    #expect(d.ranges.map(\.upper) == [255])
}

@Test func controlProofUsesShapeEquationsOnlyForAnUnambiguousABI() throws {
    func inferred(
        _ operations: [String: Int], _ data: [Int], _ control: [Int], _ result: [Int],
        complete: Bool = true, type: NDArray.ScalarType = .int32
    ) throws -> ProgramIntegerInput? {
        try ProgramIntegerInput.infer(
            operations: operations,
            inputs: ["x": .init(shape: data, type: .float32), "y": .init(shape: control, type: type)],
            outputs: ["out": .init(shape: result, type: .float32)], complete: complete)["y"]
    }
    let reshape = try inferred(["reshape": 1], [4, 6], [3], [2, 4, 3])
    #expect(reshape?.ranges.map(\.lower) == [2, 4, 3])
    let broadcast = try inferred(["broadcast_to": 1], [1, 7], [3], [2, 9, 7], type: .uint32)
    #expect(broadcast?.ranges.map(\.upper) == [2, 9, 7])
    let axes = try inferred(["transpose": 1], [9, 3, 5], [3], [3, 5, 9])
    #expect(axes?.ranges.map(\.lower) == [1, 2, 0])
    let tile = try inferred(["tile": 1], [2, 3], [2], [8, 6], type: .uint16)
    #expect(tile?.ranges.map(\.lower) == [4, 2])
    let insert = try inferred(["expand_dims": 1], [3, 5], [2], [1, 3, 1, 5])
    #expect(insert?.ranges.map(\.upper) == [0, 2])
    let along = try inferred(["gather_along_axis": 1, "const": 1], [9, 6], [4, 6], [4, 6])
    #expect(along?.ranges.map(\.upper) == [5])
    #expect(try inferred(["transpose": 1], [3, 3, 5], [3], [3, 5, 3]) == nil)
    #expect(try inferred(["reshape": 1], [4, 6], [2], [3, 7]) == nil)
    #expect(try inferred(["reshape": 1], [4, 64], [1], [256], type: .uint8) == nil)
    #expect(try inferred(["tile": 1], [2, 3], [2], [8, 5]) == nil)
    #expect(try inferred(["broadcast_to": 1], [2, 5], [2], [7, 5]) == nil)
    #expect(try inferred(["gather_nd": 1], [8, 4], [3, 1], [3, 4], complete: false) == nil)
    for ops in [
        ["gather_nd": 1, "const": 1], ["gather_nd": 1, "add": 1], ["gather_nd": 2],
        ["scatter_nd": 1], ["slice_update": 1], ["unknown": 1],
    ] {
        #expect(try inferred(ops, [8, 4], [3, 1], [3, 4]) == nil)
    }
    let pointwise = try inferred(["broadcasting_add": 1, "equal": 1], [8], [8], [8], complete: false)
    #expect(pointwise?.basis == .data)
}

@Test func publicMaskMustTrackTheVerifiedOldOrNewFeedbackExtent() throws {
    func trace(delta: Int) -> [ProgramStepShape] {
        (0...4).map { i in
            let input = i == 0 ? [2, 8] : [2, 1, 3, 1, 8 + i + delta]
            return ProgramStepShape(
                input: input, output: .init(ports: [:]), state: ["bank": [1, 8 + i, 4]])
        }
    }
    for delta in [-1, 0, 7] {
        let frames = trace(delta: delta)
        let growth = try #require(ProgramGrowth(trace: frames))
        let prediction = growth.input(extending: frames[4].input, by: 3)
        #expect(prediction == [2, 1, 3, 1, 8 + (delta == 7 ? 4 : 7) + delta])
        let actual = ProgramStepShape(
            input: [2, 1, 3, 1, 15 + delta], output: .init(ports: [:]), state: ["bank": [1, 15, 4]])
        #expect(growth.matches(actual, at: 7, extending: frames[4], after: 4) == (delta != 7))
    }
}

@Test func aLatePlateauCapsSubsequentGrowthForecastsWithoutRetainingTheTail() {
    let history = ProgramHistory()
    let key = ProgramStreamKey(contract: .init(limit: 48, links: ["p": "out"]), prompt: [2, 9])
    var trace = ProgramTrace(
        key: key, plan: nil, initial: .system, goal: .performance, reason: "baseline", status: .awaitingReuse)
    for i in 0...25 {
        let size = 9 + min(i, 12)
        trace.record(input: [2, size], output: [:], ms: 1, state: ["p": [1, size]])
    }
    history.finish(trace, reference: .system)
    #expect(history.read(key)?.forecastLimit == 12)
    #expect(history.read(key)?.frames.count == ProgramTrace.maxSteps + 1)
    #expect(history.read(key)?.lengths.lengths == [25])
}

@Test func bfloatFeedbackCopiesRawBitsAndChecksFloatingError() throws {
    let a = ProgramBFloat16(bits: 0x3f80)
    let b = ProgramBFloat16(bits: 0xbf00)
    let x = try NDArray([a, b], [1, 2])
    var y = try NDArray([ProgramBFloat16.zero, .zero], [1, 2])
    try ProgramBlocks.copy(x, into: &y)
    let data = try y.values(ProgramBFloat16.self)
    #expect(data.map(\.bits) == [0x3f80, 0xbf00])
    #expect(data.map(\.value) == [1, -0.5])
    #expect(try ProgramResponse.matches(["a": y], ["a": x]))
    let nan = try NDArray([ProgramBFloat16(bits: 0x7fc0)], [1])
    #expect(try !ProgramResponse.matches(["a": nan], ["a": nan]))
    var seed: UInt64 = 123
    let mask = try IntegerPattern.range(-128, -128).bfloatTensor(shape: [2], seed: &seed)
    #expect(try mask.values(ProgramBFloat16.self).map(\.value) == [-128, -128])
    #expect(throws: AdaptiveError.self) {
        try IntegerPattern.range(257, 257).bfloatTensor(shape: [1], seed: &seed)
    }
}
