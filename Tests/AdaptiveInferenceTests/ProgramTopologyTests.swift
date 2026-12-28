import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private typealias Part = ProgramSummary.Entry
private typealias Composition = ProgramTopology.Declaration

private func part(_ name: String, _ inputs: [String], _ outputs: [String], state: Bool = false) -> Part {
    Part(name: name, inputs: inputs, states: state ? ["state"] : [], outputs: outputs)
}

@Test func discoverOnlyClosedNamedChains() throws {
    let parts = [
        part("decode", ["y", "x"], ["result"]),
        part("predict", ["right", "left"], ["result"]),
        part("cycle", ["x", "y"], ["left", "right"]),
        part("half", ["x"], ["result"]),
        part("prepare", ["left", "right"], ["x", "y"]),
        part("other", ["y", "x"], ["result"]),
    ]
    let names = ["half", "other", "prepare", "cycle", "decode"]
    for list in [names, names.reversed().map { $0 }] {
        let model = Composition(version: 1, entry: "predict", parts: list)
        let expected = [["prepare", "decode"], ["prepare", "other"]]
        #expect(try ProgramTopology.discover(model, in: parts) == expected)
        #expect(try ProgramTopology.discover(model, in: parts.reversed()) == expected)
    }
}

@Test func unknownOrStatefulProgramPartsAreIneligible() {
    let full = part("predict", ["x"], ["z"])
    let first = part("one", ["x"], ["y"])
    let second = part("two", ["y"], ["z"])
    func reject(_ entries: [Part], _ names: [String] = ["one", "two"], version: Int = 1) {
        let declaration = Composition(version: version, entry: "predict", parts: names)
        #expect(throws: AdaptiveError.self) {
            _ = try ProgramTopology.discover(declaration, in: entries)
        }
    }
    reject([full, first])
    reject([first, second])
    reject([full, first, second], ["one", "two", "two"])
    reject([full, first, second], ["one", "predict"])
    reject([full, first, second], version: 2)
    reject([full, first, part("two", ["y"], ["z"], state: true)])
    reject([part("predict", ["x"], ["z"], state: true), first, second])
    reject([full, first, part("two", ["y"], ["unknown"])])
    reject([full, first, part("two", ["y", "y"], ["z"])])
    reject([full, first, part("two", ["y"], ["x"])])
    reject([full, first, part("two", ["x"], ["z"])])
    reject([full, first, second], (0...16).map(String.init))
}

@Test func boundSearchAndIncludeDeviceCuts() throws {
    let start = part("earliest", ["x"], ["y"])
    let alternatives = (1...14).map { part("part\($0)", ["y"], ["z"]) }
    let full = part("direct", ["x"], ["z"])
    let parts = alternatives + [start]
    let paths = try ProgramTopology.discover(
        .init(version: 1, entry: "direct", parts: parts.map(\.name)), in: [full] + parts)
    #expect(paths.count == 4)
    let choices = try ProgramTopology.placements(paths, on: [.system, .ane, .cpu, .gpu])
    #expect(choices.count == 16)
    #expect(Set(choices.map(\.id)).count == choices.count)
    #expect(choices.contains { $0.id == "chain-1/cpu/gpu" })
    let onlyCPU = try ProgramTopology.placements(paths, on: [.cpu])
    #expect(onlyCPU.count == paths.count)
    #expect(onlyCPU.allSatisfy { $0.id.hasSuffix("/cpu/cpu") })
    #expect(try ProgramTopology.placements(paths, on: [.system]).isEmpty)
    let long = (0..<9).map { part("p\($0)", ["in\($0)"], ["in\($0 + 1)"]) }
    #expect(throws: AdaptiveError.self) {
        _ = try ProgramTopology.discover(
            .init(version: 1, entry: "whole", parts: long.map(\.name)),
            in: long + [part("whole", ["in0"], ["in9"])])
    }
}

@Test func placeInterleavedBranchesByTheirActualDependencies() throws {
    let order = ["fork", "a", "b", "c", "d", "join"]
    let model = Composition(version: 1, entry: "whole", parts: order)
    let devices: Set<Preference> = [.system, .cpu, .gpu]
    for crossed in [false, true] {
        let parts = [
            part("whole", ["x"], ["result"]),
            part("fork", ["x"], ["left", "right"]),
            part("a", ["x", "left"], ["p"]),
            part("b", ["x", "right"], ["q"]),
            part("c", [crossed ? "q" : "p"], ["r"]),
            part("d", [crossed ? "p" : "q"], ["s"]),
            part("join", ["r", "s"], ["result"]),
        ]
        let chains = try ProgramTopology.discover(model, in: parts)
        #expect(chains == [order])
        let routes = try ProgramTopology.placements(chains, on: devices, entries: parts)
        let ids = Set(routes.map(\.id))
        #expect(routes.count == 16 && ids.count == routes.count)
        #expect(routes.allSatisfy { $0.stages.map(\.name) == order })
        #expect(try ProgramTopology.placements(chains, on: devices, entries: parts.reversed()) == routes)
        #expect(ids.contains("chain-1/cpu/cpu/cpu/cpu/cpu/cpu"))
        #expect(ids.contains("chain-1/gpu/gpu/gpu/gpu/gpu/gpu"))
        #expect(ids.contains("chain-1/cpu/cpu/cpu/gpu/gpu/gpu"))
        // The schedule is identical but a's consumer changed from c to d.
        #expect(ids.contains("chain-1/cpu/gpu/cpu/gpu/cpu/cpu") == !crossed)
        #expect(ids.contains("chain-1/cpu/gpu/cpu/cpu/gpu/cpu") == crossed)
        // Sharing x does not make a and b a connected island.
        #expect(!ids.contains("chain-1/cpu/gpu/gpu/cpu/cpu/cpu"))
    }
}

@Test func budgetIslandsAcrossAlternateJoinsAndCountSharedValuesOnce() throws {
    let joins = (1...4).map { part("join\($0)", ["r", "s"], ["result"]) }
    let parts = [
        part("fork", ["x"], ["left", "right"]),
        part("a", ["left"], ["p"]),
        part("b", ["right"], ["q"]),
        part("c", ["p", "left"], ["r"]),
        part("d", ["q"], ["s"]),
    ] + joins
    let chains = try ProgramTopology.discover(
        .init(version: 1, entry: "whole", parts: parts.map(\.name)),
        in: parts + [part("whole", ["x"], ["result"])])
    let units: Set<Preference> = [.system, .cpu, .gpu, .ane]
    let routes = try ProgramTopology.placements(chains, on: units, entries: parts)
    let ids = Set(routes.map(\.id))
    #expect(chains.count == 4 && routes.count == 16 && ids.count == 16)
    for i in 1...4 {
        for unit in ["cpu", "gpu", "ane"] {
            #expect(ids.contains("chain-\(i)/" + Array(repeating: unit, count: 6).joined(separator: "/")))
        }
        // One mixed slot per path. {a,c} and {b,d} each cross two values
        // even though both a and c read left. Stage order breaks the tie.
        #expect(ids.contains("chain-\(i)/cpu/gpu/cpu/gpu/cpu/cpu"))
    }
}

@Test func preserveExhaustiveCombinationsAndSingleDevicePlans() throws {
    let parts = (0..<4).map { part("p\($0)", ["x\($0)"], ["x\($0 + 1)"]) }
    let chains = [parts.map(\.name)]
    let choices: [Set<Preference>] = [[.cpu, .gpu], [.system, .ane], [.system]]
    for devices in choices {
        let original = try ProgramTopology.placements(chains, on: devices)
        #expect(try ProgramTopology.placements(chains, on: devices, entries: parts) == original)
    }
}

@Test func embeddedGraphSamplesMatchTheirOwnContainerOnly() throws {
    let base = try folder()
    defer { try? FileManager.default.removeItem(at: base) }
    let model = base.appending(path: "standalone.aimodel")
    func input(_ x: Int) -> String {
        #"{"entry":"f","inputs":{"x":{"shape":[1],"dtype":"float32","values":[\#(x)]}}}"#
    }
    let rows = #""batches":[{"examples":[\#(input(4))],"qualification":[\#(input(7))]}]"#
    let valid = #"{"version":1,\#(rows)}"#
    let pinned = #"{"version":1,"model":"abc",\#(rows)}"#
    func decode(_ source: String?) throws -> TuningInputs {
        try .bundled(for: model, digest: "abc", embedded: source)
    }
    let file = TuningInputs.sampleURL(for: model)
    try Data(valid.utf8).write(to: file)
    #expect(throws: AdaptiveError.self) { _ = try decode(nil) }
    #expect(throws: AdaptiveError.self) { _ = try decode(pinned) }
    guard case .graph(let sets) = try decode(valid) else { Issue.record("graph expected"); return }
    #expect(sets.count == 1)
    #expect(sets[0].examples.count == 1 && sets[0].qualification.count == 1)
    try Data(pinned.utf8).write(to: file)
    _ = try decode(nil)
    #expect(throws: AdaptiveError.self) { _ = try decode("") }
    #expect(throws: AdaptiveError.self) {
        _ = try decode(valid.replacingOccurrences(of: input(7), with: input(4)))
    }
}

@Test func discoverBranchesAndReleaseAfterFinalReader() throws {
    let parts = [
        part("projection", ["x", "bias"], ["v"]),
        part("combine", ["v", "x", "g"], ["y"]),
        part("gate", ["x"], ["g"]),
        part("whole", ["x", "bias"], ["y"]),
        part("cycle", ["loop", "x"], ["loop", "g"]),
    ]
    let model = Composition(version: 1, entry: "whole", parts: ["projection", "combine", "gate", "cycle"])
    let orders = try ProgramTopology.discover(model, in: parts)
    #expect(orders == [["gate", "projection", "combine"]])
    let retained = try ProgramTopology.retained(
        inputs: ["x", "bias"], outputs: ["y"],
        steps: [(["x"], ["g"]), (["x", "bias"], ["v"]), (["g", "v", "x"], ["y"])])
    #expect(retained == [["bias", "x"], ["g", "x"], []])
    let fanout = try ProgramTopology.retained(
        inputs: ["x"], outputs: ["result", "extra"],
        steps: [(["x"], ["a", "extra"]), (["a"], ["b"]), (["a", "b"], ["result"])])
    #expect(fanout == [[], ["a", "extra"], ["extra"]])
    for invalid in [
        [(["x"], ["a"]), (["a"], ["x"]), (["x"], ["y"])],
        [(["x"], ["a"]), (["x"], ["a"]), (["a"], ["y"])],
        [(["z"], ["a"]), (["a"], ["y"])],
        [(["x"], ["a", "unused"]), (["a"], ["y"])],
        [(["x"], ["a"]), (["a", "b"], ["y"]), (["x"], ["b"])],
    ] {
        #expect(throws: AdaptiveError.self) {
            _ = try ProgramTopology.retained(inputs: ["x"], outputs: ["y"], steps: invalid)
        }
    }
}
