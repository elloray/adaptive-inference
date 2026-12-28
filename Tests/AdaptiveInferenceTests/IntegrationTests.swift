import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

let configuration = ProcessInfo.processInfo.environment
let fixtures = URL(fileURLWithPath: configuration["ADAPTIVE_FIXTURES"] ?? ".")
let denseRoot =
    configuration["ADAPTIVE_DENSE_MODEL"].map { URL(fileURLWithPath: $0) } ?? fixtures.appending(path: "tiny")
let hasFixtures = configuration["ADAPTIVE_FIXTURES"] != nil

func folder() throws -> URL {
    let path = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: path, withIntermediateDirectories: false)
    return path
}

func recipe(_ data: Data, layout: String = "row", revision: String = "v1") throws -> GraphRecipe {
    let param = try FrozenTensor(dimensions: [data.count], dtype: "u8", data: data)
    return try GraphRecipe(
        graph: Data("affine".utf8), revision: revision, dependencies: ["builder": "1"],
        weights: ["w": param], shapes: ["x": [1, 8, 7]], layout: layout, precision: "f32",
        entries: ["classify", "residual"])
}

@Test func recipeIdentityAndRepairPolicy() throws {
    let first = Data([1, 2, 3])
    let key = try recipe(first).key
    #expect(try key == recipe(first).key)
    #expect(try key != recipe(Data([1, 2, 4])).key)
    #expect(try key != recipe(first, revision: "v2").key)
    #expect(try key != recipe(first, layout: "bchw").key)
    let marker = "Foundation._GenericObjCError"
    let failure = ProgramFailure.lookup(["a": marker])
    let actual = ProgramFailure.lookup(["a": marker + ": nilError", "b": marker + ": nilError"])
    #expect(ProgramStore.canRepair(actual, entries: ["a", "b"], preference: .ane))
    struct OtherError: Error, CustomStringConvertible {
        let description: String
    }
    for message in ["nilError", marker + ": nilError", marker + ": capacity", "wrapped " + marker] {
        let detail = ProgramFailure.detail(OtherError(description: message))
        #expect(detail.contains("OtherError"))
        #expect(detail.hasSuffix(": " + message))
        #expect(!ProgramStore.canRepair(ProgramFailure.lookup(["a": detail]), entries: ["a"], preference: .ane))
    }
    let partial = ProgramFailure.lookup(["a": marker + ": nilError", "b": "nilError"])
    #expect(!ProgramStore.canRepair(partial, entries: ["a", "b"], preference: .ane))
    #expect(ProgramStore.canRepair(failure, entries: ["a"], preference: .ane))
    #expect(!ProgramStore.canRepair(failure, entries: ["a", "b"], preference: .ane))
    #expect(!ProgramStore.canRepair(failure, entries: ["a"], preference: .gpu))
    #expect(!ProgramStore.canRepair(ProgramFailure.entry(marker), entries: ["a"], preference: .ane))
    #expect(
        !ProgramStore.canRepair(ProgramFailure.lookup(["a": marker + " OOM"]), entries: ["a"], preference: .ane)
    )
}

@Test func workerOutcomes() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    for (binary, args, expected) in [
        ("/usr/bin/true", [], ProbeResult.Status.passed),
        (
            "/bin/sh",
            [
                "-c",
                #"test "$HOME" = "$CFFIXED_USER_HOME" && test "${COREAI_JIT_CACHE_DIR:-$HOME/Library/Caches}" = "$HOME/Library/Caches""#,
            ], .passed
        ),
        ("/usr/bin/false", [], .failed), ("/bin/sleep", ["2"], .timeout),
    ] {
        let response = try await IsolatedProbe.run(
            executable: URL(fileURLWithPath: binary),
            arguments: args, timeout: 0.3, scratch: root)
        #expect(response.status == expected)
    }
}

@Test(.enabled(if: hasFixtures)) func artifactPublicationAndSpecialization() async throws {
    let path = try folder()
    defer { try? FileManager.default.removeItem(at: path) }
    let store = try ArtifactStore(directory: path)
    let key = try recipe(Data([5, 6]))
    let source = fixtures.appending(path: "classifier.aimodel")
    let asset = try await store.prepare(key) { target, params in
        #expect(params["w"]?.bytes == Data([5, 6]))
        try FileManager.default.copyItem(at: source, to: target)
    }
    #expect(asset.source == .built)
    let fresh = try ArtifactStore(directory: path)
    let next = try await fresh.prepare(key) { _, _ in throw AdaptiveError("unexpected builder") }
    #expect(next.source == .disk)
    let unexpected = asset.url.appending(path: "unexpected")
    try Data([0]).write(to: unexpected)
    #expect(throws: AdaptiveError.self) { try asset.verify() }
    await #expect(throws: AdaptiveError.self) {
        try await fresh.prepare(key) { _, _ in throw AdaptiveError("deliberate build failure") }
    }
    let restored = try await store.prepare(key) { target, _ in
        try FileManager.default.copyItem(at: source, to: target)
    }
    #expect(restored.digest == asset.digest && restored.source == .rebuilt)
    let system = try await ProgramStore.specialize(restored, preference: .cpu)
    let handles = try ProgramStore(capacity: 3)
    let a = try await handles.prewarm(restored, preference: .cpu).value
    let b = try await handles.withProgram(restored, preference: .cpu) { p, source in
        #expect(source == .memory)
        return p
    }
    let c = try await handles.prewarm(restored, preference: .gpu).value
    #expect(a.program === b.program && a.program !== c.program)
    let values = (0..<56).map { Float($0) / 10 }
    for p in [a.program, c.program] {
        let x = try NDArray(values, [1, 8, 7])
        let out = try await p.run("residual", inputs: ["x": x])
        #expect(try out.tensor("twice").values(Float.self) == values.map { $0 * 2 })
        let incorrect = try NDArray(values, [1, 7, 8])
        await #expect(throws: AdaptiveError.self) { try await p.run("residual", inputs: ["x": incorrect]) }
        await #expect(throws: ProgramFailure.self) { try await p.run("unknown", inputs: [:]) }
    }
    print("Classifier specialization", system.rawValue, "explicit load", a.specialization.rawValue)
}

struct Oracle: Decodable {
    struct Step: Decodable { let logits, kv: [Float] }
    let prompt, seed: Int
    let tokens: [Int]
    let steps: [Step]
}

@Test(.enabled(if: hasFixtures)) func qwenDenseAndExported() async throws {
    let model = try Qwen2(at: denseRoot)
    #expect(model.layers == 2 && model.width == 16)
    let records = try Evidence.read([Oracle].self, at: fixtures.appending(path: "oracle.json"))
    let gpu = try MetalExecutor()
    let host = try TextWorkload(model)
    let accelerated = try TextWorkload(model, metal: gpu)
    #expect(host.identity.revision == "dense-text-v3")
    #expect(host.identity != accelerated.identity)
    #expect(model.body.stateSchema?.cacheCount == model.layers)
    #expect(accelerated.identity.routes.contains { $0.id == "sequence/metal" })
    let units = (configuration["ADAPTIVE_DENSE_UNITS"] ?? "cpu").split(separator: ",").compactMap {
        Preference(rawValue: String($0))
    }
    #expect(!units.isEmpty && records.count == 4)
    var errors = [String: Double]()
    var checks = 0
    for n in [8, 32] {
        let group = records.filter { $0.prompt == n }
        for r in group {
            let prefix = Array(r.tokens.prefix(n))
            let cpu = try model.session(pageSize: 5)
            let mps = try model.session(device: .gpu(gpu), pageSize: 3, fused: true)
            await #expect(throws: AdaptiveError.self) { try await cpu.decode(3) }
            for (step, truth) in r.steps.enumerated() {
                let reference = try Matrix(rows: 1, columns: model.vocabSize, truth.logits)
                let ids = Array(r.tokens.prefix(n + step))
                let recompute = try model.step(ids, at: 0, pages: nil, on: .cpu, fused: false)
                errors["full"] = max(errors["full"] ?? 0, try recompute.relativeError(to: reference))
                for (name, session) in [("cpu", cpu), ("mps", mps)] {
                    let result = try await step == 0 ? session.prefill(prefix) : session.decode(ids.last!)
                    errors[name] = max(errors[name] ?? 0, try result.relativeError(to: reference))
                    checks += 1
                }
            }
            await cpu.reset()
            #expect(await cpu.position == 0)
            await #expect(throws: AdaptiveError.self) { try await cpu.decode(1) }
        }
        for unit in units {
            let graph = try await TextProgram(
                at: fixtures.appending(path: "dense-\(n)"), model: model, preference: unit)
            let streams = group.map { _ in graph.session() }
            for step in 0...16 {
                for (r, session) in zip(group, streams) {
                    let truth = r.steps[step], length = n + step
                    let expected = try Matrix(rows: 1, columns: model.vocabSize, truth.logits)
                    let logits: Matrix
                    if step == 0 {
                        await #expect(throws: AdaptiveError.self) { try await session.decode(0) }
                        logits = try await session.prefill(Array(r.tokens.prefix(n)))
                    } else {
                        logits = try await session.decode(r.tokens[length - 1])
                    }
                    let name = "coreai-" + unit.rawValue
                    errors[name] = max(errors[name] ?? 0, try logits.relativeError(to: expected))
                    let all = try await session.snapshot()
                    let d = model.attention.width
                    var used = [Float]()
                    for start in stride(from: 0, to: all.count, by: graph.capacity * d) {
                        used.append(contentsOf: all[start..<start + length * d])
                        #expect(all[(start + length * d)..<(start + graph.capacity * d)].allSatisfy { $0 == 0 })
                    }
                    let past = try Matrix(rows: 1, columns: used.count, used)
                    let reference = try Matrix(rows: 1, columns: truth.kv.count, truth.kv)
                    errors[name + "-kv"] = max(errors[name + "-kv"] ?? 0, try past.relativeError(to: reference))
                    checks += 1
                }
            }
            for stream in streams {
                await #expect(throws: AdaptiveError.self) { try await stream.decode(1) }
                try await stream.reset()
                #expect(await stream.position == 0)
            }
        }
    }
    print("Qwen2 checked steps", checks, "maximum relative L2", errors)
    for (name, error) in errors { #expect(error < 0.005, "\(name) did not qualify") }
    let text = try model.tokenize("a b c v4 v7 v9 v19 v27")
    #expect(text.count == 8)
    let workload = try TextWorkload(model, metal: gpu)
    let prompt = Prompt(text, maximum: 16)
    let expected = try await workload.execute(prompt, route: "cpu/full")
    let limited = try TextWorkload(model, budget: MemoryBudget(bytes: 0))
    let fixed = try Adaptive.load(model: limited, mode: .fixed("cpu/paged"))
    await #expect(throws: AdmissionFailure.self) { try await fixed.run(prompt) }
    let full = try Adaptive.load(model: limited, mode: .fixed("cpu/full"))
    #expect(try await full.run(prompt).output.tokens == expected.tokens)
    for route in workload.resident {
        let item = try await Adaptive.load(model: workload, mode: .fixed(route)).run(prompt)
        #expect(item.output.tokens == expected.tokens)
    }
}
