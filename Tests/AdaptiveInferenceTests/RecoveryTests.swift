import Foundation
import CoreAI
import Testing
@testable import AdaptiveInference

/// Fault injection only at lookup. The asset, recovery child, reopen, and
/// resulting tensor computation all use the real installed Core AI framework.
private actor FaultyLookup {
    let asset: Artifact
    private let retries: Int
    private(set) var calls = 0

    init(_ asset: Artifact, failures: Int) { self.asset = asset; retries = failures }
    func open() async throws -> Program {
        calls += 1
        if calls <= retries { throw injected(asset) }
        return try await Program(asset: asset.url, preference: .ane, required: Set(asset.entries))
    }
}

private func injected(_ asset: Artifact) -> ProgramFailure {
    .lookup(
        Dictionary(uniqueKeysWithValues: asset.entries.map { ($0, "Foundation._GenericObjCError: nilError") }))
}

@Test(.enabled(if: hasFixtures)) func recoveryTransaction() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let source = fixtures.appending(path: "classifier.aimodel")
    let asset = try Artifact.open(source)
    let protected = try ProgramStore(recovery: .invalidateOwnedEntry, scratch: root)
    let conflict = FaultyLookup(asset, failures: 1)
    await #expect(throws: RecoveryFailure.self) {
        try await protected.recover(
            asset, preference: .ane, wasCached: true,
            failure: injected(asset), started: .now
        ) { try await conflict.open() }
    }
    #expect(await conflict.calls == 1)
    let disabled = try ProgramStore()
    await #expect(throws: ProgramFailure.self) {
        try await disabled.recover(
            asset, preference: .ane, wasCached: true,
            failure: injected(asset), started: .now
        ) { try await conflict.open() }
    }
    await #expect(throws: ProgramFailure.self) {
        try await protected.recover(
            asset, preference: .ane, wasCached: false,
            failure: injected(asset), started: .now
        ) { try await conflict.open() }
    }
    for level in [0, 2, 4] {
        await #expect(throws: ProgramFailure.self) {
            try await protected.recover(
                asset, preference: .ane, wasCached: true,
                failure: injected(asset), started: .now, pressure: { level }
            ) { try await conflict.open() }
        }
    }
    #expect(await conflict.calls == 1)
    // Only invalidate the newly created and verified test-owned entry.
    let store = try ArtifactStore(directory: root)
    let owned = try await store.prepare(recipe(Data([6, 7]))) { url, _ in
        try FileManager.default.copyItem(at: source, to: url)
    }
    // Start with an entry whose original owner has really exited. Specializing
    // and purging in one process would race Core AI's asynchronous teardown.
    if let path = configuration["ADAPTIVE_TEST_CLI"] {
        let primed = try await IsolatedProbe.run(
            executable: URL(fileURLWithPath: path),
            arguments: ["specialize", owned.url.path, "--unit", "ane", "--digest", owned.digest],
            timeout: 30, scratch: root, isolateCache: false)
        try #require(primed.status == .passed)
        try await invalidate(owned, with: protected)
        try await prime(asset, path: path, root: root)
    }
    let recheck = FaultyLookup(asset, failures: 0)
    let transient = try await protected.recover(
        asset, preference: .ane, wasCached: true,
        failure: injected(asset), started: .now
    ) { try await recheck.open() }
    #expect(transient.specialization == .reopened)
    #expect(await recheck.calls == 1)

}

private func invalidate(_ owned: Artifact, with protected: ProgramStore) async throws {
    let persistent = FaultyLookup(owned, failures: 1)
    let recovered = try await protected.recover(
        owned, preference: .ane, wasCached: true,
        failure: injected(owned), started: .now
    ) { try await persistent.open() }
    #expect(recovered.specialization == .invalidated && recovered.originalFailure != nil)
    #expect(await persistent.calls == 2)
    try await checkRecovered(recovered.program)
}

private func prime(_ asset: Artifact, path: String, root: URL) async throws {
    let isolated = try ProgramStore(
        recovery: .isolated(executable: URL(fileURLWithPath: path), timeout: 45), scratch: root)
    let lookup = FaultyLookup(asset, failures: 1)
    let prime = try await isolated.recover(
        asset, preference: .ane, wasCached: true,
        failure: injected(asset), started: .now
    ) { try await lookup.open() }
    #expect(prime.specialization == .primed)
    #expect(await lookup.calls == 2)
    try await checkRecovered(prime.program)
    let recurs = FaultyLookup(asset, failures: 3)
    await #expect(throws: RecoveryFailure.self) {
        try await isolated.recover(
            asset, preference: .ane, wasCached: true,
            failure: injected(asset), started: .now
        ) { try await recurs.open() }
    }
    #expect(await recurs.calls == 2)
    print("Injected lookup, real isolated CLI prime and bounded failure passed")
}

private func checkRecovered(_ program: Program) async throws {
    let input = try fixture(8, 7)
    let x = try NDArray(input.elements, [1, 8, 7])
    let output = try await program.run("residual", inputs: ["x": x])
    let values = try output.tensor("twice").values(Float.self)
    #expect(try Matrix(rows: 8, columns: 7, values).relativeError(to: input.map { $0 + $0 }) < 0.005)
}

@Test(.enabled(if: hasFixtures)) func sharedNativeHandle() async throws {
    let path = fixtures.appending(path: "classifier.aimodel")
    let store = try ProgramStore(capacity: 2)
    let options = LoadOptions(programStore: store, preference: .cpu)
    guard case .graph(let first) = try await Adaptive.load(model: path, options: options),
        case .graph(let second) = try await Adaptive.load(model: path, options: options)
    else {
        throw AdaptiveError("unexpected importer")
    }
    #expect(first.model.loading["cpu"]?.reuse == .prepared)
    #expect(second.model.loading["cpu"]?.reuse == .memory)
    let gpu = LoadOptions(programStore: store, preference: .gpu)
    guard case .graph(let other) = try await Adaptive.load(model: path, options: gpu) else {
        throw AdaptiveError("expected GPU")
    }
    #expect(other.model.loading["gpu"]?.reuse == .prepared)
}
