import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

/// Run one experimental graph per isolated worker. The ordinary suite never
/// opens an unqualified asset. See experiments/validate_variants.py.
private struct Sample {
    let length: Int
    let x: [Float16]
    let y: [Float]
    let kv: [Float]?

    init(_ root: URL, name: String, length: Int, decoder: Bool) throws {
        func read<T: BitwiseCopyable>(_ suffix: String, _ type: T.Type, _ count: Int) throws -> [T] {
            let bytes = try Data(contentsOf: root.appending(path: name + suffix))
            try require(bytes.count == count * MemoryLayout<T>.size, "fixture size mismatch")
            return bytes.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
        }
        self.length = length
        x = try read("-x.f16", Float16.self, length * 768)
        y = try read("-y.f32", Float.self, length * 768)
        kv = decoder ? try read("-kv.f32", Float.self, length * 1536) : nil
    }

    func input(_ range: Range<Int>) throws -> NDArray {
        var dense = [Float16]()
        for row in 0..<768 { dense += x[(row * length + range.lowerBound)..<(row * length + range.upperBound)] }
        return try NDArray(dense, [1, 768, 1, range.count])
    }

    func check(_ result: [String: NDArray], _ range: Range<Int>, full: Bool = false) throws -> Double {
        let n = full ? length : range.count
        let actual = try result.tensor("y").values(Float16.self, shape: [1, 768, 1, n])
        return try relative(
            actual, y, channels: 768, stride: n, offset: full ? range.lowerBound : 0, range: range)
    }

    func checkExplicit(_ arrays: [String: NDArray], width: Int, valid: Int) throws -> Double {
        guard let kv else { throw AdaptiveError("missing oracle") }
        var actual = [Float16]()
        for name in arrays.keys.sorted() { actual += try arrays.tensor(name).values(Float16.self) }
        try require(actual.count == width * 1536, "KV shape mismatch")
        for i in 0..<1536 {
            try require(actual[(i * width + valid)..<((i + 1) * width)].allSatisfy { $0 == 0 }, "dirty KV tail")
        }
        return try relative(actual, kv, channels: 1536, stride: width, offset: 0, range: 0..<valid)
    }

    private func relative(
        _ actual: [Float16], _ expected: [Float], channels: Int, stride: Int,
        offset: Int, range: Range<Int>
    ) throws -> Double {
        var sum = 0.0, residual = 0.0
        for row in 0..<channels {
            for j in 0..<range.count {
                let target = Double(expected[row * length + range.lowerBound + j])
                let delta = Double(actual[row * stride + offset + j]) - target
                residual += delta * delta
                sum += target * target
            }
        }
        let error = sqrt(residual) / max(1e-12, sqrt(sum))
        try require(error.isFinite && error < 0.005, "relative L2 \(error)")
        return error
    }
}

private struct Variant: Codable, Sendable {
    let name: String
    let preference: Preference
    let length: Int
    let specialization: Specialization
    let recovered: Bool
    let loadMS: Double
    let entries: [String]
    var runsMS = [Double]()
    var errors = [Double]()
    var cacheErrors = [Double]()

    mutating func encoder(_ program: Program, root: URL) async throws {
        for n in ["multi", "dynamic"].contains(name) ? [length, length + 1] : [length] {
            let entry = name == "multi" ? "main_s\(n)" : "main"
            let input = try Sample(root, name: "e\(n)", length: n, decoder: false)
            let x = try input.input(0..<n)
            for _ in 0..<3 {
                let start = ContinuousClock.now
                let result = try await program.run(entry, inputs: ["x": x])
                runsMS.append(milliseconds(.now - start))
                errors.append(try input.check(result, 0..<n))
            }
        }
    }
    mutating func decoder(_ program: Program, root: URL) async throws {
        let n = length, end = n + 16, cap = (end + 31) / 32 * 32
        let separate = name.hasPrefix("split_")
        let explicit = separate || ["explicit", "fixed"].contains(name)
        let full = name == "full"
        let post = separate || name == "fixed"
        let inputs = try [0, 1].map { try Sample(root, name: "d\($0)", length: end, decoder: true) }
        let links = separate ? ["k": "next_k", "v": "next_v"] : explicit ? ["kv": "next_kv"] : [:]
        let suffix = name == "prefix" || name == "pages"
        let native: Set<String> =
            explicit || full ? [] : name == "pages" ? ["a", "b"] : suffix ? ["a"] : ["kv"]
        let contract = SequenceSession.Contract(
            limit: 16, links: links, retained: suffix ? ["retained": "prefix"] : [:], native: native)
        if suffix {
            #expect(throws: AdaptiveError.self) {
                try SequenceSession(
                    program: program, contract: .init(limit: 1, retained: ["retained": "y"], native: native))
            }
        }
        let sessions = try inputs.map { _ in try SequenceSession(program: program, contract: contract) }
        let dims = name == "split_heads" ? [12, 64, cap] : [1, separate ? 768 : 1536, 1, cap]
        func prompt(_ input: Sample) throws -> [String: NDArray] {
            var args = try ["x": input.input(0..<n)]
            for key in links.keys {
                args[key] = try NDArray([Float16](repeating: 0, count: product(dims)), dims)
            }
            return args
        }
        func step(_ input: Sample, at i: Int) throws -> [String: NDArray] {
            if full { return try ["x": input.input(0..<end)] }
            let size = suffix ? n + 16 : cap
            var mask = [Float16](repeating: -1e4, count: size + (post ? 0 : 1))
            let start = name == "shift" ? size - i : 0
            for j in start..<(start + i) { mask[j] = 0 }
            mask[post ? i : size] = 0
            var bindings = try ["x": input.input(i..<(i + 1)), "mask": NDArray(mask, [1, mask.count, 1])]
            if name == "slice" {
                bindings["start"] = try NDArray([Int32(0), 0, 0, Int32(i)], [4])
                bindings["end"] = try NDArray([Int32(1), 1536, 1, Int32(i + 1)], [4])
            } else if name != "shift" {
                var slot = [Float16](repeating: 0, count: suffix ? 16 : cap)
                slot[suffix ? i - n : i] = 1
                bindings["slot"] = try NDArray(slot, [1, 1, 1, slot.count])
            }
            return bindings
        }
        for (input, session) in zip(inputs, sessions) {
            await #expect(throws: AdaptiveError.self) { try await session.decode([:]) }
            let start = ContinuousClock.now
            let result = try await session.prefill(prompt(input))
            runsMS.append(milliseconds(.now - start))
            errors.append(try input.check(result, 0..<n))
            if explicit {
                cacheErrors.append(try input.checkExplicit(await session.explicitState, width: cap, valid: n))
            }
            if suffix {
                cacheErrors.append(try input.checkExplicit(await session.explicitState, width: n, valid: n))
                var invalid = try step(input, at: n)
                invalid["retained"] = await session.explicitState["retained"]
                await #expect(throws: AdaptiveError.self) { try await session.decode(invalid) }
                #expect(await session.steps == 0)
            }
        }
        for i in n..<end {
            for (input, session) in zip(inputs, sessions) {
                let start = ContinuousClock.now
                let result = try await session.decode(step(input, at: i))
                runsMS.append(milliseconds(.now - start))
                errors.append(try input.check(result, i..<(i + 1), full: full))
                if explicit {
                    cacheErrors.append(
                        try input.checkExplicit(await session.explicitState, width: cap, valid: i + 1))
                }
                if suffix {
                    cacheErrors.append(try input.checkExplicit(await session.explicitState, width: n, valid: n))
                }
            }
        }
        let session = sessions[0]
        await #expect(throws: AdaptiveError.self) { try await session.decode([:]) }
        for t in [1, 0] {
            if t == 0 {
                try await session.reset()
                await #expect(throws: AdaptiveError.self) { try await session.decode([:]) }
            }
            let input = inputs[t]
            let a = try await session.prefill(prompt(input))
            errors.append(try input.check(a, 0..<n))
            let b = try await session.decode(step(input, at: n))
            errors.append(try input.check(b, n..<(n + 1), full: full))
        }
    }
}

@Test(.enabled(if: configuration["ADAPTIVE_VARIANT"] != nil))
func isolatedVariant() async throws {
    guard let name = configuration["ADAPTIVE_VARIANT"],
        let path = configuration["ADAPTIVE_VARIANT_DIR"],
        let length = Int(configuration["ADAPTIVE_VARIANT_LENGTH"] ?? ""),
        let device = Preference(rawValue: configuration["ADAPTIVE_VARIANT_DEVICE"] ?? ""),
        let report = configuration["ADAPTIVE_VARIANT_REPORT"]
    else { throw AdaptiveError("missing probe controls") }
    try require(
        !["fixed_native"].contains(name) && (name != "slice" || device == .gpu),
        "unsafe mutation configuration")
    let root = URL(fileURLWithPath: path)
    let asset = try Artifact.open(root.appending(path: name + ".aimodel"))
    if name == "slice" {
        // Read metadata only. Never submit the stateful scatter to automatic
        // specialization (including a system default that may choose ANE).
        #expect(throws: AdaptiveError.self) { try asset.summary.checkRecurrent(on: .ane) }
        #expect(throws: AdaptiveError.self) { try asset.summary.checkRecurrent(on: .system) }
        try asset.summary.checkRecurrent(on: .gpu)
        #expect(throws: AdaptiveError.self) { try asset.summary.checkStateless() }
        #expect(throws: AdaptiveError.self) { try asset.summary.checkStateless(entry: "decode") }
    }
    let recovery: Recovery =
        configuration["ADAPTIVE_PRIME"].map {
            .isolated(executable: URL(fileURLWithPath: $0), timeout: 90)
        } ?? .disabled
    let store = try ProgramStore(recovery: recovery)
    try await store.withProgram(asset, preference: device, required: Set(asset.entries)) { loaded, source in
        #expect(source == .prepared)
        var v = Variant(
            name: name, preference: device, length: length, specialization: loaded.specialization,
            recovered: loaded.originalFailure != nil, loadMS: loaded.loadMS, entries: asset.entries)
        if asset.entries.contains("decode") {
            try await v.decoder(loaded.program, root: root)
        } else {
            try await v.encoder(loaded.program, root: root)
        }
        try Evidence.save(v, at: URL(fileURLWithPath: report))
    }
    try await store.withProgram(asset, preference: device, required: Set(asset.entries)) { _, source in
        #expect(source == .memory)
    }
}
