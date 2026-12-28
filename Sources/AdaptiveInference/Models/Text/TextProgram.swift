import CoreAI
import Foundation

/// A supported, offline-exported Core AI transformer. The digest manifest binds
/// the two functions to the original parameter set and to the actual graph bytes.
public struct TextProgram: Sendable {
    private struct Manifest: Decodable {
        let version, prompt, capacity: Int
        let weights, sha256, precision: String
    }
    public let program: Program
    public let prompt, capacity: Int
    public let half: Bool
    public let identity: String
    public let stateBytes: Int
    private let model: DenseDecoder
    private let kvShape: [Int]

    public init(at directory: URL, model: DenseDecoder, preference: Preference) async throws {
        let manifest = try Evidence.read(
            Manifest.self, at: AssetInventory.checkedURL(directory, "program.json"))
        try require(
            model.family == .qwen2 && model.windows.allSatisfy { $0 == nil }
                && manifest.version == 1 && manifest.prompt > 0 && manifest.capacity >= manifest.prompt
                && manifest.capacity <= model.context && manifest.weights == model.identity
                && ["float32", "float16"].contains(manifest.precision), "incompatible text graph")
        let asset = try Artifact.open(
            directory.appending(path: "model.aimodel"), expectedDigest: manifest.sha256)
        try asset.summary.checkStateless(entry: "prefill")
        try asset.summary.checkStateless(entry: "decode")
        self.model = model
        prompt = manifest.prompt
        capacity = manifest.capacity
        half = manifest.precision == "float16"
        identity = asset.digest
        let g = model.attention
        kvShape = [model.layers * 2 * g.kvHeads, capacity, g.width]
        stateBytes = try product(kvShape + [half ? 2 : 4])
        program = try await Program(asset: asset.url, preference: preference, required: ["prefill", "decode"])
        for (name, inputs) in [
            ("prefill", ["ids"]), ("decode", ["ids", "kv", "cos_pos", "sin_pos", "mask", "slot"]),
        ] {
            guard let d = program.descriptors[name], d.stateNames.isEmpty,
                Set(d.inputNames) == Set(inputs), Set(d.outputNames) == ["logits", "next_kv"]
            else { throw AdaptiveError("invalid graph entry \(name)") }
        }
    }

    func boundaryEstimate(route: String, steps: Int) throws -> ColdCosts.Bill {
        let contract = SequenceSession.Contract(limit: max(1, capacity - prompt), links: ["kv": "next_kv"])
        let session = try SequenceSession(program: program, contract: contract)
        guard session.stateBytes == stateBytes else { throw AdmissionFailure.unavailable }
        var bill = try ProgramCosts.sequence(
            program, session: session, route: route, steps: steps, collect: false)
        bill.state = .init(
            owner: .coreAI(program.preference), capacity: capacity, stateBytes: stateBytes, kvBytes: stateBytes,
            kvReadBytes: nil, kvWriteBytes: nil, nativeBytes: 0, feedbackBytes: stateBytes,
            retainedBytes: 0, decodeSteps: steps)
        return bill
    }

    /// The KV tensor stays in Core AI between calls and is private to this stream.
    public func session() -> TextProgramSession { TextProgramSession(self) }

    fileprivate func evaluate(_ ids: [Int], at position: Int, kv: NDArray?) async throws -> (Matrix, NDArray) {
        try require(
            (kv == nil ? (position == 0 && ids.count == prompt) : (position >= prompt && ids.count == 1))
                && position <= capacity - ids.count && ids.allSatisfy { (0..<model.vocabSize).contains($0) },
            "incorrect text entry or position")
        var input = ["ids": try NDArray(ids.map(Int32.init), [ids.count, 1])]
        let name = kv == nil ? "prefill" : "decode"
        if let kv {
            let (cos, sin) = model.angles(position)
            let slot = (0..<capacity).map { $0 == position ? Float(1) : 0 }
            let mask = (0..<capacity).map { $0 <= position ? Float(0) : -10000 }
            func tensor(_ data: [Float], shape: [Int]) throws -> NDArray {
                try half ? NDArray(data.map(Float16.init), shape) : NDArray(data, shape)
            }
            input["kv"] = kv
            input["cos_pos"] = try tensor(cos, shape: [1, 1, cos.count])
            input["sin_pos"] = try tensor(sin, shape: [1, 1, sin.count])
            input["slot"] = try tensor(slot, shape: [1, capacity, 1])
            input["mask"] = try tensor(mask, shape: [1, 1, capacity])
        }
        let outputs = try await program.run(name, inputs: input)
        let next = try outputs.tensor("next_kv")
        try require(
            next.shape == kvShape && next.scalarType == (half ? .float16 : .float32), "invalid explicit state")
        let logits = try outputs.tensor("logits")
        let expected = [1, 1, model.vocabSize]
        let values =
            try half
            ? logits.values(Float16.self, shape: expected).map(Float.init)
            : logits.values(Float.self, shape: expected)
        return try (Matrix(rows: 1, columns: model.vocabSize, values), next)
    }
}

public actor TextProgramSession {
    private let parent: TextProgram
    private var kv: NDArray?
    public private(set) var position = 0
    private var busy = false
    init(_ parent: TextProgram) { self.parent = parent }

    public func reset() throws {
        try require(!busy, "text session busy")
        kv = nil
        position = 0
    }

    public func prefill(_ ids: [Int]) async throws -> Matrix {
        try require(!busy, "text session busy")
        busy = true
        defer { busy = false }
        let (logits, next) = try await parent.evaluate(ids, at: 0, kv: nil)
        kv = next
        position = ids.count
        return logits
    }

    public func decode(_ token: Int) async throws -> Matrix {
        try require(!busy && kv != nil, "text entry requires prefill and exclusive use")
        busy = true
        defer { busy = false }
        let (logits, next) = try await parent.evaluate([token], at: position, kv: kv)
        kv = next
        position += 1
        return logits
    }

    /// For an independent test oracle only. Never called by the generation loop.
    func snapshot() throws -> [Float] {
        guard let kv, !busy else { throw AdaptiveError("no text state") }
        return try parent.half ? kv.values(Float16.self).map(Float.init) : kv.values(Float.self)
    }
}
