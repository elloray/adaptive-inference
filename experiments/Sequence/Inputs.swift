import AdaptiveInference
import CoreAI
import Foundation
import Synchronization

typealias Recurrent = SequenceWorkload<SequenceInput, [Float16]>

func check(_ value: Bool, _ why: String) throws {
    if !value { throw AdaptiveError(why) }
}

/// The workload is an isolated transformer layer. Decode features are
/// pre-generated, with no token predictor in this comparison.
struct Features: Sendable {
    let n: Int
    let prompt: NDArray
    let tokens: [NDArray]
    let history: [NDArray]
    let expected: [Float]

    init(_ url: URL, seed: Int, length: Int) throws {
        let width = length + 16
        let prefix = "s\(seed)"
        let data = try Data(contentsOf: url.appending(path: prefix + "-x.f16"))
        let truth = try Data(contentsOf: url.appending(path: prefix + "-y.f32"))
        try check(data.count == 2 * 768 * width && truth.count == 4 * 768 * width, "wrong sample size")
        let x = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
        self.expected = truth.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        self.n = length
        func array(_ range: Range<Int>, pad: Int = 0) throws -> NDArray {
            let count = range.count + pad
            var a = NDArray(shape: [1, 768, 1, count], scalarType: .float16)
            guard a.interleaveLayout == nil, (count == 1 || a.strides[3] == 1), a.strides[1] >= count else {
                throw AdaptiveError("unexpected fixture layout")
            }
            let stride = a.strides[1]
            a.mutableRawView().withUnsafeMutableBytes { base, _, _ in
                x.withUnsafeBytes { p in
                    for c in 0..<768 {
                        let dest = base.advanced(by: c * stride * 2)
                        let src = p.baseAddress!.advanced(by: (c * width + range.lowerBound) * 2)
                        dest.copyMemory(from: src, byteCount: range.count * 2)
                        if pad > 0 { memset(dest.advanced(by: range.count * 2), 0, pad * 2) }
                    }
                }
            }
            return a
        }
        prompt = try array(0..<length)
        tokens = try (length..<width).map { try array($0..<($0 + 1)) }
        // Full recomputation must not receive the future, even though its
        // triangular mask also makes those rows invisible to the query.
        history = try (length..<width).map { try array(0..<($0 + 1), pad: width - $0 - 1) }
    }

    func error(_ y: [Float16], after step: Int) throws -> Double {
        try check(y.count == 768 && (0...16).contains(step), "invalid query")
        var square = 0.0, residual = 0.0
        for c in 0..<768 {
            let value = Double(expected[c * (n + 16) + n + step - 1])
            let delta = Double(y[c]) - value
            square += value * value
            residual += delta * delta
        }
        let relative = sqrt(residual) / max(1e-12, sqrt(square))
        try check(
            relative.isFinite && relative < 0.005, "failed held-out query after \(step) steps, L2 \(relative)")
        return relative
    }
}

final class Trace: Sendable {
    let values = Mutex([Double]())
}

struct SequenceInput: Sendable {
    let features: Features
    let steps: Int
    var trace: Trace? = nil
}

struct Candidate: Codable, Sendable {
    let kind: String
    let unit: Preference
    let digest: String
    var id: String { kind + "/" + unit.rawValue }

    /// The caller prepares equivalent bindings, never scheduling thresholds.
    func bind(assets: URL, length n: Int) throws -> Recurrent.Variant {
        let full = kind == "full"
        let explicit = kind == "explicit"
        let segmented = ["prefix", "pages"].contains(kind)
        guard ["full", "explicit", "gated", "slice", "reduce", "shift", "prefix", "pages"].contains(kind),
            unit == .gpu || unit == .ane, kind != "slice" || unit == .gpu
        else {
            throw AdaptiveError("variant not eligible")
        }
        let artifact = try Artifact.open(assets.appending(path: kind + ".aimodel"), expectedDigest: digest)
        let native: Set<String> =
            explicit || full ? [] : kind == "pages" ? ["a", "b"] : segmented ? ["a"] : ["kv"]
        let contract = SequenceSession.Contract(
            limit: 16, links: explicit ? ["kv": "next_kv"] : [:],
            retained: segmented ? ["retained": "prefix"] : [:], native: native)
        let capacity = segmented ? n + 16 : (n + 47) / 32 * 32
        var zero: NDArray?
        if explicit {
            zero = NDArray(
                scalars: [Float16](repeating: 0, count: 1536 * capacity), shape: [1, 1536, 1, capacity])
        }
        var arguments = [Recurrent.Tensors]()
        for step in 0..<16 {
            if full { arguments.append([:]); continue }
            let index = n + step
            let start = kind == "shift" ? capacity - index : 0
            var bits = [Double](repeating: -1e4, count: capacity + 1)
            for i in start..<(start + index) { bits[i] = 0 }
            bits[capacity] = 0
            var a = try [
                "mask": TensorValues(shape: [1, bits.count, 1], dtype: .float16, values: bits).materialize()
            ]
            if kind == "slice" {
                a["start"] = try TensorValues(shape: [4], dtype: .int32, values: [0, 0, 0, Double(index)])
                    .materialize()
                a["end"] = try TensorValues(shape: [4], dtype: .int32, values: [1, 1536, 1, Double(index + 1)])
                    .materialize()
            } else if kind != "shift" {
                var slot = [Double](repeating: 0, count: segmented ? 16 : capacity)
                slot[segmented ? step : index] = 1
                a["slot"] = try TensorValues(shape: [1, 1, 1, slot.count], dtype: .float16, values: slot)
                    .materialize()
            }
            arguments.append(a)
        }
        let slots = arguments
        let initialKV = zero
        @Sendable func read(_ tensors: Recurrent.Tensors, _ step: Int) throws -> [Float16] {
            let span = step == 0 ? n : full ? n + 16 : 1
            let position = step == 0 ? n - 1 : full ? n + step - 1 : 0
            guard let y = tensors["y"], y.scalarType == .float16, y.shape == [1, 768, 1, span],
                y.interleaveLayout == nil
            else { throw AdaptiveError("wrong output") }
            let strides = y.strides
            return y.rawView().withUnsafeBytes { base, _, _ in
                (0..<768).map { c in
                    let i = c * strides[1] + position * strides[3]
                    return base.loadUnaligned(fromByteOffset: i * 2, as: Float16.self)
                }
            }
        }
        return Recurrent.Variant(
            id: id, artifact: artifact, unit: unit, contract: contract,
            supports: { $0.shape == [n] },
            begin: { input in
                var args = ["x": input.features.prompt]
                args["kv"] = initialKV
                return args
            },
            next: { input, i, previous in
                if let trace = input.trace {
                    let relative = try input.features.error(read(previous, i), after: i)
                    trace.values.withLock { $0.append(relative) }
                }
                var args = slots[i]
                args["x"] = full ? input.features.history[i] : input.features.tokens[i]
                return args
            }, finish: { _, count, out in try read(out, count) })
    }
}
