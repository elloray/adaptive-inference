import Foundation

/// A stateless subgraph closed over a single live-in value. Only its last
/// result may escape. All names, dimensions and weights come from the IR.
struct TensorRegion: Sendable {
    let input, output: String
    let inputWidth, outputWidth: Int
    let steps: [TensorProgram.Step]
    let weights: [String: Matrix]
    let widths: [String: Int]
}

struct GeneratedBlock: Sendable {
    enum Target: String, Sendable {
        case gpu, ane, fusedANE, tileANE, fusedTileANE
        var fused: Bool { self == .fusedANE || self == .fusedTileANE }
        var tiled: Bool { self == .tileANE || self == .fusedTileANE }
        var backend: Backend { self == .gpu ? .metal : .coreMLNeuralEngine }
    }
    let id: String
    let target: Target
    let region: TensorRegion
    let weightBytes: Int
    let fusedGroups: Int
}

struct GeneratedPath: Sendable {
    let blocks: [GeneratedBlock]
    let owner: [String: Int]
    let denseHeads, tiledHeads: Int
    let maxWidth: Int
    var id: String { "generated/" + blocks.map(\.id).joined(separator: "+") }

    init(_ blocks: [GeneratedBlock]) {
        self.blocks = blocks
        var owner = [String: Int]()
        var heads = 0, tiled = 0, width = 0
        for (i, block) in blocks.enumerated() {
            width = max(width, block.region.inputWidth, block.region.outputWidth)
            for step in block.region.steps {
                owner[step.name] = i
                if case .attention(let geometry, _) = step.kernel {
                    if block.target.tiled { tiled = max(tiled, geometry.heads) }
                    else { heads = max(heads, geometry.heads) }
                }
            }
        }
        self.owner = owner
        denseHeads = heads
        tiledHeads = tiled
        maxWidth = width
    }
}

extension TensorProgram {
    /// Enumerate closed intervals in execution order. Tracking actual uses
    /// allows an internal fork and join, but never hides a residual needed
    /// later. Separate invocations materialize their public boundaries.
    func generatedPaths(gpu: Bool, ane: Bool, limit: Int) -> [GeneratedPath] {
        guard gpu || ane, limit > 0, steps.count <= 128 else { return [] }
        struct Span {
            let start, end: Int
            let input: String
            let gpu, ane: Bool
            let bytes: Int
            var count: Int { end - start + 1 }
        }
        let widths = graph.shapes.mapValues { $0.dimensions.last! }
        let n = steps.count
        var spans = [Span]()
        for end in steps.indices {
            var needed: Set<String> = [steps[end].name]
            var canGPU = gpu, canANE = ane, bytes = 0
            for start in stride(from: end, through: 0, by: -1) {
                let step = steps[start]
                guard needed.remove(step.name) != nil,
                    start == end || graph.lastUse[step.name]! <= end + 1
                else { break }
                needed.formUnion(step.inputs)
                canGPU = canGPU && GPURegion.supports(step)
                canANE = canANE && ANEGraph.supports(step)
                if !canGPU && !canANE { break }
                // A lowerer may materialize a shared parameter at each use.
                if let key = step.kernel.parameter, let weight = weights[key] {
                    guard weight.elements.count <= ((64 << 20) - bytes) / 4 else { break }
                    bytes += weight.elements.count * 4
                }
                if needed.count == 1, let source = needed.first {
                    spans.append(Span(start: start, end: end, input: source, gpu: canGPU, ane: canANE, bytes: bytes))
                }
            }
        }
        func block(_ span: Span, on target: GeneratedBlock.Target) -> GeneratedBlock {
            let slice = Array(steps[span.start...span.end])
            let output = steps[span.end].name
            let keys = Set(slice.compactMap { $0.kernel.parameter })
            let region = TensorRegion(
                input: span.input, output: output, inputWidth: widths[span.input]!, outputWidth: widths[output]!,
                steps: slice, weights: weights.filter { keys.contains($0.key) }, widths: widths)
            return GeneratedBlock(
                id: "\(target.rawValue)-\(span.start)-\(span.end)", target: target, region: region,
                weightBytes: span.bytes, fusedGroups: target.fused ? ANEGraph.fusionCount(region) : 0)
        }
        var result = [GeneratedPath]()
        var seen = Set<String>()
        func propose(_ blocks: [GeneratedBlock]) {
            guard result.count < limit else { return }
            let path = GeneratedPath(blocks)
            if seen.insert(path.id).inserted { result.append(path) }
        }
        func alternatives(_ span: Span) -> [GeneratedBlock] {
            var variants = [GeneratedBlock]()
            if span.gpu { variants.append(block(span, on: .gpu)) }
            guard span.ane else { return variants }
            let plain = block(span, on: .ane)
            variants.append(plain)
            let canFuse = ANEGraph.canFuse(plain.region)
            if canFuse { variants.append(block(span, on: .fusedANE)) }
            let attention = plain.region.steps.contains { step in
                if case .attention = step.kernel { return true }
                return false
            }
            if attention && (rows ?? Int.max) > ANEGraph.queryTile {
                variants.append(block(span, on: .tileANE))
                if canFuse { variants.append(block(span, on: .fusedTileANE)) }
            }
            return variants
        }
        func offer(_ span: Span) {
            for variant in alternatives(span) { propose([variant]) }
        }
        if let all = spans.first(where: { $0.count == n }) { offer(all) }
        guard n > 1, result.count < limit else { return result }

        // Try cheap interfaces first, then balanced depths. These are
        // proposal priorities, never estimates of device execution time.
        let left = Dictionary(uniqueKeysWithValues: spans.filter { $0.start == 0 }.map { ($0.end, $0) })
        let right = spans.filter { $0.end == n - 1 && $0.start > 0 }.sorted {
            let x = widths[$0.input]!, y = widths[$1.input]!
            if x != y { return x < y }
            let a = abs(n - 2 * $0.count), b = abs(n - 2 * $1.count)
            return a == b ? $0.start < $1.start : a < b
        }
        for suffix in right {
            guard let prefix = left[suffix.start - 1], steps[prefix.end].name == suffix.input else { continue }
            let before = alternatives(prefix), after = alternatives(suffix)
            // Compare both device directions and both host remainders.
            // Include the same legal rewrites inside a heterogeneous path.
            for first in before {
                for second in after where first.target.backend != second.target.backend {
                    propose([first, second])
                }
            }
            for variant in before + after { propose([variant]) }
            if result.count >= limit { return result }
        }
        // A CPU-only operation or escaping edge can rule out every
        // full-coverage split. Try eligible islands with a host remainder.
        let partial = spans.filter { $0.count < n }.sorted {
            if $0.count != $1.count { return $0.count > $1.count }
            return $0.start < $1.start
        }
        for span in partial {
            if result.count >= limit { break }
            offer(span)
        }
        return result
    }
}
