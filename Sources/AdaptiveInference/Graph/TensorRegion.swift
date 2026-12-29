import Foundation

/// A stateless subgraph closed over a single live-in value. Only its last
/// result may escape. All names, dimensions and weights come from the IR.
struct TensorRegion: Sendable {
    let input, output: String
    let inputWidth, outputWidth: Int
    let steps: [TensorProgram.Step]
    let weights: [String: Matrix]
    let widths: [String: Int]

    /// True when every operator in the region computes each row independently
    /// of other rows, making zero-padded `ShapeBucket` execution exact after
    /// slicing back to the original row count.
    var isRowIndependent: Bool {
        steps.allSatisfy { step in
            switch step.kernel {
            case .projection, .bias, .silu, .relu, .sigmoid, .softmax, .identity,
                .normalize, .leakyRelu, .mean, .channel, .unary, .slice,
                .add, .multiply, .binary, .concatenate:
                return true
            case .attention, .convolution, .cumulativeSum, .mixture, .spatial,
                .reduce, .function, .gather, .rotary, .rotaryTable, .recurrent:
                return false
            }
        }
    }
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
    let order: ResidentTensor.Order

    init(
        id: String, target: Target, region: TensorRegion, weightBytes: Int,
        fusedGroups: Int, channelMajor: Bool = false
    ) {
        self.id = target == .gpu && channelMajor ? id + "-cs" : id
        self.target = target
        self.region = region
        self.weightBytes = weightBytes
        self.fusedGroups = fusedGroups
        self.order = target == .gpu && !channelMajor ? .rows : .channels
    }

    /// A separate executable with its own preparation and calibration key.
    func matchingANE() -> Self {
        guard target == .gpu, order == .rows else { return self }
        return Self(
            id: id, target: target, region: region, weightBytes: weightBytes,
            fusedGroups: fusedGroups, channelMajor: true)
    }
}

struct GeneratedPath: Sendable {
    static let empty = GeneratedPath([])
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
                if case .attention(let geometry, _, _) = step.kernel {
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
    private struct Span {
        let start, end: Int
        let input: String
        let gpu, ane: Bool
        let bytes: Int
        var count: Int { end - start + 1 }
    }

    private func intervals(gpu: Bool, ane: Bool, streaming: Bool) -> [Span] {
        var spans = [Span]()
        // Packed IDs are exact Float32 integers. An ANE lowering could
        // narrow a port slice to Float16 before the lookup checks it.
        let indices = Set(steps.flatMap { step -> [String] in
            if case .gather = step.kernel { return step.inputs }
            return []
        })
        for end in steps.indices {
            var needed: Set<String> = [steps[end].name]
            var canGPU = gpu, canANE = ane, bytes = 0
            scan: for start in stride(from: end, through: 0, by: -1) {
                let step = steps[start]
                guard needed.remove(step.name) != nil,
                    start == end || graph.lastUse[step.name]! <= end + 1
                else { break }
                if streaming && step.kernel.requiresCursor { break }
                needed.formUnion(step.inputs)
                canGPU = canGPU && GPURegion.supports(step)
                canANE = canANE && !indices.contains(step.name) && ANEGraph.supports(step)
                if !canGPU && !canANE { break }
                // A lowerer may materialize a shared parameter at each use.
                for key in step.kernel.parameters {
                    guard let weight = weights[key], weight.elements.count <= ((64 << 20) - bytes) / 4 else {
                        break scan
                    }
                    bytes += weight.elements.count * 4
                }
                if needed.count == 1, let source = needed.first {
                    spans.append(Span(start: start, end: end, input: source, gpu: canGPU, ane: canANE, bytes: bytes))
                }
            }
        }
        return spans
    }

    private func block(
        _ span: Span, on target: GeneratedBlock.Target, widths: [String: Int]
    ) -> GeneratedBlock {
        let slice = Array(steps[span.start...span.end])
        let output = steps[span.end].name
        let keys = Set(slice.flatMap { $0.kernel.parameters })
        let region = TensorRegion(
            input: span.input, output: output, inputWidth: widths[span.input]!, outputWidth: widths[output]!,
            steps: slice, weights: Dictionary(uniqueKeysWithValues: keys.map { ($0, weights[$0]!) }), widths: widths)
        return GeneratedBlock(
            id: "\(target.rawValue)-\(span.start)-\(span.end)", target: target, region: region,
            weightBytes: span.bytes, fusedGroups: target.fused ? ANEGraph.fusionCount(region) : 0)
    }

    /// Keep adjacent dense islands on Metal in both expert controls.
    /// The sparse operator itself is never part of these regions.
    func expertContext() -> GeneratedPath {
        guard steps.count <= 128 else { return .empty }
        let spans = intervals(gpu: true, ane: false, streaming: false)
        return covering(spans, on: .metal, fused: false)
    }

    /// Cover pure islands without swallowing a cursor-dependent instruction.
    /// Use the fewest launches for the same coverage. This generates options,
    /// never a performance claim or an unmeasured change of device.
    func streamingPath(on backend: Backend, fused: Bool = false) -> GeneratedPath {
        let spans = intervals(gpu: backend == .metal, ane: backend == .coreMLNeuralEngine, streaming: true)
        return covering(spans, on: backend, fused: fused)
    }

    private func covering(_ spans: [Span], on backend: Backend, fused: Bool = false) -> GeneratedPath {
        let widths = graph.shapes.mapValues { $0.dimensions.last! }
        let byEnd = Dictionary(grouping: spans, by: \.end)
        var covered = [0], launches = [0], choice = [Span?]()
        for i in steps.indices {
            var n = covered[i], count = launches[i]
            var best: Span?
            for span in byEnd[i] ?? [] {
                let score = covered[span.start] + span.count
                let visits = launches[span.start] + 1
                if score > n || (score == n && visits < count) {
                    n = score
                    count = visits
                    best = span
                }
            }
            covered.append(n)
            launches.append(count)
            choice.append(best)
        }
        var result = [GeneratedBlock]()
        var end = steps.count
        while end > 0 {
            guard let span = choice[end - 1] else { end -= 1; continue }
            var item = block(span, on: backend == .metal ? .gpu : .ane, widths: widths)
            if fused && backend == .coreMLNeuralEngine && ANEGraph.canFuse(item.region) {
                item = block(span, on: .fusedANE, widths: widths)
            }
            result.append(item)
            end = span.start
        }
        return GeneratedPath(Array(result.reversed()))
    }

    /// Enumerate closed intervals in execution order. Tracking actual uses
    /// allows an internal fork and join, but never hides a residual needed
    /// later. Separate invocations materialize their public boundaries.
    func generatedPaths(gpu: Bool, ane: Bool, limit: Int) -> [GeneratedPath] {
        guard gpu || ane, limit > 0, steps.count <= 128 else { return [] }
        let widths = graph.shapes.mapValues { $0.dimensions.last! }
        let n = steps.count
        let spans = intervals(gpu: gpu, ane: ane, streaming: false)
        func block(_ span: Span, on target: GeneratedBlock.Target) -> GeneratedBlock {
            self.block(span, on: target, widths: widths)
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

        // A host-only window, index lookup or reduction can separate two
        // expensive regions. Cover both without requiring a single closed
        // prefix/suffix pair. Keep the individual spans as alternatives.
        for backend in [Backend.metal, .coreMLNeuralEngine] {
            let legal = spans.filter { backend == .metal ? $0.gpu : $0.ane }
            guard !legal.isEmpty, !legal.contains(where: { $0.count == n }) else { continue }
            let path = covering(legal, on: backend)
            if path.blocks.count > 1 && RegionCache.canRetain(path) { propose(path.blocks) }
        }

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
            let pairs = before.flatMap { first in
                after.compactMap { second in
                    first.target.backend != second.target.backend ? [first, second] : nil
                }
            }
            // Both sides consume the exact same producer output. Let the
            // scheduler compare a common layout with an explicit transpose.
            // A single row or channel has identical linear offsets already.
            let distinct = rows != 1 && widths[suffix.input] != 1
            // A long list of fusions and attention tiles must not crowd out
            // the opposite direction or the ordinary row-major control.
            for plain in [true, false] {
                let group = pairs.filter { pair in
                    pair.allSatisfy { $0.target == .gpu || $0.target == .ane } == plain
                }
                if distinct {
                    for pair in group { propose(pair.map { $0.matchingANE() }) }
                }
                for pair in group { propose(pair) }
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
