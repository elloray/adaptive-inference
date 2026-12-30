import Foundation
import Metal

extension MixtureOfExperts {
    /// Lower only the input-independent set of always-on experts. The router
    /// and sparse bank are intentionally absent from the compiled model.
    func sharedRegion(_ weights: [String: Matrix], geometry g: Geometry) throws -> TensorRegion? {
        guard !shared.isEmpty else { return nil }
        let input = "x"
        var steps = [TensorProgram.Step]()
        var widths = [input: g.input]
        var parameters = [String: Matrix]()
        func append(_ kernel: TensorProgram.Step.Kernel, _ args: [String], _ width: Int) -> String {
            let name = "e\(steps.count)"
            steps.append(.init(name, kernel, inputs: args))
            widths[name] = width
            return name
        }
        func project(_ key: String, _ x: String) throws -> String {
            guard let w = weights[key] else { throw AdaptiveError("missing shared expert weight") }
            parameters[key] = w
            return append(.projection(key), [x], w.rows)
        }
        var sum: String?
        for expert in shared {
            let up = try project(expert.up, input)
            var value = up
            if let down = expert.down {
                let t = try expert.gate.map { try project($0, input) } ?? up
                let activation: TensorProgram.Step.Kernel
                switch expert.activation ?? .silu {
                case .silu: activation = .silu
                case .relu: activation = .relu
                case .geluTanh: activation = .unary(.geluTanh)
                }
                let hidden = append(activation, [t], widths[up]!)
                let product = expert.gate == nil ? hidden : append(.multiply, [hidden, up], widths[up]!)
                value = try project(down, product)
            }
            sum = sum.map { append(.add, [$0, value], g.output) } ?? value
        }
        guard var output = sum else { return nil }
        if let sharedGate {
            let gate = append(.sigmoid, [try project(sharedGate, input)], 1)
            output = append(.binary(.multiply), [output, gate], g.output)
        }
        return TensorRegion(
            input: input, output: output, inputWidth: g.input, outputWidth: g.output, steps: steps,
            weights: parameters, widths: widths)
    }
}

/// One heterogeneous node still has one published value and one graph
/// lifetime. The GPU always owns the reduction and final output.
struct ExpertPlan: Sendable {
    enum Mode: String, Hashable, Sendable {
        case gpu = "moe/metal"
        case parallel = "moe/ane+metal"
    }

    struct Layer: Sendable {
        let name: String
        let definition: MixtureOfExperts
        let geometry: MixtureOfExperts.Geometry
        let shared: GeneratedBlock?
        var split: Bool { shared?.target.backend == .coreMLNeuralEngine }
        var order: ResidentTensor.Order { split ? .channels : .rows }

        /// Include the immutable bank, all scratch visible to Adaptive and
        /// one fallback copy. Opaque driver allocations are additional.
        func footprint(rows: Int) throws -> (scratch: Int, largest: Int) {
            let g = geometry
            let e = definition.routed.count, k = definition.topK
            let lengths = [
                [rows, g.input], [rows, g.output], [g.packedElements], [e, 5],
                [rows, e], [rows, k], [rows, k], [rows, k, max(1, g.maxHidden)], [1],
            ]
            var largest = 0, scratch = 0
            for (i, dimensions) in lengths.enumerated() {
                let n = try product(dimensions + [4])
                guard n / 4 <= Int(UInt32.max) else { throw AdmissionFailure.insufficientMemory }
                largest = max(largest, n)
                if i >= 4 { scratch += n }
            }
            if rows > 1 {
                let slotOut = try product([rows, k, g.output, 4])
                guard slotOut / 4 <= Int(UInt32.max) else { throw AdmissionFailure.insufficientMemory }
                let clusterScratch = try product([e, 16]) + product([rows, k, 4]) + 64
                largest = max(largest, slotOut)
                scratch += slotOut + clusterScratch
            }
            if let shared {
                let width = shared.target.fused ? max(g.sharedWorkingWidth, g.fusedWidth) : g.sharedWorkingWidth
                let temporary = try product([rows, width, 4])
                guard temporary / 4 <= Int(Int32.max) else { throw AdmissionFailure.insufficientMemory }
                largest = max(largest, temporary)
                scratch += temporary * 3 + rows * g.output * 8
            }
            // One common input view plus the unpublished routed result.
            return (scratch + rows * (g.input + g.output) * 4, largest)
        }
    }

    let mode: Mode
    let layers: [Layer]
    let shared: GeneratedPath
    let bankBytes, parameterBytes: Int
    static let bankKey = "moe/routed-bank"

    var keys: Set<String> { Set(shared.blocks.map(\.id)).union([Self.bankKey]) }
    var splitNames: Set<String> { Set(layers.filter(\.split).map(\.name)) }

    /// Keep a feeding GPU island in channel order if that removes a
    /// transpose without taking a row view away from another consumer.
    /// An earlier MoE always produces rows, so do not simply move the
    /// conversion from the end of a block to its beginning.
    func negotiate(_ path: GeneratedPath, program: TensorProgram) -> GeneratedPath {
        guard mode == .parallel, !path.blocks.isEmpty else { return path }
        let split = splitNames
        let feeds = Set(program.steps.filter { split.contains($0.name) }.flatMap(\.inputs))
        let others = Set(program.steps.filter { !split.contains($0.name) }.flatMap(\.inputs))
        let rowWriters = Set(layers.map(\.name))
        return GeneratedPath(path.blocks.map { block in
            let source = block.region.input
            guard block.target == .gpu, feeds.contains(block.region.output),
                !others.contains(block.region.output), !rowWriters.contains(source),
                path.owner[source] == nil else { return block }
            let inside = Set(block.region.steps.map(\.name))
            let external = program.steps.contains { !inside.contains($0.name) && $0.inputs.contains(source) }
            return external ? block : block.matchingANE()
        })
    }

    init?(_ program: TensorProgram, mode: Mode, metal: MetalExecutor?, hardware: HardwareProfile) throws {
        guard let metal, hardware.metal != nil else { return nil }
        if mode == .parallel {
            guard hardware.neuralEngines > 0, metal.device.hasUnifiedMemory else { return nil }
        }
        var layers = [Layer]()
        var bank = 0, dense = 0
        for (index, step) in program.steps.enumerated() {
            guard case .mixture(let layer) = step.kernel else { continue }
            let g = try layer.geometry(program.weights)
            // Bound index arithmetic, serial top-k work and graph expansion.
            // A model outside these limits keeps the checked host lowering.
            guard g.packedElements <= min(Int(Int32.max), metal.device.maxBufferLength / 4),
                layer.routed.count <= 65_536 / layer.topK, layer.shared.count <= 128,
                g.sharedMACs <= Int(Int32.max) / 4
            else { return nil }
            let bytes = g.packedElements * 4 + layer.routed.count * 20
            guard bytes <= Int.max - bank, g.sharedMACs <= (Int.max - dense) / 4 else { return nil }
            bank += bytes
            dense += g.sharedMACs * 4
            var shared: GeneratedBlock?
            if let region = try layer.sharedRegion(program.weights, geometry: g) {
                let target: GeneratedBlock.Target = mode == .gpu ? .gpu : (ANEGraph.canFuse(region) ? .fusedANE : .ane)
                shared = GeneratedBlock(
                    id: "moe/\(index)/\(target.rawValue)", target: target, region: region,
                    weightBytes: g.sharedMACs * 4, fusedGroups: target.fused ? ANEGraph.fusionCount(region) : 0)
            }
            layers.append(Layer(name: step.name, definition: layer, geometry: g, shared: shared))
        }
        guard !layers.isEmpty, mode == .gpu || layers.contains(where: \.split),
            dense <= Int.max - bank, UInt64(bank + dense) <= metal.device.recommendedMaxWorkingSetSize
        else { return nil }
        self.mode = mode
        self.layers = layers
        self.shared = GeneratedPath(layers.compactMap(\.shared))
        bankBytes = bank
        parameterBytes = bank + dense
    }

    func footprint(rows: Int, hardware: HardwareProfile) throws -> (scratch: Int, largest: Int) {
        var peak = 0, largest = 0
        for layer in layers {
            let bytes = try layer.footprint(rows: rows)
            peak = max(peak, bytes.scratch)
            largest = max(largest, bytes.largest)
        }
        guard largest <= (hardware.maxBuffer ?? 0), peak <= Int.max - parameterBytes,
            UInt64(peak + parameterBytes) <= (hardware.metalWorkingSet ?? 0)
        else { throw AdmissionFailure.insufficientMemory }
        return (peak, largest)
    }
}

extension ExpertPlan.Layer {
    var stage: Route.Stage {
        .init(
            name, on: .metal, variant: shared?.id ?? "moe/routed",
            parallelBackend: split ? .coreMLNeuralEngine : nil)
    }
}
