import Foundation
import CoreAI

/// An editable graph has a small, explicit operator set. Weights and dimensions
/// are fixed at import. Intermediate buffers and expression reuse are request-local.
public struct TensorGraph: Workload {
    public struct Step: Sendable {
        public enum Kernel: Hashable, Sendable {
            case projection(String)
            case silu
            case add
            case attention(Attention, causal: Bool)
        }
        let name: String
        let kernel: Kernel
        let inputs: [String]
        public init(_ name: String, _ kernel: Kernel, inputs: [String]) {
            self.name = name
            self.kernel = kernel
            self.inputs = inputs
        }
    }

    /// A prebuilt function may replace the whole graph or a named, contiguous
    /// single-input / single-output region. The caller asserts equivalence.
    /// Automatic placement still requires the normal numerical gate.
    public struct Variant: Sendable {
        public let id: String
        let program: Program
        let entry, input, output, digest: String
        let rows: Int?
        let replacing: [String]
        public init(
            _ id: String, asset: Artifact, preference: Preference, entry: String,
            input: String, output: String, rows: Int? = nil, replacing: [String] = []
        ) async throws {
            try asset.verify()
            try asset.summary.checkStateless(entry: entry)
            let program = try await Program(asset: asset.url, preference: preference, required: [entry])
            guard let d = program.descriptors[entry], d.inputNames == [input], d.outputNames == [output],
                d.stateNames.isEmpty, (rows ?? 1) > 0
            else { throw AdaptiveError("incompatible region") }
            self.id = id
            self.program = program
            self.entry = entry
            self.input = input
            self.output = output
            self.rows = rows
            self.replacing = replacing
            self.digest = asset.digest
        }
    }

    public struct Output: Sendable {
        public let tensor: Matrix
        public let reused: Int
        /// How many independent projection groups actually ran as one product.
        public let fusedGroups: Int
        public let boundaries: Int
    }

    private struct Expression: Hashable {
        let kernel: Step.Kernel
        let inputs: [String]
        let backend: Backend
    }
    private struct Region: Sendable {
        let kernel: Variant
        let input: String
        let output: String
        let hidden: Set<String>
    }
    private struct Placement: Sendable {
        let gpu: Set<String>
        let cuts: Int
        let pointwise: Bool
        let region: Region?
        let fused: Bool
        let attention: AttentionLayout
        let peakHeads: Int
    }

    public let identity: PlanIdentity
    public let baseline = "host"
    public let resident: Set<String>
    public let graph: Dataflow
    public var graphExecutions: [String: GraphExecution] {
        // The first stage describes the input binding. It is not a CPU
        // operation. Packing and returning results are part of the timings.
        Dictionary(uniqueKeysWithValues: identity.routes.map { route in
            let devices = Set(route.stages.dropFirst().map(\.backend))
            return (route.id, devices.count > 1 ? GraphExecution.mixed : .whole)
        })
    }
    private let steps: [Step]
    private let width: Int
    private let weights: [String: Matrix]
    private let placements: [String: Placement]
    private let metal: MetalExecutor?
    private let groups: [String: ProjectionGroup]
    private let maxScoreElements: Int
    private let liveBytesPerRow: Int
    private let mixed: Set<String>

    public init(
        inputWidth: Int, steps declared: [Step], weights: [String: Matrix], metal: MetalExecutor? = nil,
        variants: [Variant] = [], maxPlacements: Int = 16, maxScoreElements: Int = 1 << 26,
        output: String? = nil
    ) throws {
        guard let last = declared.last, (1...128).contains(maxPlacements), inputWidth > 0 else {
            throw AdaptiveError("invalid graph or placement limit")
        }
        try require((1...(Int.max / 4)).contains(maxScoreElements), "invalid attention score budget")
        self.maxScoreElements = maxScoreElements
        self.weights = weights
        self.metal = metal
        width = inputWidth
        var nodes: [Dataflow.Node] = [try .init("input", .input(TensorShape([-1, inputWidth])))]
        var definitions = [String: Step]()
        var tokens = [String: [String]]()
        var digests = [String: String]()
        for step in declared {
            let op: Dataflow.Operation
            var signature = [step.name, String(step.inputs.count)] + step.inputs
            switch step.kernel {
            case .projection(let id):
                guard let weight = weights[id] else { throw AdaptiveError("missing projection \(id)") }
                op = .linear(channels: weight.rows)
                let digest = digests[id] ?? weight.elements.withUnsafeBytes { Evidence.digest(Data($0)) }
                digests[id] = digest
                signature += ["projection", id, String(weight.rows), String(weight.columns), digest]
            case .silu: op = .activation; signature.append("silu")
            case .add: op = .residual; signature.append("add")
            case .attention(let heads, let causal):
                op = .attention(heads)
                signature += [
                    "attention", String(heads.heads), String(heads.kvHeads), String(heads.width),
                    String(causal),
                ]
            }
            tokens[step.name] = signature
            definitions[step.name] = step
            nodes.append(.init(step.name, op, inputs: step.inputs))
        }
        let graph: Dataflow
        let shapes: [String: TensorShape]
        if let output {
            try require(output != "input", "expected a computed output")
            (graph, shapes) = try Dataflow.imported(nodes, outputs: [output])
        } else {
            graph = try Dataflow(nodes, outputs: [last.name])
            shapes = graph.shapes
        }
        // Check the external weights of discarded branches as well. The
        // Dataflow operation itself knows only the number of output channels.
        for step in declared {
            if case .projection(let id) = step.kernel {
                try require(
                    shapes[step.inputs[0]]?.dimensions.last == weights[id]?.columns, "weight shape mismatch")
            }
        }
        nodes = graph.nodes
        self.graph = graph
        let steps = nodes.compactMap { definitions[$0.name] }
        self.steps = steps
        let linear = steps.compactMap { step -> String? in
            if case .projection = step.kernel { return step.name }
            return nil
        }
        let signature = ["input", String(inputWidth), String(maxScoreElements)]
            + steps.flatMap { tokens[$0.name]! }
        let unit = try graph.analyze(specializations: ["input": [1, inputWidth]])
        self.liveBytesPerRow = unit.peakBytes
        let projections = ProjectionGroup.discover(steps, weights: weights)
        self.groups = projections
        let heads =
            steps.compactMap { step -> Int? in
                if case .attention(let geometry, _) = step.kernel { return geometry.heads }
                return nil
            }.max() ?? 0
        var candidates = [Route]()
        var placements = [String: Placement]()
        func register(
            _ id: String, gpu: Set<String>, pointwise: Bool = false, region: Region? = nil,
            fused: Bool = false, attention: AttentionLayout = .streamed
        ) throws {
            guard placements[id] == nil else { throw AdaptiveError("duplicate placement \(id)") }
            if placements.count >= maxPlacements { return }
            var stages = [Route.Stage]()
            var peak = 0
            for node in nodes {
                if let region, region.hidden.contains(node.name) || region.output == node.name {
                    let item = region.kernel
                    let stamp = try Evidence.digest(
                        Evidence.data([
                            item.digest, item.entry, item.input, item.output,
                            item.rows.map(String.init) ?? "dynamic", region.input, region.output,
                        ]))
                    stages.append(.init(node.name, on: .coreAI(item.program.preference), variant: stamp))
                } else {
                    let variant: String
                    switch node.operation {
                    case .attention(let geometry):
                        peak = max(peak, geometry.heads)
                        variant = attention.rawValue
                    case .linear where fused && projections[node.name] != nil: variant = "fused"
                    case .linear where pointwise: variant = "bc1s"
                    default: variant = "row"
                    }
                    stages.append(
                        .init(
                            node.name, on: gpu.contains(node.name) ? .metal : .accelerate,
                            variant: variant))
                }
            }
            let cuts = try graph.cuts(
                for: Dictionary(uniqueKeysWithValues: stages.map { ($0.name, $0.backend) }))
            placements[id] = Placement(
                gpu: gpu, cuts: cuts.count, pointwise: pointwise, region: region,
                fused: fused, attention: attention, peakHeads: peak)
            candidates.append(Route(id, stages: stages))
        }
        try register("host", gpu: [])
        for variant in variants {
            let region = try Self.region(for: variant, in: steps, graph: graph)
            try register(variant.id, gpu: [], region: region)
            let remaining = Set(linear).subtracting(region.hidden).subtracting([region.output])
            if !remaining.isEmpty && metal != nil {
                try register(variant.id + "/mps", gpu: remaining, region: region)
            }
        }
        if !linear.isEmpty {
            if metal != nil { try register("mps", gpu: Set(linear)) }
            try register("channels", gpu: [], pointwise: true)
        }
        if !projections.isEmpty {
            try register("fused", gpu: [], fused: true)
            if metal != nil { try register("fused/mps", gpu: Set(linear), fused: true) }
        }
        if heads > 0 {
            var layouts: [AttentionLayout] = [.batched, .heads, .tile256, .tile512]
            if heads > 2 { layouts.append(.pairs) }
            for layout in layouts {
                try register("attention/" + layout.rawValue, gpu: [], attention: layout)
            }
        }
        var mixed = Set<String>()
        if metal != nil && linear.count > 1 && placements.count < maxPlacements {
            let movable = Set(linear)
            let menus = Dictionary(uniqueKeysWithValues: nodes.map { node -> (String, [Backend]) in
                (node.name, movable.contains(node.name) ? [.accelerate, .metal] : [.accelerate])
            })
            // Both anchors are registered above. All projections preserve
            // rows, so one row suffices for structural exploration.
            let choices = try graph.placements(
                on: menus, limit: maxPlacements - placements.count + 2, shapes: ["input": [1, inputWidth]])
            for choice in choices {
                let gpu = Set(linear.filter { choice[$0] == .metal })
                if gpu.isEmpty || gpu.count == linear.count { continue }
                let id: String
                if gpu == Set(linear.prefix(gpu.count)) { id = "prefix-\(gpu.count)" }
                else if gpu == Set(linear.suffix(gpu.count)) { id = "suffix-\(gpu.count)" }
                else {
                    id = "split-" + linear.indices.filter { gpu.contains(linear[$0]) }
                        .map { String($0) }.joined(separator: "-")
                }
                try register(id, gpu: gpu)
                mixed.insert(id)
            }
        }
        self.mixed = mixed
        identity = try PlanIdentity(
            model: Evidence.digest(Evidence.data(signature)),
            revision: "tensor-graph-v6", routes: candidates)
        resident = Set(candidates.map(\.id))
        self.placements = placements
    }

    private static func region(for variant: Variant, in steps: [Step], graph: Dataflow) throws -> Region {
        let names = variant.replacing.isEmpty ? steps.map(\.name) : variant.replacing
        guard let first = names.first, let output = names.last,
            let start = steps.firstIndex(where: { $0.name == first }),
            names.count <= steps.count - start
        else { throw AdaptiveError("unknown compiled region") }
        let slice = steps[start..<(start + names.count)]
        let inputs = Set(slice.flatMap(\.inputs)).subtracting(names)
        guard names == slice.map(\.name), inputs.count == 1, let input = inputs.first,
            names.dropLast().allSatisfy({ (graph.lastUse[$0] ?? Int.max) <= start + names.count }),
            let d = variant.program.descriptors[variant.entry],
            case .ndArray(let x) = d.inputDescriptor(of: variant.input),
            case .ndArray(let y) = d.outputDescriptor(of: variant.output)
        else { throw AdaptiveError("region is not closed or contiguous") }
        for (port, node) in [(x, input), (y, output)] {
            let shape = port.shape
            try require(
                port.scalarType == .float32 && shape.count == 3 && (shape[0] == 1 || shape[0] == -1)
                    && (shape[1] == -1 || shape[1] == variant.rows)
                    && shape[2] == graph.shapes[node]?.dimensions.last, "compiled boundary mismatch")
        }
        return Region(kernel: variant, input: input, output: output, hidden: Set(names.dropLast()))
    }

    public func classify(_ input: Matrix) throws -> RequestClass {
        try require(input.columns == width, "incorrect graph input channels")
        return RequestClass("forward", shape: [input.rows, width])
    }

    private func scores(_ request: RequestClass, on id: String) -> Int? {
        guard request.phase == "forward", request.expectedSteps == 0, request.shape.count == 2,
            let rows = request.shape.first, rows > 0, request.shape[1] == width, let p = placements[id]
        else { return nil }
        if let n = p.region?.kernel.rows, n != rows { return nil }
        return p.attention.scores(rows: rows, heads: p.peakHeads, limit: maxScoreElements)
    }

    public func available(for request: RequestClass) async -> Set<String> {
        resident.filter { scores(request, on: $0) != nil }
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        guard let count = scores(request, on: route) else { throw AdmissionFailure.unavailable }
        // Every native operation preserves rows. These bytes exclude weights
        // and private driver allocations, and are a logical admission floor.
        let rows = request.shape[0]
        guard liveBytesPerRow <= resources.available / rows else { throw AdmissionFailure.insufficientMemory }
        let remaining = resources.available - liveBytesPerRow * rows
        guard count <= remaining / 4 else { throw AdmissionFailure.insufficientMemory }
        if placements[route]?.fused == true {
            for (name, group) in groups where group.outputs.first == name {
                try group.checkTemporaryBytes(rows: rows, available: remaining)
            }
        }
    }

    /// Screen only interchangeable, unfused cuts. A region, layout change
    /// or fused product has a different cost structure and keeps its own slot.
    public func calibrationRoutes(_ input: Matrix, candidates: Set<String>) async throws -> Set<String> {
        let partial = candidates.intersection(mixed)
        let budget = 4
        guard partial.count > budget && candidates.contains(baseline) && candidates.contains("mps") else {
            return candidates
        }
        let request = try classify(input)
        let routes = identity.routes.filter { partial.contains($0.id) }
        var samples = [String: [Backend: [Double]]]()
        do {
            // Qualification already executed both anchors. Alternate them and
            // profile their real, fenced calls on a development example only.
            for round in 0..<3 {
                for id in (round == 1 ? ["mps", baseline] : [baseline, "mps"]) {
                    try Task.checkCancellation()
                    try await admit(request, route: id, resources: .current())
                    let run = try await evaluate(input, route: id, profile: true)
                    // Splitting identical expressions can change the reuse
                    // count. A missing measurement is never a free operation.
                    guard run.output.reused == 0, let placement = placements[id],
                        run.times.count == steps.count
                    else { return candidates }
                    for (name, ms) in run.times {
                        guard ms.isFinite && ms > 0 else { return candidates }
                        let device: Backend = placement.gpu.contains(name) ? .metal : .accelerate
                        samples[name, default: [:]][device, default: []].append(ms)
                    }
                }
            }
        } catch is CancellationError { throw CancellationError() } catch {
            try Task.checkCancellation()
            return candidates
        }
        let controls = identity.routes.filter { $0.id == baseline || $0.id == "mps" }
        let selected = try Self.shortlist(
            graph, routes: routes, controls: controls, samples: samples, shape: request.shape, budget: budget)
        return candidates.subtracting(partial).union(selected)
    }

    public func execute(_ input: Matrix, route: String) async throws -> Output {
        try await evaluate(input, route: route, profile: false).output
    }

    private func evaluate(_ input: Matrix, route: String, profile: Bool) async throws -> (
        output: Output, times: [String: Double]
    ) {
        var times = [String: Double]()
        let request = try classify(input)
        guard let placement = placements[route], scores(request, on: route) != nil else {
            throw AdmissionFailure.unavailable
        }
        var values = ["input": input]
        var reused = 0, fusedGroups = 0
        var memo = [Expression: Matrix]()
        func key(_ step: Step) -> Expression {
            Expression(
                kernel: step.kernel, inputs: step.inputs,
                backend: placement.gpu.contains(step.name) ? .metal : .accelerate)
        }
        let visible = steps.filter { step in
            guard let region = placement.region else { return true }
            return !region.hidden.contains(step.name) && region.output != step.name
        }
        var remaining = Dictionary(grouping: visible, by: key).mapValues(\.count)
        for (index, step) in steps.enumerated() {
            if let region = placement.region {
                if region.hidden.contains(step.name) { continue }
                if region.output == step.name {
                    let variant = region.kernel
                    guard let arg = values[region.input], let n = graph.shapes[region.output]?.dimensions.last,
                        variant.rows == nil || variant.rows == arg.rows
                    else {
                        throw AdaptiveError("missing input or wrong function specialization")
                    }
                    let x = try NDArray(arg.elements, [1, arg.rows, arg.columns])
                    let y = try await variant.program.run(variant.entry, inputs: [variant.input: x])
                    let scores = try y.tensor(variant.output).values(Float.self, shape: [1, arg.rows, n])
                    values[step.name] = try Matrix(rows: arg.rows, columns: n, scores)
                    if let use = graph.lastUse[region.input], use <= index + 1 {
                        values.removeValue(forKey: region.input)
                    }
                    continue
                }
            }
            if placement.fused, let group = groups[step.name] {
                guard step.name == group.outputs.first else { continue }
                guard let arg = values[group.input] else { throw AdaptiveError("missing projection source") }
                let device: ProjectionDevice
                if placement.gpu.contains(step.name), let metal {
                    device = .gpu(metal)
                } else {
                    device = .cpu
                }
                let split = try device.fused(arg, weights: group.matrices)
                for (name, matrix) in zip(group.outputs, split) { values[name] = matrix }
                fusedGroups += 1
                if graph.lastUse[group.input] == index + group.outputs.count {
                    values.removeValue(forKey: group.input)
                }
                continue
            }
            let expression = key(step)
            remaining[expression, default: 1] -= 1
            if let value = memo[expression] {
                reused += 1
                values[step.name] = value
                if remaining[expression] == 0 { memo.removeValue(forKey: expression) }
            } else {
                let args = try step.inputs.map { key -> Matrix in
                    guard let arg = values[key] else { throw AdaptiveError("missing intermediate") }
                    return arg
                }
                let tick = profile ? ContinuousClock.now : nil
                let y: Matrix
                switch step.kernel {
                case .projection(let name):
                    let device: ProjectionDevice
                    if placement.gpu.contains(step.name), let metal {
                        device = .gpu(metal)
                    } else {
                        device = .cpu
                    }
                    let parameter = weights[name]!
                    y =
                        try placement.pointwise
                        ? device.pointwise(args[0].transpose(), weights: parameter).transpose()
                        : device.project(args[0], weights: parameter)
                case .silu: y = try args[0].silu()
                case .add: y = try args[0].combine(args[1], +)
                case .attention(let geometry, let causal):
                    y = try geometry.evaluate(
                        query: args[0], key: args[1], value: args[2], causalOffset: causal ? 0 : nil,
                        strategy: placement.attention.strategy(
                            rows: args[0].rows, heads: geometry.heads,
                            limit: maxScoreElements))
                }
                if let tick { times[step.name] = milliseconds(.now - tick) }
                values[step.name] = y
                if remaining[expression, default: 0] > 0 { memo[expression] = y }
            }
            for arg in step.inputs where graph.lastUse[arg] == index + 1 { values.removeValue(forKey: arg) }
        }
        guard let result = values[graph.outputs[0]] else { throw AdaptiveError("missing graph output") }
        let output = Output(tensor: result, reused: reused, fusedGroups: fusedGroups, boundaries: placement.cuts)
        return (output, times)
    }
}
