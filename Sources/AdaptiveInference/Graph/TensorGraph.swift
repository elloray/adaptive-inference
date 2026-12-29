import Foundation
import CoreAI

/// Editable graphs bind immutable weights and channel dimensions at import.
/// Row count can vary. Intermediates and expression reuse are request-local.
public struct TensorGraph: Workload {
    public typealias Step = TensorProgram.Step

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
        public let residency: TensorResidency
    }

    private struct Expression: Hashable, Sendable {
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
    /// Lower the host portions once. A generated block is one instruction,
    /// regardless of how many original operators it replaces. Preserve the
    /// original indices for last-use release and diagnostic timing.
    private struct Schedule: Sendable {
        enum Action: Sendable {
            case native(Expression)
            case expert
            case generated(Int, GeneratedBlock)
            case supplied(Region)
            case fused(ProjectionGroup)
        }

        let instructions: [(Int, Action)]
        let readers: [Expression: Int]

        init(
            _ steps: [Step], gpu: Set<String>, generated: GeneratedPath?,
            supplied: Region?, groups: [String: ProjectionGroup], expertNames: Set<String>
        ) {
            var instructions = [(Int, Action)]()
            var readers = [Expression: Int]()
            for (index, step) in steps.enumerated() {
                if expertNames.contains(step.name) {
                    instructions.append((index, .expert))
                } else if let generated, let slot = generated.owner[step.name] {
                    let block = generated.blocks[slot]
                    if step.name == block.region.output { instructions.append((index, .generated(slot, block))) }
                } else if let supplied, supplied.hidden.contains(step.name) || supplied.output == step.name {
                    if step.name == supplied.output { instructions.append((index, .supplied(supplied))) }
                } else if let group = groups[step.name] {
                    if step.name == group.outputs.first { instructions.append((index, .fused(group))) }
                } else {
                    let key = Expression(
                        kernel: step.kernel, inputs: step.inputs,
                        backend: gpu.contains(step.name) ? .metal : .accelerate)
                    instructions.append((index, .native(key)))
                    readers[key, default: 0] += 1
                }
            }
            self.instructions = instructions
            self.readers = readers
        }
    }

    private struct Placement: Sendable {
        let schedule: Schedule
        let gpu: Set<String>
        let cuts: Int
        let pointwise: Bool
        let region: Region?
        let generated: GeneratedPath?
        let experts: ExpertPlan?
        let fused: Bool
        let attention: AttentionLayout
        let peakHeads: Int
    }

    public let identity: PlanIdentity
    public let baseline = "host"
    public let resident: Set<String>
    public let program: TensorProgram
    private let compiled: RegionCache
    let expertCache: ExpertCache?
    public let graph: Dataflow
    public var graphExecutions: [String: GraphExecution] {
        // The first stage describes the input binding. It is not a CPU
        // operation. Packing and returning results are part of the timings.
        Dictionary(uniqueKeysWithValues: identity.routes.map { route in
            let devices = Set(route.stages.dropFirst().flatMap(\.backends))
            return (route.id, devices.count > 1 ? GraphExecution.mixed : .whole)
        })
    }
    private let steps: [Step]
    private let width: Int
    private let weights: [String: Matrix]
    private let placements: [String: Placement]
    let metal: MetalExecutor?
    private let groups: [String: ProjectionGroup]
    private let maxScoreElements: Int
    private let liveBytesPerRow: Int
    private let mixed: Set<String>

    public init(
        inputWidth: Int, steps declared: [Step], weights: [String: Matrix], metal: MetalExecutor? = nil,
        variants: [Variant] = [], maxPlacements: Int = 16, maxScoreElements: Int = 1 << 26,
        output: String? = nil
    ) throws {
        guard let last = declared.last else { throw AdaptiveError("empty tensor graph") }
        let program = try TensorProgram(
            input: "input", inputWidth: inputWidth, rows: nil, steps: declared, weights: weights,
            output: output ?? last.name, preserveOrder: output == nil)
        // Keep the explicit placement menu of the original low-level initializer.
        try self.init(
            program: program, metal: metal, variants: variants, maxPlacements: maxPlacements,
            maxScoreElements: maxScoreElements, generateRegions: false)
    }

    /// Build a bounded menu from the same semantic IR on all devices.
    /// No driver compilation or inference is needed at import time.
    public init(
        program: TensorProgram, metal: MetalExecutor? = (try? MetalExecutor()),
        variants: [Variant] = [], maxPlacements: Int = 32, maxScoreElements: Int = 1 << 26,
        generateRegions: Bool = true, halfPrecisionGPU: Bool? = nil
    ) throws {
        try require((1...128).contains(maxPlacements), "invalid placement limit")
        try require((1...(Int.max / 4)).contains(maxScoreElements), "invalid attention score budget")
        let steps = program.steps, weights = program.weights, inputWidth = program.inputWidth
        let graph = program.graph, nodes = graph.nodes
        self.program = program
        self.graph = graph
        self.steps = steps
        self.maxScoreElements = maxScoreElements
        self.weights = weights
        self.metal = metal
        width = inputWidth
        let hardware = HardwareProfile.current()
        let linear = steps.compactMap { step -> String? in
            if case .projection = step.kernel { return step.name }
            return nil
        }
        let signature = [program.digest, String(maxScoreElements)]
        let unit = try graph.analyze(specializations: ["input": [1, inputWidth]])
        self.liveBytesPerRow = unit.peakBytes
        let projections = ProjectionGroup.discover(steps, weights: weights)
        self.groups = projections
        let heads =
            steps.compactMap { step -> Int? in
                if case .attention(let geometry, _, _) = step.kernel { return geometry.heads }
                return nil
            }.max() ?? 0
        var candidates = [Route]()
        var placements = [String: Placement]()
        func register(
            _ id: String, gpu: Set<String>, pointwise: Bool = false, region: Region? = nil,
            fused: Bool = false, attention: AttentionLayout = .streamed, generated: GeneratedPath? = nil,
            experts: ExpertPlan? = nil
        ) throws {
            guard placements[id] == nil else { throw AdaptiveError("duplicate placement \(id)") }
            if placements.count >= maxPlacements { return }
            let layers = Dictionary(uniqueKeysWithValues: (experts?.layers ?? []).map { ($0.name, $0) })
            var stages = [Route.Stage]()
            var peak = 0
            for node in nodes {
                if let layer = layers[node.name] {
                    stages.append(layer.stage)
                } else if let generated, let slot = generated.owner[node.name] {
                    let block = generated.blocks[slot]
                    stages.append(.init(node.name, on: block.target.backend, variant: block.id))
                } else if let region, region.hidden.contains(node.name) || region.output == node.name {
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
            let schedule = Schedule(
                steps, gpu: gpu, generated: generated, supplied: region, groups: fused ? projections : [:],
                expertNames: Set(layers.keys))
            let extra = layers.values.filter(\.split).count * 2
            placements[id] = Placement(
                schedule: schedule,
                gpu: gpu, cuts: cuts.count + extra, pointwise: pointwise, region: region, generated: generated,
                experts: experts,
                fused: fused, attention: attention, peakHeads: peak)
            let parameters = generated?.blocks.reduce(0) { $0 + $1.weightBytes } ?? 0
            let control = experts?.mode == .parallel ? ExpertPlan.Mode.gpu.rawValue : nil
            candidates.append(Route(
                id, stages: stages, additionalBytes: parameters + (experts?.parameterBytes ?? 0),
                pairedControl: control))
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
        if program.expertWorkspace != nil, placements.count < maxPlacements,
            let gpu = try ExpertPlan(program, mode: .gpu, metal: metal, hardware: hardware)
        {
            let context = generateRegions ? program.expertContext() : .empty
            try register(gpu.mode.rawValue, gpu: [], generated: context, experts: gpu)
            if placements.count < maxPlacements,
                let split = try ExpertPlan(program, mode: .parallel, metal: metal, hardware: hardware)
            {
                try register(
                    split.mode.rawValue, gpu: [], generated: split.negotiate(context, program: program),
                    experts: split)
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
        if generateRegions {
            let paths = program.generatedPaths(
                gpu: metal != nil, ane: hardware.neuralEngines > 0, limit: min(12, maxPlacements - placements.count))
            for path in paths { try register(path.id, gpu: [], generated: path) }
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
            var allChoices = choices
            // Also evaluate the globally optimal O(N * D^2) DP coarse cut using Apple
            // Silicon Roofline priors so non-greedy heterogeneous splits enter the menu.
            if placements.count < maxPlacements {
                let caps = SiliconCapabilities.current(device: metal?.device)
                let priors = SiliconPriors.forCapabilities(caps)
                let stepByName = Dictionary(uniqueKeysWithValues: steps.map { ($0.name, $0) })
                let nodeByName = Dictionary(uniqueKeysWithValues: nodes.map { ($0.name, $0) })
                if let dpChoice = try? graph.dpOptimalPlacement(
                    implementations: menus,
                    stageCost: { name, backend in
                        let macs = unit.multiplyAccumulates[name] ?? 0
                        let outBytes = unit.bytes[name] ?? 0
                        let inBytes = (nodeByName[name]?.inputs ?? []).reduce(0) { $0 + (unit.bytes[$1] ?? 0) }
                        var wBytes = 0
                        if case .projection(let w) = stepByName[name]?.kernel {
                            wBytes = (weights[w]?.elements.count ?? 0) * 2
                        }
                        return priors.estimateStageMS(
                            backend: backend, macs: macs, bytesMoved: outBytes + inBytes + wBytes,
                            precision: .float16)
                    },
                    transitionCost: { prevName, _, _, _ in
                        let bytes = unit.bytes[prevName] ?? 0
                        return priors.crossBackendFenceMS
                            + (Double(bytes) / (max(1.0, priors.memoryBandwidthGBs) * 1e9)) * 1000.0
                    },
                    maxTransitions: 2
                ) {
                    if !allChoices.contains(dpChoice.assignment) {
                        allChoices.append(dpChoice.assignment)
                    }
                }
            }
            for choice in allChoices {
                let gpu = Set(linear.filter { choice[$0] == .metal })
                if gpu.isEmpty || gpu.count == linear.count { continue }
                let id: String
                if gpu == Set(linear.prefix(gpu.count)) { id = "prefix-\(gpu.count)" }
                else if gpu == Set(linear.suffix(gpu.count)) { id = "suffix-\(gpu.count)" }
                else {
                    id = "split-" + linear.indices.filter { gpu.contains(linear[$0]) }
                        .map { String($0) }.joined(separator: "-")
                }
                if placements[id] != nil { continue }
                try register(id, gpu: gpu)
                mixed.insert(id)
            }
        }
        self.mixed = mixed
        identity = try PlanIdentity(
            model: Evidence.digest(Evidence.data(signature)),
            revision: "tensor-graph-v9", routes: candidates, hardware: hardware)
        resident = Set(placements.compactMap { $0.value.generated == nil ? $0.key : nil })
        compiled = try RegionCache(halfPrecisionGPU: halfPrecisionGPU ?? RegionCache.defaultHalfPrecisionGPU)
        expertCache = placements.values.contains(where: { $0.experts != nil }) ? try ExpertCache() : nil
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
        try require(
            (program.rows == nil || program.rows == input.rows) && input.rows <= (program.positionLimit ?? Int.max),
            "incorrect graph row count")
        return RequestClass("forward", shape: [input.rows, width])
    }

    private func scores(_ request: RequestClass, on id: String) -> Int? {
        guard request.phase == "forward", request.expectedSteps == 0, request.shape.count == 2,
            let rows = request.shape.first, rows > 0, request.shape[1] == width, let p = placements[id]
        else { return nil }
        if let n = p.region?.kernel.rows, n != rows { return nil }
        guard program.rows == nil || program.rows == rows, rows <= (program.positionLimit ?? Int.max),
            let host = p.attention.scores(rows: rows, heads: p.peakHeads, limit: maxScoreElements)
        else { return nil }
        if let plan = p.experts, (try? plan.footprint(rows: rows, hardware: identity.hardware)) == nil {
            return nil
        }
        guard let path = p.generated else { return host }
        // A tile contains every key and a bounded query range for every head.
        // This is a logical score limit, not a bound on the driver's allocations.
        var peak = host
        if path.denseHeads > 0 {
            guard rows <= maxScoreElements / rows / path.denseHeads else { return nil }
            peak = max(peak, rows * rows * path.denseHeads)
        }
        if path.tiledHeads > 0 {
            let tile = ANEGraph.queryTile
            guard rows > tile && tile <= maxScoreElements / rows / path.tiledHeads else { return nil }
            peak = max(peak, rows * tile * path.tiledHeads)
        }
        return peak
    }

    public func available(for request: RequestClass) async -> Set<String> {
        Set(placements.keys.filter { scores(request, on: $0) != nil })
    }

    public func residentRoutes(for request: RequestClass) async -> Set<String> {
        guard let rows = request.shape.first else { return resident }
        let warm = await residentBlocks(rows: rows)
        return residentRoutes(readyBlocks: warm)
    }

    func residentRoutes(readyBlocks warm: Set<String>) -> Set<String> {
        resident.union(placements.compactMap { id, placement -> String? in
            guard let path = placement.generated, path.blocks.allSatisfy({ warm.contains($0.id) }) else {
                return nil
            }
            if let plan = placement.experts, !plan.keys.isSubset(of: warm) { return nil }
            return id
        })
    }

    public func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        _ = try await bind(request, route: route, resources: resources)
    }

    public func bind(_ request: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<Matrix, Output>
    {
        try await bind(request, route: route, resources: resources, checkingExperts: false)
    }

    func bind(
        _ request: RequestClass, route: String, resources: Resources, checkingExperts: Bool
    ) async throws -> BoundRoute<Matrix, Output> {
        let bound = try await bindStage(
            request, route: route, resources: resources, checkingExperts: checkingExperts)
        return BoundRoute(reportingSetupMS: bound.setupMS) { input in
            let result = try await bound.run(input).materialized()
            return (result, result.residency)
        }
    }

    struct Completed: Sendable {
        let activation: StageActivation
        let reused, fusedGroups, boundaries: Int
        let residency: TensorResidency

        func materialized() throws -> Output {
            var traffic = residency
            let tensor = try activation.materialize(&traffic)
            return Output(
                tensor: tensor, reused: reused, fusedGroups: fusedGroups, boundaries: boundaries, residency: traffic)
        }
    }

    /// The public forward path still returns a Matrix. A composed stage can
    /// consume the final activation before any host materialization.
    func bindStage(
        _ request: RequestClass, route: String, resources: Resources, checkingExperts: Bool = false
    ) async throws -> BoundRoute<Matrix, Completed> {
        guard let count = scores(request, on: route) else { throw AdmissionFailure.unavailable }
        // Every native operation preserves rows. These bytes exclude weights
        // and private driver allocations, and are a logical admission floor.
        let rows = request.shape[0]
        guard liveBytesPerRow <= resources.available / rows else { throw AdmissionFailure.insufficientMemory }
        var remaining = resources.available - liveBytesPerRow * rows
        if let workspace = program.expertWorkspace, placements[route]?.experts == nil || checkingExperts {
            let bytes = try workspace.bytes(rows)
            guard bytes <= remaining else { throw AdmissionFailure.insufficientMemory }
            remaining -= bytes
        }
        guard count <= remaining / 4 else { throw AdmissionFailure.insufficientMemory }
        if let path = placements[route]?.generated {
            let bytes = path.blocks.reduce(0) { $0 + $1.weightBytes }
            // Charge parameters and two boundary copies in addition to the live tensors.
            var free = remaining - count * 4
            let plan = placements[route]?.experts
            if let plan {
                if plan.mode == .parallel && !resources.permitsExploration(on: identity.hardware) {
                    throw AdmissionFailure.unavailable
                }
                let footprint = try plan.footprint(rows: rows, hardware: identity.hardware)
                guard plan.parameterBytes + footprint.scratch <= free else {
                    throw AdmissionFailure.insufficientMemory
                }
                free -= plan.parameterBytes + footprint.scratch
            }
            guard bytes <= free, path.maxWidth == 0 || rows <= (free - bytes) / 8 / path.maxWidth else {
                throw AdmissionFailure.insufficientMemory
            }
            do {
                let prepared = try await compiled.prepare(path, rows: rows, metal: metal)
                let experts: (layers: [String: ExpertExecution], setupMS: Double)
                if let plan {
                    guard let expertCache, let metal else { throw AdmissionFailure.unavailable }
                    experts = try await expertCache.prepare(
                        plan, rows: rows, regions: compiled, metal: metal, weights: weights)
                } else { experts = ([:], 0) }
                return BoundRoute(reportingSetupMS: prepared.setupMS + experts.setupMS) { input in
                    try require(input.rows == rows, "wrong region specialization")
                    let result = try await self.evaluate(
                        input, route: route, profile: false, executions: prepared.blocks,
                        experts: experts.layers, checkingExperts: checkingExperts).output
                    return (result, result.residency)
                }
            } catch let failure as AdmissionFailure {
                throw failure
            } catch {
                try Task.checkCancellation()
                let source = error as NSError
                throw AdmissionFailure.specialization(domain: source.domain, code: source.code)
            }
        }
        if placements[route]?.fused == true {
            for (name, group) in groups where group.outputs.first == name {
                try group.checkTemporaryBytes(rows: rows, available: remaining)
            }
        }
        return BoundRoute(reportingSetupMS: 0) { input in
            try require(input.rows == rows, "wrong graph specialization")
            let result = try await self.evaluate(input, route: route, profile: false).output
            return (result, result.residency)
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
        let bound = try await bind(classify(input), route: route, resources: .current())
        return try await bound.run(input)
    }

    private func evaluate(
        _ input: Matrix, route: String, profile: Bool, executions: [RegionExecutable] = [],
        experts: [String: ExpertExecution] = [:], checkingExperts: Bool = false
    ) async throws -> (
        output: Completed, times: [String: Double]
    ) {
        var times = [String: Double]()
        let request = try classify(input)
        guard let placement = placements[route], scores(request, on: route) != nil else {
            throw AdmissionFailure.unavailable
        }
        try require(executions.count == (placement.generated?.blocks.count ?? 0), "unbound graph route")
        var values = ActivationStore(input)
        var reused = 0, fusedGroups = 0
        var memo = [Expression: Matrix]()
        var remaining = placement.schedule.readers
        for (index, action) in placement.schedule.instructions {
            try Task.checkCancellation()
            let step = steps[index]
            let expression: Expression
            switch action {
            case .expert:
                guard let expert = experts[step.name], let source = step.inputs.first, let metal else {
                    throw AdaptiveError("unbound expert stage")
                }
                try await values.dispatch(
                    expert, input: source, output: step.name, metal: metal,
                    checking: checkingExperts ? weights : nil)
                fusedGroups += expert.layer.shared?.fusedGroups ?? 0
                if graph.lastUse[source] == index + 1 { values.release(source) }
                continue
            case .generated(let slot, let block):
                let region = block.region
                try await values.dispatch(executions[slot], region: region, metal: metal)
                fusedGroups += block.fusedGroups
                if let last = graph.lastUse[region.input], last <= index + 1 {
                    values.release(region.input)
                }
                continue
            case .supplied(let region):
                let variant = region.kernel
                let arg = try values.host(region.input)
                guard let n = graph.shapes[region.output]?.dimensions.last,
                    variant.rows == nil || variant.rows == arg.rows
                else {
                    throw AdaptiveError("missing input or wrong function specialization")
                }
                let x = try NDArray(arg.elements, [1, arg.rows, arg.columns])
                let y = try await variant.program.run(variant.entry, inputs: [variant.input: x])
                let scores = try y.tensor(variant.output).values(Float.self, shape: [1, arg.rows, n])
                values.recordHostBoundary(arg, outputElements: scores.count)
                values.store(step.name, try Matrix(rows: arg.rows, columns: n, scores))
                if let use = graph.lastUse[region.input], use <= index + 1 {
                    values.release(region.input)
                }
                continue
            case .fused(let group):
                let arg = try values.host(group.input)
                let device: ProjectionDevice
                if placement.gpu.contains(step.name), let metal {
                    device = .gpu(metal)
                } else {
                    device = .cpu
                }
                let split = try device.fused(arg, weights: group.matrices)
                if case .gpu = device {
                    values.recordHostBoundary(arg, outputElements: split.reduce(0) { $0 + $1.elements.count })
                }
                for (name, matrix) in zip(group.outputs, split) { values.store(name, matrix) }
                fusedGroups += 1
                if graph.lastUse[group.input] == index + group.outputs.count {
                    values.release(group.input)
                }
                continue
            case .native(let key):
                expression = key
            }
            remaining[expression, default: 1] -= 1
            if let value = memo[expression] {
                reused += 1
                values.store(step.name, value)
                if remaining[expression] == 0 { memo.removeValue(forKey: expression) }
            } else {
                let args = try step.inputs.map { try values.host($0) }
                let tick = profile ? ContinuousClock.now : nil
                let device: ProjectionDevice
                if placement.gpu.contains(step.name), let metal { device = .gpu(metal) }
                else { device = .cpu }
                let strategy: Attention.Strategy
                if case .attention(let geometry, _, _) = step.kernel {
                    strategy = placement.attention.strategy(
                        rows: input.rows, heads: geometry.heads, limit: maxScoreElements)
                } else {
                    strategy = .init()
                }
                let y = try step.kernel.evaluate(
                    args, weights: weights, device: device, pointwise: placement.pointwise, strategy: strategy)
                if let tick { times[step.name] = milliseconds(.now - tick) }
                if case .gpu = device, case .projection = step.kernel {
                    values.recordHostBoundary(args[0], outputElements: y.elements.count)
                }
                values.store(step.name, y)
                if remaining[expression, default: 0] > 0 { memo[expression] = y }
            }
            for arg in step.inputs where graph.lastUse[arg] == index + 1 { values.release(arg) }
        }
        let result = try values.completed(graph.outputs[0])
        let output = Completed(
            activation: result, reused: reused, fusedGroups: fusedGroups, boundaries: placement.cuts,
            residency: values.traffic)
        return (output, times)
    }
}

extension TensorGraph {
    /// Compare implementations whose work and memory boundaries are known.
    /// Opaque substitutions, alternate attention kernels and host rewrites
    /// with a different schedule still require their own measured plans.
    func analyticalLayouts(_ request: RequestClass) -> [ColdLayout] {
        identity.routes.compactMap { route in
            guard let p = placements[route.id], p.region == nil, !p.fused, !p.pointwise,
                p.attention == .streamed, let scratch = scores(request, on: route.id)
            else { return nil }
            let path = p.generated ?? .empty
            guard RegionCache.canRetain(path) else { return nil }
            if let plan = p.experts, !RegionCache.canRetain(GeneratedPath(path.blocks + plan.shared.blocks)) {
                return nil
            }
            return ColdLayout(route: route, generated: path, scoreBytes: scratch * 4, experts: p.experts)
        }
    }

    func residentBlocks(rows: Int) async -> Set<String> {
        var result = await compiled.resident(rows: rows)
        if let expertCache, await expertCache.ready() { result.insert(ExpertPlan.bankKey) }
        return result
    }

    /// Analytical coarse-grained placement result produced by `dpCoarsePlacement`.
    public struct CoarsePlacementPlan: Codable, Equatable, Sendable {
        public let assignment: [String: Backend]
        public let totalCost: Double
        public let transitions: Int
        public let goal: Goal
        public let siliconLabel: String
    }

    /// Computes the globally optimal coarse-grained heterogeneous cut across
    /// Accelerate (CPU/AMX), Metal (GPU/NA), and Core ML Neural Engine using
    /// `Dataflow.dpOptimalPlacement` (`O(N * D^2)`) parameterized by Apple
    /// Silicon Roofline and relative power priors.
    /// Does not compile kernels, run inference, or mutate any plan cache.
    public func dpCoarsePlacement(
        rows: Int,
        goal: Goal = .performance,
        capabilities: SiliconCapabilities = .current(),
        maxTransitions: Int = 2,
        precision: TensorDType = .float16
    ) throws -> CoarsePlacementPlan? {
        try require(rows > 0, "rows must be positive")
        let priors = SiliconPriors.forCapabilities(capabilities)
        let analysis = try graph.analyze(specializations: ["input": [rows, width]])
        let stepByName = Dictionary(uniqueKeysWithValues: steps.map { ($0.name, $0) })

        var availableBackends: [Backend] = [.accelerate]
        if metal != nil || capabilities.hasMetal4 { availableBackends.append(.metal) }
        if capabilities.aneTier != .none { availableBackends.append(.coreMLNeuralEngine) }

        let menus = Dictionary(uniqueKeysWithValues: graph.nodes.map { ($0.name, availableBackends) })
        let nodeByName = Dictionary(uniqueKeysWithValues: graph.nodes.map { ($0.name, $0) })

        func weightBytes(for step: Step?) -> Int {
            guard let step else { return 0 }
            let count: Int
            switch step.kernel {
            case .projection(let w):
                count = weights[w]?.elements.count ?? 0
            default:
                count = 0
            }
            return (try? precision.byteCount(elements: count)) ?? (count * 2)
        }

        func scalarObjective(ms: Double, backend: Backend) -> Double {
            switch goal {
            case .performance:
                return ms
            case .energy:
                return priors.estimateStageMJ(backend: backend, ms: ms)
            case .balanced:
                // Additive weighted objective so stage costs remain separable under DP.
                return 0.5 * ms + 0.5 * priors.estimateStageMJ(backend: backend, ms: ms)
            }
        }

        let result = try graph.dpOptimalPlacement(
            implementations: menus,
            stageCost: { name, backend in
                let macs = analysis.multiplyAccumulates[name] ?? 0
                let outBytes = analysis.bytes[name] ?? 0
                let inBytes = (nodeByName[name]?.inputs ?? []).reduce(0) { $0 + (analysis.bytes[$1] ?? 0) }
                let wBytes = weightBytes(for: stepByName[name])
                let ms = priors.estimateStageMS(
                    backend: backend, macs: macs, bytesMoved: outBytes + inBytes + wBytes,
                    precision: precision)
                return scalarObjective(ms: ms, backend: backend)
            },
            transitionCost: { prevName, _, _, _ in
                let bytes = analysis.bytes[prevName] ?? 0
                let transferMS = priors.crossBackendFenceMS
                    + (Double(bytes) / (max(1.0, priors.memoryBandwidthGBs) * 1e9)) * 1000.0
                return scalarObjective(ms: transferMS, backend: .accelerate)
            },
            maxTransitions: maxTransitions)
        guard let result else { return nil }
        return CoarsePlacementPlan(
            assignment: result.assignment,
            totalCost: result.totalCost,
            transitions: result.transitions,
            goal: goal,
            siliconLabel: priors.label)
    }

    /// Does not compile, execute, access user tensors or install a plan.
    /// The estimate includes admission costs at the current residency.
    public func estimatePlacement(
        rows: Int, expectedUses: Int = 1, resources: Resources = .current(),
        policy: AdaptationPolicy = .defaultForCurrentPlatform
    ) async throws -> ColdStartEstimate {
        let request = RequestClass("forward", shape: [rows, program.inputWidth])
        let table = try ColdCosts(self, request: request)
        let ready = await residentBlocks(rows: rows)
        var estimate = try table.rank(
            resources: resources, resident: resident, expectedUses: expectedUses,
            residentBlocks: ready, policy: policy)
        estimate.dpCoarsePlan = try? dpCoarsePlacement(rows: rows)
        return estimate
    }
}

/// A bounded set of encoder implementations. Preserve each legal whole
/// lowering, including the tiled ANE variant for longer sources. If no
/// whole lowering exists, keep the widest closed cover for that backend.
extension TensorGraph {
    var encoderRoutes: [Route] {
        var result = [Route]()
        var partial = [Backend: (Route, Int)]()
        var whole = Set<Backend>()
        for route in identity.routes {
            guard let p = placements[route.id], route.pairedControl == nil else { continue }
            if route.id == baseline {
                result.append(route)
                continue
            }
            if p.experts != nil {
                result.append(route)
                continue
            }
            guard let path = p.generated, let first = path.blocks.first else { continue }
            let target = first.target.backend
            guard path.blocks.allSatisfy({ $0.target.backend == target }) else { continue }
            let covered = path.owner.count
            if covered == program.steps.count {
                result.append(route)
                whole.insert(target)
            } else if covered > (partial[target]?.1 ?? 0) {
                partial[target] = (route, covered)
            }
        }
        for backend in [Backend.metal, .coreMLNeuralEngine] where !whole.contains(backend) {
            if let (route, _) = partial[backend] {
                result.append(route)
            } else if backend == .metal, let product = identity.routes.first(where: { $0.id == "mps" }) {
                result.append(product)
            }
        }
        return result
    }
}

extension TensorGraph {
    /// Conservative upper bound on the visible allocations that can
    /// overlap decoder setup and its state reservation. Opaque runtime
    /// allocations remain subject to the backend's own admission checks.
    func stageBytes(_ request: RequestClass, route: String) throws -> Int {
        guard let score = scores(request, on: route), let p = placements[route],
            let descriptor = identity.routes.first(where: { $0.id == route }) else {
            throw AdmissionFailure.unavailable
        }
        let rows = request.shape[0]
        var total = try product([rows, liveBytesPerRow, 3])
        func include(_ bytes: Int) throws {
            guard bytes >= 0, bytes <= Int.max - total else { throw AdmissionFailure.insufficientMemory }
            total += bytes
        }
        try include(score * 4)
        try include(descriptor.additionalBytes)
        if let plan = p.experts { try include(plan.footprint(rows: rows, hardware: identity.hardware).scratch) }
        else if let workspace = program.expertWorkspace { try include(workspace.bytes(rows)) }
        if !p.gpu.isEmpty {
            try include(weights.values.map { $0.elements.count * 4 }.max() ?? 0)
        }
        return total
    }
}
