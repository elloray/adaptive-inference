import Foundation

/// A binding fixes state owners until an explicit transfer. Only stateless intervals are
/// specialized for bounded prompt chunks, a possible tail and a decode row.
/// No graph compiler receives a mutable ANE buffer.
struct StreamCompiler: Sendable {
    struct Placement: Sendable {
        let path: GeneratedPath
        let storage: GraphStateSchema.Storage
        let route: Route
        let residentRows: Bool
        let layout: SequenceLayout

        // On a two-phase route immutable prompt regions are skipped during
        // decode. All other nodes execute on the original state owner.
        var promptOnlyRegions: Bool { route.decodeStages != nil }

        func accepts(_ key: RequestClass) -> Bool {
            !promptOnlyRegions || key.expectedSteps > 0 || key.phase == StreamCompiler.openPhase
        }
    }

    static let phase = "sequence"
    // A caller who may decode but has given no horizon must never inherit
    // measurements or numerical qualification from a prompt-only run.
    static let openPhase = "open-sequence"
    static let recompute = "sequence/recompute"
    let owner = UUID()
    let program: TensorProgram
    let schema: GraphStateSchema
    let maxRows, chunkRows: Int
    let budget: MemoryBudget
    let placements: [String: Placement]
    let routes: [Route]
    let metal: MetalExecutor?
    private struct PreparedKernels: Sendable {
        let value: MetalSequence
        let setupMS: Double
    }
    private let metalCache: PreparationPool<Bool, PreparedKernels>
    private let cache: RegionCache
    let rowAnalysis: Dataflow.Analysis
    private var liveBytesPerRow: Int { rowAnalysis.peakBytes }

    init(
        program: TensorProgram, schema: GraphStateSchema, maxRows: Int, budget: MemoryBudget,
        metal: MetalExecutor?, allowANE: Bool, chunkLimit: Int = 2048
    ) throws {
        self.program = program
        self.schema = schema
        self.maxRows = maxRows
        self.budget = budget
        self.metal = metal
        try require(maxRows > 0 && maxRows <= Int(Int32.max), "invalid graph session capacity")
        let analysis = try program.analyze(rows: 1)
        let perRow = analysis.peakBytes
        try require(chunkLimit > 0 && perRow > 0, "invalid streaming working set")
        rowAnalysis = analysis
        let recurrent = program.steps.filter { step in
            if case .recurrent = step.kernel { return true }
            return false
        }
        // A recurrent layer has a serial dependence across time. Bound the
        // number of steps issued to a single threadgroup before yielding.
        let chunk = recurrent.isEmpty ? chunkLimit : min(64, chunkLimit)
        chunkRows = min(maxRows, chunk, max(1, (64 << 20) / perRow))
        metalCache = try PreparationPool(capacity: 2)
        let filterBytes = MetalSequence.filterNames(program).reduce(0) { total, key in
            total + (program.weights[key]?.elements.count ?? 0) * MemoryLayout<Float>.stride
        }
        var placements = [String: Placement]()
        var routes = [Route]()
        func register(
            _ id: String, _ path: GeneratedPath, _ storage: GraphStateSchema.Storage,
            residentRows: Bool = false, promptOnlyRegions: Bool = false, layout: SequenceLayout = .rows
        ) throws {
            func stage(_ step: TensorProgram.Step, regions: Bool) -> Route.Stage {
                if regions, let i = path.owner[step.name] {
                    let block = path.blocks[i]
                    return .init(step.name, on: block.target.backend, variant: block.id)
                }
                if residentRows { return .init(step.name, on: .metal, variant: "shared-parameters") }
                let device = storage == .privateMetal && MetalSequence.handles(step.kernel)
                let variant = step.kernel.requiresCursor ? storage.rawValue : "row"
                return .init(step.name, on: device ? .metal : .accelerate, variant: variant)
            }
            let input = Route.Stage("input", on: .accelerate)
            let stages = [input] + program.steps.map { stage($0, regions: true) }
            let decode = promptOnlyRegions ? [input] + program.steps.map { stage($0, regions: false) } : nil
            func validate(_ schedule: [Route.Stage]) throws {
                _ = try program.graph.cuts(for: Dictionary(uniqueKeysWithValues: schedule.map { ($0.name, $0.backend) }))
            }
            try validate(stages)
            if let decode {
                try validate(decode)
                for (i, step) in program.steps.enumerated() where step.kernel.requiresCursor {
                    try require(stages[i + 1] == decode[i + 1], "state must remain on its owner between phases")
                }
            }
            let immutable = residentRows
                ? program.weights.values.reduce(0) { $0 + $1.elements.count * 4 }
                : (storage == .privateMetal ? filterBytes : 0)
            let bytes = path.blocks.reduce(immutable) { $0 + $1.weightBytes }
            let route = Route(id, stages: stages, additionalBytes: bytes, decodeStages: decode)
            placements[id] = Placement(
                path: path, storage: storage, route: route, residentRows: residentRows, layout: layout)
            if id != "host" { routes.append(route) }
        }
        try register("host", GeneratedPath([]), .pagedCPU)
        // This reference only runs on a closed request with the entire input
        // present. An interactive session never records user inputs for replay.
        routes.append(Route(Self.recompute, stages: program.graph.nodes.map {
            .init($0.name, on: .accelerate, variant: "full-prefix")
        }))
        let canUseMetal = metal != nil && schema.slots.allSatisfy { ($0.attention?.width ?? 0) <= 256 }
            && recurrent.allSatisfy { step in
                MetalSequence.handles(step.kernel) && (program.graph.shapes[step.inputs[0]]?.dimensions.last ?? 0) <= 1024
            }
        let canKeepRows = canUseMetal && program.steps.contains(where: { MetalRows.supports($0.kernel) })
            && program.steps.allSatisfy { MetalRows.supports($0.kernel) || MetalSequence.handles($0.kernel) }
        // Prompt regions can amortize compilation and layout conversions
        // across rows. Also offer a single-row path without those regions.
        // Compare complete requests, including the single-row continuation.
        if metal != nil {
            let gpu = program.streamingPath(on: .metal)
            if canUseMetal {
                try register("sequence/metal", gpu, .privateMetal)
                if canKeepRows {
                    try register("sequence/resident-metal", GeneratedPath([]), .privateMetal, residentRows: true)
                }
                if !gpu.blocks.isEmpty {
                    // A long prefix can benefit from resident KV even when
                    // compiling all the weights for every shape is too costly.
                    try register("sequence/metal-state", GeneratedPath([]), .privateMetal)
                }
            }
            if !gpu.blocks.isEmpty {
                try register("sequence/gpu+host", gpu, .pagedCPU)
                try register("sequence/prefill-gpu+host", gpu, .pagedCPU, promptOnlyRegions: true)
                if canKeepRows {
                    try register(
                        "sequence/prefill-gpu+metal", gpu, .privateMetal, residentRows: true, promptOnlyRegions: true)
                }
            }
        }
        if allowANE {
            let ane = program.streamingPath(on: .coreMLNeuralEngine)
            if !ane.blocks.isEmpty {
                func offer(_ label: String, _ candidate: GeneratedPath) throws {
                    try register("sequence/" + label + "+host", candidate, .pagedCPU)
                    try register("sequence/prefill-" + label + "+host", candidate, .pagedCPU, promptOnlyRegions: true)
                    guard canUseMetal else { return }
                    let direct = SequenceLayout(program: program, path: candidate)
                    func metalPaths(_ suffix: String, _ layout: SequenceLayout) throws {
                        try register("sequence/" + label + suffix, candidate, .privateMetal, layout: layout)
                        if canKeepRows {
                            try register(
                                "sequence/prefill-" + label + suffix, candidate, .privateMetal,
                                residentRows: true, promptOnlyRegions: true, layout: layout)
                        }
                    }
                    try metalPaths("+metal", .rows)
                    if !direct.isEmpty { try metalPaths("+metal-strided", direct) }
                }
                try offer("ane", ane)
                let fused = program.streamingPath(on: .coreMLNeuralEngine, fused: true)
                if fused.id != ane.id { try offer("fused-ane", fused) }
            }
        }
        self.placements = placements
        self.routes = routes
        cache = try RegionCache(grouped: true)
    }

    private func specializations(_ prompt: Int, decoding: Bool) -> [Int] {
        let width = min(prompt, chunkRows), tail = prompt % width
        var result = [width]
        if tail != 0 { result.append(tail) }
        if decoding && !result.contains(1) { result.append(1) }
        return result
    }

    func accepts(_ key: RequestClass) -> Bool {
        (key.phase == Self.phase || (key.phase == Self.openPhase && key.expectedSteps == 0))
            && key.shape.count == 2 && key.shape[1] == program.inputWidth
            && (1...maxRows).contains(key.shape[0])
            && key.expectedSteps >= 0 && key.expectedSteps <= maxRows - key.shape[0]
    }

    /// Unknown horizons should leave room to decode even after a prompt
    /// fills an entire tile. Reserve at most one more tile of growing state.
    /// Once every window is full, a later position costs no more bytes.
    /// Only an implicit capacity can shrink to fit the shared state budget.
    func openCapacity(
        after prompt: Int, storage: GraphStateSchema.Storage, maxBytes: Int = .max
    ) throws -> Int {
        guard prompt > 0, prompt < maxRows else { throw AdmissionFailure.unavailable }
        return try schema.fittingCapacity(
            minimum: prompt + 1, preferred: min(maxRows, prompt + chunkRows), limit: maxRows,
            storage: storage, budget: min(budget.remaining, maxBytes)).rows
    }

    func available(_ key: RequestClass, capacity: Int, interactive: Bool) -> Set<String> {
        guard accepts(key), interactive || key.phase == Self.phase,
            capacity >= key.shape[0] + key.expectedSteps, capacity <= maxRows else { return [] }
        let remaining = budget.remaining
        var allowed = Set<String>()
        for (id, placement) in placements where placement.accepts(key) {
            if let bytes = try? schema.bytes(capacity: capacity, storage: placement.storage), bytes <= remaining {
                allowed.insert(id)
            }
        }
        if !interactive { allowed.insert(Self.recompute) }
        return allowed
    }

    static func specialization(_ id: String, rows: Int) -> String { "region/\(rows)/\(id)" }
    static func kernels(_ resident: Bool) -> String { resident ? "metal/resident" : "metal/state" }

    // The grouped cache holds one path per shape. A warm prompt is not a
    // warm single-row decoder, nor does either own a live session's KV.
    func readyComponents(_ key: RequestClass) async -> Set<String> {
        var result = Set<String>()
        let decoding = key.expectedSteps > 0 || key.phase == Self.openPhase
        for rows in specializations(key.shape[0], decoding: decoding) {
            for id in await cache.resident(rows: rows) {
                result.insert(Self.specialization(id, rows: rows))
            }
        }
        for resident in [true, false] {
            if await metalCache.ready(resident) { result.insert(Self.kernels(resident)) }
        }
        return result
    }

    func resident(_ key: RequestClass) async -> Set<String> {
        guard accepts(key) else { return [] }
        let shapes = specializations(key.shape[0], decoding: false)
        var prompt = await cache.resident(rows: shapes[0])
        for rows in shapes.dropFirst() { prompt.formIntersection(await cache.resident(rows: rows)) }
        let decoding = key.expectedSteps > 0 || key.phase == Self.openPhase
        var full = prompt
        if decoding && !shapes.contains(1) { full.formIntersection(await cache.resident(rows: 1)) }
        var result: Set<String> = [Self.recompute]
        let kernels = await metalCache.ready(false)
        let residentRows = await metalCache.ready(true)
        for (id, p) in placements where p.accepts(key) {
            if p.storage == .privateMetal && !(p.residentRows ? residentRows : kernels) { continue }
            let warm = p.promptOnlyRegions ? prompt : full
            if p.path.blocks.isEmpty || warm.contains(p.path.id) { result.insert(id) }
        }
        return result
    }

    enum Interface: Sendable, Equatable { case session, closed, lastRow }

    struct Footprint {
        let placement: Placement
        let shapes: [Int]
        let capacity, stateBytes, kvBytes, largestSlot, batchBytes, stepBytes, peak, stateHeadroom: Int
    }

    // One admission calculation for forecasting and binding. There is no
    // specialization, state allocation or budget reservation in this method.
    func footprint(
        _ key: RequestClass, route: String, capacity: Int, resources: Resources,
        interface: Interface, outputScratch: Int = 0, allowGrowth: Bool = false
    ) throws -> Footprint {
        guard accepts(key), capacity >= key.shape[0] + key.expectedSteps, capacity <= maxRows,
            !allowGrowth || (interface == .session && key.phase == Self.openPhase && capacity > key.shape[0]),
            let placement = placements[route], placement.accepts(key)
        else { throw AdmissionFailure.unavailable }
        let rows = key.shape[0], path = placement.path
        guard outputScratch >= 0, outputScratch <= resources.available else {
            throw AdmissionFailure.insufficientMemory
        }
        let remaining = resources.available - outputScratch
        let shapes = specializations(rows, decoding: capacity > rows && !placement.promptOnlyRegions)
        let parameters = path.blocks.reduce(0) { $0 + $1.weightBytes }
        let immutable = placement.route.additionalBytes - parameters
        guard immutable <= remaining, parameters <= (remaining - immutable) / shapes.count else {
            throw AdmissionFailure.insufficientMemory
        }
        let workspace = remaining - immutable - parameters * shapes.count
        // Only a closed request holds all continuation rows at once.
        // A lazy embedding source never materializes the entire prompt.
        let inputRows: Int, outputRows: Int
        switch interface {
        case .closed:
            inputRows = rows + key.expectedSteps
            outputRows = inputRows
        case .session:
            inputRows = rows
            outputRows = rows
        case .lastRow:
            inputRows = shapes[0]
            outputRows = 1
        }
        guard let out = program.graph.shapes[program.output]?.dimensions.last,
            let inputBytes = try? product([program.inputWidth, inputRows, 4]),
            let outputBytes = try? product([out, outputRows, 4]),
            inputBytes <= workspace, outputBytes <= workspace - inputBytes
        else { throw AdmissionFailure.insufficientMemory }
        // CPU projections transpose at most the combined input and output.
        // On heterogeneous routes, allow both device layouts plus the host view.
        let views = placement.storage == .privateMetal || !path.blocks.isEmpty ? 3 : 2
        let scratch = workspace - inputBytes - outputBytes
        guard liveBytesPerRow <= scratch / shapes[0] / views else {
            throw AdmissionFailure.insufficientMemory
        }
        let stateHeadroom = scratch - liveBytesPerRow * shapes[0] * views
        let admitted = allowGrowth
            ? try openCapacity(after: rows, storage: placement.storage, maxBytes: stateHeadroom)
            : capacity
        let state = try schema.footprint(capacity: admitted, storage: placement.storage)
        let bytes = state.total
        guard bytes <= budget.remaining && bytes <= stateHeadroom else {
            throw AdmissionFailure.insufficientMemory
        }
        // Completed outputs can die at their last use, but Metal retains
        // encoded resources up to the next fence. Use only remaining headroom
        // to batch work, especially for single-token and small-width graphs.
        let batchBytes = placement.storage == .privateMetal ? min(16 << 20, stateHeadroom - bytes) : 0
        let stepBytes = outputScratch + (program.inputWidth + out) * 4 + liveBytesPerRow * views + batchBytes
        return Footprint(
            placement: placement, shapes: shapes, capacity: admitted, stateBytes: bytes,
            kvBytes: state.kv, largestSlot: state.largest, batchBytes: batchBytes, stepBytes: stepBytes,
            peak: resources.available - stateHeadroom + bytes + batchBytes, stateHeadroom: stateHeadroom)
    }

    func bind(
        _ key: RequestClass, route: String, capacity: Int, resources: Resources,
        interface: Interface = .session, outputScratch: Int = 0, allowGrowth: Bool = false,
        continuingTo limit: Int? = nil
    ) async throws -> StreamBinding {
        if let limit {
            guard !allowGrowth, key.phase == Self.openPhase, interface != .closed,
                limit >= capacity, limit <= maxRows else { throw AdmissionFailure.unavailable }
        }
        let plan = try footprint(
            key, route: route, capacity: capacity, resources: resources,
            interface: interface, outputScratch: outputScratch, allowGrowth: allowGrowth)
        let placement = plan.placement, shapes = plan.shapes, admitted = plan.capacity
        let path = placement.path, rows = key.shape[0]
        do {
            try Task.checkCancellation()
            var setup = 0.0
            let kernels: MetalSequence?
            if placement.storage == .privateMetal {
                guard let metal else { throw AdmissionFailure.unavailable }
                let prepared = try await metalCache.withValue(placement.residentRows) {
                    let start = ContinuousClock.now
                    let value = try MetalSequence(metal, program: self.program, resident: placement.residentRows)
                    return PreparedKernels(value: value, setupMS: milliseconds(.now - start))
                } use: { value, _ in value }
                kernels = prepared.value
                setup += prepared.setupMS
            } else {
                kernels = nil
            }
            var prepared = [Int: [RegionExecutable]]()
            for n in shapes {
                let item = try await cache.prepare(path, rows: n, metal: metal)
                prepared[n] = item.blocks
                setup += item.setupMS
            }
            return StreamBinding(
                owner: owner, program: program, schema: schema, budget: budget, metal: metal, kernels: kernels,
                placement: placement, capacity: admitted, growthLimit: limit ?? (allowGrowth ? maxRows : admitted),
                promptRows: rows, bytes: plan.stateBytes, interface: interface, outputScratch: outputScratch,
                setupMS: setup,
                chunkRows: shapes[0], commandBudget: plan.batchBytes, stepBytes: plan.stepBytes,
                prepared: prepared)
        } catch is CancellationError {
            throw CancellationError()
        } catch let failure as AdmissionFailure {
            throw failure
        } catch {
            let failure = error as NSError
            throw AdmissionFailure.specialization(domain: failure.domain, code: failure.code)
        }
    }
}

struct StreamBinding: Sendable {
    let owner: UUID
    let program: TensorProgram
    let schema: GraphStateSchema
    let budget: MemoryBudget
    let metal: MetalExecutor?
    let kernels: MetalSequence?
    let placement: StreamCompiler.Placement
    let capacity, growthLimit, promptRows, bytes: Int
    let interface: StreamCompiler.Interface
    let outputScratch: Int
    let setupMS: Double
    let chunkRows, commandBudget, stepBytes: Int
    let prepared: [Int: [RegionExecutable]]

    func makeState() throws -> StreamState { try StreamState(self) }
}
