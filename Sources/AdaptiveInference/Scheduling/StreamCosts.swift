import Foundation

/// A prompt tile, its tail, and repeated single-row invocations can use
/// different executables. Price each shape once, independent of horizon.
extension StreamCompiler {
    static func pairs(through count: Int, window: Int?) -> Double {
        let span = Double(min(count, window ?? count))
        return span * (Double(count) - (span - 1) / 2)
    }

    func forecast(
        _ key: RequestClass, scope: ColdScope, hardware: HardwareProfile, resources: Resources,
        baseline: String, forms: [String: GraphExecution], vocabulary: Int? = nil,
        cached: ColdCosts? = nil
    ) async throws -> ColdSnapshot {
        guard accepts(key), program.steps.count <= 2048, rowAnalysis.peakBytes <= 64 << 20,
            key.shape[0] + key.expectedSteps <= 1 << 20 else { throw AdmissionFailure.unavailable }
        let prompt = key.shape[0], steps = key.expectedSteps
        var pricedSteps = steps
        let capacity: Int, interface: Interface, growing: Bool
        switch scope {
        case .program: throw AdmissionFailure.unavailable
        case .request:
            guard key.phase == Self.phase else { throw AdmissionFailure.unavailable }
            capacity = prompt + steps
            interface = vocabulary == nil ? .closed : .lastRow
            growing = false
        case .generation(let predicted):
            guard vocabulary != nil, predicted >= 0, predicted <= steps else { throw AdmissionFailure.unavailable }
            capacity = prompt + steps
            interface = .lastRow
            growing = false
            pricedSteps = predicted
        case .session(let requested):
            capacity = requested ?? (prompt + 1)
            interface = .session
            growing = requested == nil
        }
        let scratch = try vocabulary.map { try product([$0, 4]) } ?? 0
        let ready = await readyComponents(key)
        var warm = Set<String>()
        var bills = [ColdCosts.Bill]()
        for name in placements.keys.sorted() {
            let id = name == "host" ? baseline : name
            guard let form = forms[id],
                let plan = try? footprint(
                    key, route: name, capacity: capacity, resources: resources, interface: interface,
                    outputScratch: scratch, allowGrowth: growing)
            else { continue }
            let compiledShapes = Set(plan.shapes.map { bucketedRows($0, for: plan.placement.path) })
            guard RegionCache.canRetainGroup(plan.placement.path, shapes: max(1, compiledShapes.count))
            else { continue }
            if let phases = plan.placement.experts {
                let combined = GeneratedPath(plan.placement.path.blocks + phases.prompt.shared.blocks)
                guard RegionCache.canRetainGroup(combined, shapes: plan.expertItems.count) else { continue }
            }
            let previous = cached?.streamBill(route: id, footprint: plan, steps: pricedSteps)
            guard let cost = previous ?? (try? price(
                key, plan: plan, id: id, form: form, hardware: hardware, vocabulary: vocabulary, steps: pricedSteps))
            else { continue }
            if cost.preparation.allSatisfy({ ready.contains($0.id) }) { warm.insert(id) }
            bills.append(cost)
        }
        let hold: String?
        // Qualification still exercises the entire limit, even if a
        // lower continuation quantile is used for production pricing.
        let referencePasses = vocabulary == nil ? 1 :
            (steps + 1) * ((steps + 1 + pricedSteps) / (pricedSteps + 1))
        let checkWork = (bills.first { $0.route == baseline }?.host ?? .infinity) * Double(referencePasses)
        if key.phase == Self.openPhase {
            hold = "unknown continuation, pricing prompt and initial reservation only"
        } else if prompt + steps > 65_536 || steps > 4096 || (vocabulary != nil && steps > 128)
            || checkWork > 4_294_967_296
        {
            hold = "outside bounded generated comparison budget"
        } else {
            hold = nil
        }
        // Text checks run a full-prefix reference at *each* token.
        let costs = ColdCosts(
            hardware: hardware, baseline: baseline, bills: bills, hold: hold,
            referencePasses: referencePasses)
        return ColdSnapshot(costs: costs, resident: warm, blocks: ready)
    }

    func price(
        _ key: RequestClass, plan: Footprint, id: String, form: GraphExecution,
        hardware: HardwareProfile, vocabulary: Int?, steps: Int,
        promptInput: StageOrigin = .host, decodeInput: StageOrigin = .host
    ) throws -> ColdCosts.Bill {
        let p = plan.placement, path = p.path
        let prompt = key.shape[0]
        var bill = ColdCosts.Bill(route: id, execution: form)
        bill.peak = plan.peak
        let owner: Backend = p.storage == .privateMetal ? .metal : .accelerate
        if owner == .metal {
            bill.metal = true
            bill.largest = plan.largestSlot
            let parameters = p.route.additionalBytes - path.blocks.reduce(0) { $0 + $1.weightBytes }
                - (p.experts?.prompt.parameterBytes ?? 0)
            bill.preparation.append((Self.kernels(p.residentRows), 16 * 1_048_576 + Double(parameters)))
        }
        if let phases = p.experts {
            bill.preparation.append((ExpertPlan.bankKey, 16 * 1_048_576 + Double(phases.prompt.bankBytes)))
            for item in plan.expertItems {
                let size = try item.plan.footprint(rows: item.key.rows, hardware: hardware)
                bill.largest = max(bill.largest, size.largest)
                if !item.plan.shared.blocks.isEmpty {
                    let fixed = item.plan.mode == .parallel ? 64.0 : 16.0
                    let setup = fixed * 1_048_576 * Double(item.plan.shared.blocks.count)
                    bill.preparation.append((item.regionKey, setup + Double(item.denseBytes)))
                }
            }
        }
        if !path.blocks.isEmpty {
            var setup = 0.0
            for block in path.blocks {
                let ane = block.target.backend == .coreMLNeuralEngine
                bill.ane = bill.ane || ane
                bill.metal = bill.metal || !ane || metal != nil
                setup += (ane ? 64.0 : 16.0) * 1_048_576 + Double(block.weightBytes)
            }
            var seenShapes = Set<Int>()
            for n in plan.shapes {
                let targetRows = bucketedRows(n, for: path)
                if seenShapes.insert(targetRows).inserted {
                    bill.preparation.append((Self.specialization(path.id, rows: targetRows), setup))
                }
            }
        }

        let parallel = Double(max(4, min(hardware.cores, 16) * 2))
        let siliconPriors = SiliconPriors.forCapabilities(SiliconCapabilities.current(profile: hardware))
        var reads = 0.0, writes = 0.0
        let tile = plan.shapes[0], full = prompt / tile, tail = prompt % tile
        // A composed graph can supply an already resident input. Every
        // invocation ends with a fence.
        // Only the last tile of a text prompt exports even a single row.
        func phase(rows: Int, runs: Int, from start: Int, outputRows: Int, decode: Bool) throws {
            guard runs > 0 else { return }
            let stages = decode ? p.route.decodeStages ?? p.route.stages : p.route.stages
            let regions = decode && p.promptOnlyRegions ? GeneratedPath.empty : path
            let layout = !regions.blocks.isEmpty || p.experts != nil ? p.layout : SequenceLayout.rows
            let count = rows * runs
            var views = ColdViews()
            let origin = decode ? decodeInput : promptInput
            views.store("input", origin.view, backend: origin.backend)
            var last = origin.backend
            var encoders = 0, pendingBytes = 0
            func enter(_ backend: Backend) {
                if last != backend { bill.switches += runs }
                last = backend
            }
            func flush() {
                if encoders > 0 {
                    bill.submissions += runs
                    bill.overhead += Double(runs) * 262_144
                }
                encoders = 0
                pendingBytes = 0
            }
            for (index, step) in program.steps.enumerated() {
                let unit = stages[index + 1].backend
                guard !step.kernel.requiresCursor || unit == owner,
                    let bytes = rowAnalysis.bytes[step.name],
                    let macs = rowAnalysis.multiplyAccumulates[step.name]
                else { throw AdmissionFailure.unavailable }
                let generated = regions.owner[step.name]
                let input = step.inputs.reduce(0) { $0 + (rowAnalysis.bytes[$1] ?? 0) }
                if let phases = p.experts, case .mixture = step.kernel {
                    let active = decode ? phases.decode : phases.prompt
                    guard let layer = active.layers.first(where: { $0.name == step.name }) else {
                        throw AdmissionFailure.unavailable
                    }
                    flush()
                    enter(.metal)
                    let source = step.inputs[0]
                    views.access(source, as: .init(layer.order), bytes: input * rows, rows: rows, backend: .metal)
                    if layer.split {
                        views.access(
                            source, as: .channels, bytes: input * rows, rows: rows, backend: .coreMLNeuralEngine)
                    }
                    views.store(step.name, .rows, backend: .metal)
                    bill.charge(layer, rows: rows, cpu: parallel, runs: runs, includeSetup: false)
                    continue
                }
                let weight = step.kernel.parameters.reduce(0) {
                    $0 + (program.weights[$1]?.elements.count ?? 0) * 4
                }
                var traffic = (Double(input + bytes) * Double(count) + Double(weight) * Double(runs)) / 4
                var arithmetic = Double(macs) * Double(count)
                var lanes = parallel
                switch step.kernel {
                case .identity: traffic = Double(runs)
                case .mixture(let layer):
                    let g = try layer.geometry(program.weights)
                    let touched = min(Double(g.packedElements - g.routingMACs), Double(g.sparseMACs) * Double(rows))
                    traffic = Double(input + bytes) * Double(count) / 4
                        + Double(runs) * (Double(g.routingMACs + g.sharedMACs) + touched)
                    arithmetic += Double(count) * Double(layer.routed.count) * log2(Double(layer.routed.count) + 1)
                    bill.host += Double(count) * Double(g.routingMACs) * (1 - 1 / parallel)
                case .gather: traffic = Double(input + 2 * bytes) * Double(count) / 4
                case .rotaryTable(let table):
                    traffic = Double(input + bytes + table.headWidth * 8) * Double(count) / 4
                case .convolution, .recurrent: lanes = 1
                case .normalize, .softmax, .reduce, .mean, .function, .unary:
                    arithmetic = Double(max(input, bytes)) * Double(count)
                    lanes = 1
                case .attention(let heads, _, let window):
                    let pairs = Self.pairs(through: start + count, window: window)
                        - Self.pairs(through: start, window: window)
                    // Shared KV heads reduce stored bytes, not QK and PV MACs.
                    let stride = 8.0 * Double(heads.kvWidth)
                    reads += stride * pairs
                    writes += stride * Double(count)
                    traffic += stride * (pairs + Double(count)) / 4
                    arithmetic = 2 * Double(heads.queryWidth) * pairs
                default: break
                }
                if unit == .accelerate {
                    bill.host += max(traffic, arithmetic / lanes)
                } else {
                    let speed = siliconPriors.relativeComputeSpeedup(for: unit)
                    bill.device += max(traffic / 2, arithmetic / (parallel * speed))
                    bill.largest = max(bill.largest, bytes * rows, weight)
                }
                if let generated {
                    let region = regions.blocks[generated].region
                    guard step.name == region.output else { continue }
                    flush()
                    enter(unit)
                    let ane = unit == .coreMLNeuralEngine
                    let order = ColdViews.View(regions.blocks[generated].order)
                    let source = (rowAnalysis.bytes[region.input] ?? 0) * rows
                    if metal != nil {
                        views.access(region.input, as: order, bytes: source, rows: rows, backend: unit)
                        views.store(step.name, order, backend: unit)
                    } else {
                        bill.boundary += (source + bytes * rows) * runs
                        views.store(step.name, .host)
                    }
                    bill.submissions += runs
                    bill.overhead += (ane ? 524_288.0 : 262_144.0) * Double(runs)
                } else {
                    if unit != .metal { flush() }
                    enter(unit)
                    for name in step.inputs {
                        let view: ColdViews.View = unit == .metal ? .init(layout.input(name, to: step.kernel)) : .host
                        views.access(
                            name, as: view, bytes: (rowAnalysis.bytes[name] ?? 0) * rows, rows: rows, backend: unit)
                    }
                    let view: ColdViews.View = unit == .metal ? .init(layout.output(step.name)) : .host
                    views.store(step.name, view, backend: unit)
                    if unit == .metal {
                        bill.strided += layout.stridedBytes(
                            step, rows: rows, bytesPerRow: rowAnalysis.bytes, start: start, runs: runs)
                        encoders += 1
                        pendingBytes += bytes * rows
                        if encoders >= SequenceCommands.maxEncoders || pendingBytes >= plan.batchBytes { flush() }
                    }
                }
            }
            flush()
            enter(.accelerate)
            bill.account(views, runs: runs)
            if outputRows > 0 {
                let before = views.boundary, priorLayout = views.layout
                let visible = vocabulary == nil ? rows : 1
                let readers = outputRows / visible
                views.access(
                    program.output, as: .host, bytes: (rowAnalysis.bytes[program.output] ?? 0) * visible, rows: visible)
                bill.boundary += (views.boundary - before) * readers
                bill.layout += (views.layout - priorLayout) * readers
                bill.hostLayout += (views.layout - priorLayout) * readers
            }
        }
        try phase(
            rows: tile, runs: full, from: 0,
            outputRows: vocabulary == nil ? full * tile : (tail == 0 ? 1 : 0), decode: false)
        try phase(
            rows: tail, runs: tail == 0 ? 0 : 1, from: full * tile,
            outputRows: vocabulary == nil ? tail : 1, decode: false)
        try phase(rows: 1, runs: steps, from: prompt, outputRows: steps, decode: true)
        if let vocabulary {
            let logits = Double(vocabulary) * Double(program.inputWidth)
            bill.host += Double(prompt + steps) * Double(program.inputWidth)
                + Double(steps + 1) * (logits + Double(vocabulary) + 4 * Double(program.inputWidth))
        }
        bill.state = .init(
            owner: owner, capacity: plan.capacity, stateBytes: plan.stateBytes,
            kvBytes: plan.kvBytes, kvReadBytes: reads, kvWriteBytes: writes,
            nativeBytes: nil, feedbackBytes: nil, retainedBytes: nil,
            decodeSteps: key.phase == Self.openPhase ? nil : steps)
        return bill
    }
}
