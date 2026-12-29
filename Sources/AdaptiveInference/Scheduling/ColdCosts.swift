import Foundation
import MetalPerformanceShaders

/// A structural comparison. Scores use relative work units only. No timing
/// or energy fields can be populated from these values.
public struct ColdStartEstimate: Codable, Sendable {
    /// Logical state and fences per independent request. The owner is a
    /// storage implementation or a Core AI preference, never a dispatch trace.
    public struct StateCost: Codable, Sendable {
        public let owner: Backend
        public let capacity: Int?
        public let stateBytes: Int
        /// Unknown for opaque programs. KV reads include the current key.
        public let kvBytes: Int?
        public let kvReadBytes, kvWriteBytes: Double?
        /// Fixed native state, explicit feedback and immutable prompt outputs.
        public let nativeBytes, feedbackBytes, retainedBytes: Int?
        public let decodeSteps: Int?
        /// A positive count makes stateBytes a lower bound before prefill.
        /// Nil for fixed storage or an owner with no deferred output slots.
        public internal(set) var unresolvedSlots: Int?
    }

    /// Relative work units, never milliseconds or a hardware utilization.
    public struct ExpertCost: Codable, Sendable {
        public internal(set) var layers = 0, parallelLayers = 0
        public internal(set) var sharedInputBytes = 0, joinBytes = 0
        public internal(set) var routedWork = 0.0, sharedWork = 0.0, combinedWork = 0.0
        public internal(set) var joinWork = 0.0
    }

    public struct Candidate: Codable, Sendable {
        public let route: String
        public let execution: GraphExecution
        public let compute, transfer, setup: Double
        public let boundaryBytes, layoutBytes, packedWeightBytes, peakBytes, submissions: Int
        /// Setup is divided by expected uses. The upper score penalizes
        /// uncertain device throughput, conversions and specialization.
        public let score, upperScore: Double
        /// True when only descriptor-visible work is available. Internal
        /// compute, dynamic outputs and private runtime scratch are unknown.
        public internal(set) var boundaryOnly: Bool?
        public internal(set) var state: StateCost?
        public internal(set) var experts: ExpertCost?
        public internal(set) var encoderDecoder: EncoderDecoderCost?
        /// Executor transitions within one request, including phase changes.
        /// The relative cost is already included in transfer.
        public internal(set) var switches: Int?
        public internal(set) var switchCost: Double?
        /// Predicted traffic at public executor boundaries. A direct edge
        /// still waits for its producer. Runtime backings can be declined.
        public internal(set) var directHandoffBytes, reorderedHandoffBytes: Int?
        public internal(set) var hostLayoutBytes, layoutSubmissions: Int?
        /// Logical exposure to strided Metal reads/writes. Repeated accesses
        /// can exceed activation size. No inference of physical memory traffic.
        public internal(set) var stridedKernelBytes: Double?
    }

    public let expectedUses: Int
    public let reference, whole: Candidate
    /// The cheapest nominal single-backend control may be too uncertain
    /// to replace the host. A split must still beat it.
    public let splitControl: Candidate
    public let split: Candidate?
    public internal(set) var staged: Candidate?
    /// Relative headroom after uncertainty. Negative means a loss.
    public let splitMargin: Double?
    /// Reuse needed to recover checks and cold setup against the host
    /// for the recommended implementation, assuming unchanged residency.
    public let minimumUsesForCheck: Int?
    public let recommendation: Candidate
    public let reason: String
    public let considered, excluded: Int
    /// Diagnostic-only boundary estimates for opaque alternatives.
    /// These are never included in the eligible set.
    public internal(set) var unqualified: [Candidate]?
    /// Same-context GPU control and parallel contender, when admissible.
    public internal(set) var expertCandidates: [Candidate]?
    /// Feasible joint routes. Absent outside the automatic comparison budget.
    public internal(set) var encoderDecoderCandidates: [Candidate]?
    /// Globally optimal `O(N * D^2)` coarse heterogeneous placement computed from
    /// Apple Silicon Roofline priors when available for visible tensor graphs.
    public internal(set) var dpCoarsePlan: TensorGraph.CoarsePlacementPlan?
}

struct ColdLayout {
    let route: Route
    let generated: GeneratedPath
    let scoreBytes: Int
    var experts: ExpertPlan? = nil
}

/// Prices only visible operations. A unit is the relative effort of moving
/// one Float32 element. Coefficients below are conservative, replaceable
/// heuristics, independent of model names, token thresholds and benchmark data.
struct ColdCosts: Sendable {
    typealias Candidate = ColdStartEstimate.Candidate

    struct Bill: Sendable {
        let route: String
        let execution: GraphExecution
        var host = 0.0, device = 0.0, overhead = 0.0
        var preparation = [(id: String, cost: Double)]()
        var boundary = 0, layout = 0, weights = 0, submissions = 0
        var peak = 0, largest = 0
        var metal = false, ane = false
        var state: ColdStartEstimate.StateCost?
        var experts: ColdStartEstimate.ExpertCost?
        var encoderDecoder: EncoderDecoderCost?
        var output = StageOrigin.host
        var switches = 0
        var strided = 0.0
        var directHandoff = 0, reorderedHandoff = 0, hostLayout = 0, layoutSubmissions = 0

        mutating func account(_ views: ColdViews, runs: Int = 1) {
            boundary += views.boundary * runs
            layout += views.layout * runs
            hostLayout += views.hostLayout * runs
            directHandoff += views.direct * runs
            reorderedHandoff += views.reordered * runs
            layoutSubmissions += views.commands * runs
            submissions += views.commands * runs
            overhead += Double(views.commands * runs) * 262_144
        }

        var boundaryOnly = false

        // Fixed fence component, independent of edge volume. A resident
        // buffer avoids copying, but two executors still have to synchronize.
        var switchCost: Double { Double(switches) * 65_536 }

        func price(
            hardware: HardwareProfile, resources: Resources, warm: Bool, residentBlocks: Set<String>, uses: Int,
            policy: AdaptationPolicy = .defaultForCurrentPlatform, isBaseline: Bool = false
        ) -> Candidate? {
            guard peak <= resources.available else { return nil }
            if metal || ane {
                let mobile = policy == .mobileAdaptive
                let thermalTier = ThermalTier(rawThermal: resources.thermal)
                let powerOK = isBaseline || mobile
                    || (resources.powerSource == hardware.powerSource && resources.lowPower == hardware.lowPower)
                let thermalOK: Bool
                if isBaseline {
                    thermalOK = true
                } else if mobile {
                    // On mobile, preserve ANE candidates under `.serious`/`.critical` thermal load.
                    thermalOK = thermalTier.avoidsSustainedGPU ? (ane && !metal) : true
                } else {
                    thermalOK = resources.thermal < 2 && !resources.lowPower
                }
                guard (isBaseline || resources.pressure == 1), thermalOK, powerOK,
                    !ane || hardware.neuralEngines > 0
                else { return nil }
                if metal {
                    guard hardware.metal != nil, largest <= (hardware.maxBuffer ?? 0),
                        UInt64(peak) <= (hardware.metalWorkingSet ?? 0)
                    else { return nil }
                }
            }
            let build = warm ? 0 : preparation.reduce(0.0) { sum, block in
                residentBlocks.contains(block.id) ? sum : sum + block.cost
            }
            // Packing into or out of a host boundary is one pass. A
            // separate transpose pays for a read, write and submission.
            let layoutCost = Double(layout - hostLayout) + 0.5 * Double(hostLayout)
            let indexing = strided / Double(MemoryLayout<Float>.stride) * 0.25
            let transfer = overhead + switchCost + (Double(boundary) + Double(weights)) * 0.5 + layoutCost + indexing
            let share = build / Double(uses)
            let total = host + device + transfer + share
            let upper = host + (ane ? 1.65 : 1.35) * device + 1.5 * transfer + 2 * share
            guard total > 0 && upper.isFinite else { return nil }
            return Candidate(
                route: route, execution: execution, compute: host + device, transfer: transfer, setup: build,
                boundaryBytes: boundary, layoutBytes: layout, packedWeightBytes: weights, peakBytes: peak,
                submissions: submissions, score: total, upperScore: upper,
                boundaryOnly: boundaryOnly, state: state, experts: experts, encoderDecoder: encoderDecoder,
                switches: switches, switchCost: switchCost,
                directHandoffBytes: boundaryOnly ? nil : directHandoff,
                reorderedHandoffBytes: boundaryOnly ? nil : reorderedHandoff,
                hostLayoutBytes: boundaryOnly ? nil : hostLayout,
                layoutSubmissions: boundaryOnly ? nil : layoutSubmissions,
                stridedKernelBytes: boundaryOnly ? nil : strided)
        }
    }

    private let hardware: HardwareProfile
    private let baseline: String
    let bills: [Bill]
    var retainedEncoderBills: [Bill]?

    private let hold: String?
    private let referencePasses: Int

    init(
        hardware: HardwareProfile, baseline: String, bills: [Bill],
        hold: String? = nil, referencePasses: Int = 1
    ) {
        self.hardware = hardware
        self.baseline = baseline
        self.bills = bills
        self.hold = hold
        self.referencePasses = referencePasses
    }

    init(_ graph: TensorGraph, request: RequestClass, retainingOutput: Bool = false) throws {
        hold = nil
        referencePasses = 1
        let program = graph.program
        guard request.phase == "forward", request.expectedSteps == 0,
            request.shape.count == 2, request.shape[1] == program.inputWidth,
            (1...65_536).contains(request.shape[0]), program.steps.count <= 256
        else { throw AdaptiveError("no structural estimate for request") }
        let rows = request.shape[0]
        let analysis = try program.analyze(rows: rows)
        let profile = graph.identity.hardware
        hardware = profile
        baseline = graph.baseline
        // Bound both the arithmetic below and the scope of automatic probing.
        guard analysis.peakBytes <= 512 << 20 else { throw AdmissionFailure.insufficientMemory }
        bills = try graph.analyticalLayouts(request).compactMap { path in
            try Self.bill(
                path, program: program, rows: rows, analysis: analysis, profile: profile,
                shared: graph.metal != nil, retainingOutput: retainingOutput)
        }
    }

    /// The router keys the table by workload, request and interface.
    /// At a fixed capacity, changing the command batching limit also
    /// changes peak bytes. Both must match to reuse submission counts.
    func streamBill(route: String, footprint: StreamCompiler.Footprint, steps: Int) -> Bill? {
        bills.first {
            $0.route == route && $0.state?.capacity == footprint.capacity && $0.peak == footprint.peak
                && ($0.state?.decodeSteps ?? 0) == steps
        }
    }

    private struct Expression: Hashable {
        let op: TensorProgram.Step.Kernel
        let inputs: [String]
        let backend: Backend
    }

    private static func bill(
        _ path: ColdLayout, program: TensorProgram, rows: Int, analysis a: Dataflow.Analysis,
        profile: HardwareProfile, shared: Bool, retainingOutput: Bool
    ) throws -> Bill? {
        let stages = path.route.stages.dropFirst()
        let devices = Set(stages.flatMap(\.backends))
        guard stages.count == program.steps.count, !devices.isEmpty else { return nil }
        var cost = Bill(route: path.route.id, execution: devices.count == 1 ? .whole : .mixed)
        let cpu = Double(max(4, min(profile.cores, 16) * 2))
        let maxWidth = path.generated.maxWidth
        let temporary = try maxWidth > 0 ? product([rows, maxWidth, 8]) : 0
        guard path.scoreBytes <= 512 << 20, path.route.additionalBytes <= 512 << 20,
            temporary <= 512 << 20 else { return nil }
        cost.peak = a.peakBytes + path.scoreBytes + path.route.additionalBytes
        if let workspace = program.expertWorkspace, path.experts == nil {
            guard let extra = try? workspace.bytes(rows), extra <= Int.max - cost.peak - temporary else { return nil }
            cost.peak += extra
        }
        if !path.generated.blocks.isEmpty {
            cost.peak += temporary
            cost.largest = temporary / 2
        }
        let layers = Dictionary(uniqueKeysWithValues: (path.experts?.layers ?? []).map { ($0.name, $0) })
        if let plan = path.experts {
            let footprint = try plan.footprint(rows: rows, hardware: profile)
            cost.peak += footprint.scratch
            cost.largest = max(cost.largest, footprint.largest)
            cost.preparation.append((ExpertPlan.bankKey, 16 * 1_048_576 + Double(plan.bankBytes)))
            cost.metal = true
        }
        var views = ColdViews()
        var memo = Set<Expression>()
        var last = Backend.accelerate
        for (stage, step) in zip(stages, program.steps) {
            guard stage.name == step.name, let width = a.bytes[step.name], let source = step.inputs.first,
                let first = a.bytes[source], let macs = a.multiplyAccumulates[step.name]
            else { return nil }
            if let layer = layers[step.name] {
                if last != .metal { cost.switches += 1 }
                last = .metal
                views.access(source, as: .init(layer.order), bytes: first, rows: rows, backend: .metal)
                if layer.shared != nil {
                    views.access(
                        source, as: .init(layer.order), bytes: first, rows: rows,
                        backend: layer.split ? .coreMLNeuralEngine : .metal)
                }
                views.store(step.name, .rows, backend: .metal)
                cost.charge(layer, rows: rows, cpu: cpu)
                continue
            }
            let generated = path.generated.owner[step.name]
            if generated == nil {
                let key = Expression(op: step.kernel, inputs: step.inputs, backend: stage.backend)
                for name in step.inputs { views.access(name, as: .host, bytes: a.bytes[name] ?? 0, rows: rows) }
                views.store(step.name, .host)
                if !memo.insert(key).inserted { continue }
            }
            if last != stage.backend { cost.switches += 1 }
            last = stage.backend
            let input = step.inputs.reduce(0) { $0 + (a.bytes[$1] ?? 0) }
            let weight = step.kernel.parameters.reduce(0) {
                $0 + (program.weights[$1]?.elements.count ?? 0) * 4
            }
            var traffic = Double(input + width + weight) / 4
            var arithmetic = Double(macs)
            var parallel = cpu
            switch step.kernel {
            case .identity: traffic = 1
            case .mixture(let layer):
                let g = try layer.geometry(program.weights)
                // CPU dispatch groups rows by selected expert. Cold traffic
                // can touch at most k banks per row, regardless of inventory.
                traffic = Double(input + width) / 4 + Double(g.routingMACs + g.sharedMACs)
                    + min(Double(g.packedElements - g.routingMACs), Double(g.sparseMACs) * Double(rows))
                arithmetic += Double(rows) * Double(layer.routed.count) * log2(Double(layer.routed.count) + 1)
                cost.host += Double(rows) * Double(g.routingMACs) * (1 - 1 / cpu)
            case .gather: traffic = Double(input + width * 2) / 4
            case .spatial(let window):
                switch window.operation {
                case .patches: traffic = Double(width) / 2
                case .average, .maximum: traffic = Double(input * window.area + width) / 4
                case .grouped: parallel = 1
                }
            case .convolution, .recurrent: parallel = 1
            case .normalize, .softmax, .reduce, .mean, .function, .unary:
                arithmetic = 4 * Double(max(first, width)) / 4
                parallel = 1
            case .attention(let heads, let causal, let window):
                // The host implementation can skip masked keys. Dense
                // generated score products still materialize the full extent.
                if generated == nil && causal {
                    let span = min(rows, window ?? rows)
                    let pairs = Double(span) * Double(rows) - Double(span * (span - 1)) / 2
                    arithmetic = 2 * Double(heads.queryWidth) * pairs
                }
            default: break
            }
            if let generated {
                let block = path.generated.blocks[generated]
                let ane = block.target.backend == .coreMLNeuralEngine
                if step.name == block.region.steps.first?.name {
                    let bytes = a.bytes[block.region.input] ?? 0
                    if shared {
                        views.access(
                            block.region.input, as: .init(block.order), bytes: bytes, rows: rows,
                            backend: block.target.backend)
                    } else { cost.boundary += bytes }
                    cost.submissions += 1
                    let setup = (ane ? 64.0 : 16.0) * 1_048_576 + Double(block.weightBytes)
                    cost.preparation.append((block.id, setup))
                    cost.overhead += ane ? 524_288 : 262_144
                    cost.ane = cost.ane || ane
                    // Even a Core ML preference can bind through shared
                    // Metal buffers when the tensor executor has a device.
                    cost.metal = cost.metal || !ane || shared
                }
                if step.name == block.region.output {
                    if shared { views.store(step.name, .init(block.order), backend: block.target.backend) }
                    else {
                        cost.boundary += width
                        views.store(step.name, .host)
                    }
                }
                cost.largest = max(cost.largest, width, weight)
                let priors = SiliconPriors.forCapabilities(SiliconCapabilities.current(profile: profile))
                let speedup = priors.relativeComputeSpeedup(for: ane ? .coreMLNeuralEngine : .metal)
                cost.device += max(traffic / 2, arithmetic / (cpu * speedup))
            } else if stage.backend == .metal {
                // A standalone MPS product packs two inputs and waits for
                // one readback, even next to another MPS product.
                guard case .projection(let id) = step.kernel, let matrix = program.weights[id] else { return nil }
                guard matrix.columns <= 65_536 && matrix.rows <= 65_536 else { return nil }
                let stride = MPSMatrixDescriptor.rowBytes(forColumns: matrix.columns, dataType: .float32)
                let result = MPSMatrixDescriptor.rowBytes(forColumns: matrix.rows, dataType: .float32)
                let buffers = [try product([rows, stride]), try product([matrix.rows, stride]), try product([rows, result])]
                guard buffers.allSatisfy({ $0 <= 512 << 20 }) else { return nil }
                cost.largest = max(cost.largest, buffers.max() ?? 0)
                cost.peak = max(cost.peak, a.peakBytes + path.scoreBytes + buffers.reduce(0, +))
                cost.metal = true
                cost.submissions += 1
                cost.weights += weight
                cost.boundary += first + width
                cost.overhead += 262_144
                cost.device += max(traffic / 2, arithmetic / (cpu * 4))
            } else {
                cost.host += max(traffic, arithmetic / parallel)
            }
        }
        if retainingOutput {
            cost.output = views.origin(program.output)
        } else {
            views.access(program.output, as: .host, bytes: a.bytes[program.output] ?? 0, rows: rows)
        }
        if last != cost.output.backend { cost.switches += 1 }
        cost.account(views)
        return cost
    }

    func rank(
        resources: Resources, resident: Set<String>, expectedUses: Int, excluding: Set<String> = [],
        residentBlocks: Set<String> = [], policy: AdaptationPolicy = .defaultForCurrentPlatform
    ) throws -> ColdStartEstimate
    {
        try require(expectedUses > 0, "missing expected use count")
        let choices = bills.compactMap { bill in
            excluding.contains(bill.route) ? nil : bill.price(
                hardware: hardware, resources: resources, warm: resident.contains(bill.route),
                residentBlocks: residentBlocks, uses: expectedUses, policy: policy,
                isBaseline: bill.route == baseline)
        }
        guard let host = choices.first(where: { $0.route == baseline }) else {
            throw AdmissionFailure.insufficientMemory
        }
        // Give the intact implementation the tie. A proposed accelerator
        // must beat the host even when overheads move against it.
        let intact = choices.filter { $0.execution == .whole && $0.route != baseline }
        let alternate = intact.min { $0.upperScore < $1.upperScore }
        let whole = alternate.flatMap { $0.upperScore < 0.9 * host.score ? $0 : nil } ?? host
        let intactControl = intact.reduce(host) { $1.score < $0.score ? $1 : $0 }
        let staged = choices.filter { $0.execution == .staged }.min { $0.upperScore < $1.upperScore }
        let control = choices.filter { $0.execution == .staged }.reduce(intactControl) {
            $1.score < $0.score ? $1 : $0
        }
        let split = choices.filter { $0.execution == .mixed }.min { $0.upperScore < $1.upperScore }
        let recommendation: Candidate
        let reason: String
        if let hold {
            recommendation = host
            reason = hold
        } else if let split, split.upperScore < 0.9 * control.score {
            recommendation = split
            reason = "split covers transfers, synchronization and uncertainty"
        } else if let staged, staged.upperScore < 0.9 * intactControl.score {
            recommendation = staged
            reason = "single-backend phase schedule covers specialization and synchronization"
        } else {
            recommendation = whole
            reason = split == nil ? "no admissible split" : "intact route within split uncertainty"
        }
        let minimumUses: Int?
        if recommendation.route == baseline {
            minimumUses = nil
        } else {
            // Recover two CPU + candidate passes and the same pessimistic
            // setup charged by price(). Use a strict inequality at a tie.
            let fixed = 2 * recommendation.setup
            let steady = recommendation.upperScore - fixed / Double(expectedUses)
            let checks = 2 * (Double(referencePasses) * host.score + recommendation.compute + recommendation.transfer)
            let threshold = (checks + fixed) / (host.score - steady)
            guard threshold.isFinite && threshold >= 0 && threshold < Double(Int.max / 2) else {
                throw AdaptiveError("invalid analytical reuse bound")
            }
            minimumUses = max(3, Int(threshold) + 1)
        }
        var estimate = ColdStartEstimate(
            expectedUses: expectedUses, reference: host, whole: whole, splitControl: control, split: split,
            staged: staged,
            splitMargin: split.map { 1 - $0.upperScore / control.score }, minimumUsesForCheck: minimumUses,
            recommendation: recommendation, reason: reason, considered: choices.count, excluded: bills.count - choices.count)
        let experts = choices.filter { $0.experts != nil }
        if hold == nil && !experts.isEmpty { estimate.expertCandidates = experts }
        if hold == nil && host.encoderDecoder != nil { estimate.encoderDecoderCandidates = choices }
        return estimate
    }
}

/// Match ActivationStore. A fan-out needs at most one copy per value
/// and destination order. Metal and Core ML can share a device view.
struct ColdViews {
    enum View: Hashable, Sendable {
        case host, rows, channels
        init(_ order: ResidentTensor.Order) { self = order == .rows ? .rows : .channels }
    }
    private var views: [String: Set<View>] = ["input": [.host]]
    private var producer = [String: (backend: Backend, view: View)]()
    private(set) var boundary = 0, layout = 0, hostLayout = 0
    private(set) var direct = 0, reordered = 0, commands = 0

    init() {}

    func origin(_ name: String) -> StageOrigin {
        guard let source = producer[name] else { return .host }
        return StageOrigin(view: source.view, backend: source.backend)
    }

    mutating func store(_ key: String, _ view: View, backend: Backend = .accelerate) {
        views[key] = [view]
        producer[key] = view == .host ? nil : (backend, view)
    }

    mutating func access(_ key: String, as view: View, bytes: Int, rows: Int, backend: Backend = .accelerate) {
        var present = views[key, default: []]
        let distinct = rows > 1 && bytes / rows > MemoryLayout<Float>.stride
        if let source = producer[key], view != .host && source.backend != backend {
            if source.view != view && distinct { reordered += bytes }
            else { direct += bytes }
        }
        guard !present.contains(view) else { return }
        if view == .host || (!present.contains(.rows) && !present.contains(.channels)) {
            boundary += bytes
            let packs = view == .channels || (view == .host && !present.contains(.rows))
            if packs && distinct {
                hostLayout += bytes
                layout += bytes
            }
        } else if distinct {
            layout += bytes
            commands += 1
        }
        present.insert(view)
        views[key] = present
    }
}
