import Foundation
import MetalPerformanceShaders

/// A structural comparison. Scores use relative work units only. No timing
/// or energy fields can be populated from these values.
public struct ColdStartEstimate: Codable, Sendable {
    public struct Candidate: Codable, Sendable {
        public let route: String
        public let execution: GraphExecution
        public let compute, transfer, setup: Double
        public let boundaryBytes, layoutBytes, packedWeightBytes, peakBytes, submissions: Int
        /// Setup is divided by expected uses. The upper score penalizes
        /// uncertain device throughput, conversions and specialization.
        public let score, upperScore: Double
    }

    public let expectedUses: Int
    public let reference, whole: Candidate
    /// The cheapest nominal intact control may itself be too uncertain
    /// to replace the host. A split must still beat it.
    public let splitControl: Candidate
    public let split: Candidate?
    /// Relative headroom after uncertainty. Negative means a loss.
    public let splitMargin: Double?
    /// Reuse needed to recover checks and cold setup against the host
    /// for the recommended implementation, assuming unchanged residency.
    public let minimumUsesForCheck: Int?
    public let recommendation: Candidate
    public let reason: String
    public let considered, excluded: Int
}

struct ColdLayout {
    let route: Route
    let generated: GeneratedPath
    let scoreBytes: Int
}

/// Prices only visible operations. A unit is the relative effort of moving
/// one Float32 element. Coefficients below are conservative, replaceable
/// heuristics, independent of model names, token thresholds and benchmark data.
struct ColdCosts: Sendable {
    typealias Candidate = ColdStartEstimate.Candidate

    private struct Bill: Sendable {
        let route: String
        let execution: GraphExecution
        var host = 0.0, device = 0.0, overhead = 0.0
        var preparation = [(id: String, cost: Double)]()
        var boundary = 0, layout = 0, weights = 0, submissions = 0
        var peak = 0, largest = 0
        var metal = false, ane = false

        func price(
            hardware: HardwareProfile, resources: Resources, warm: Bool, residentBlocks: Set<String>, uses: Int
        ) -> Candidate? {
            guard peak <= resources.available else { return nil }
            if metal || ane {
                guard resources.pressure == 1, resources.thermal < 2, !resources.lowPower,
                    resources.powerSource == hardware.powerSource, resources.lowPower == hardware.lowPower,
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
            let transfer = overhead + (Double(boundary) + Double(weights)) * 0.5 + Double(layout)
            let share = build / Double(uses)
            let total = host + device + transfer + share
            let upper = host + (ane ? 1.65 : 1.35) * device + 1.5 * transfer + 2 * share
            guard total > 0 && upper.isFinite else { return nil }
            return Candidate(
                route: route, execution: execution, compute: host + device, transfer: transfer, setup: build,
                boundaryBytes: boundary, layoutBytes: layout, packedWeightBytes: weights, peakBytes: peak,
                submissions: submissions, score: total, upperScore: upper)
        }
    }

    private let hardware: HardwareProfile
    private let baseline: String
    private let bills: [Bill]

    init(_ graph: TensorGraph, request: RequestClass) throws {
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
            try Self.bill(path, program: program, rows: rows, analysis: analysis, profile: profile)
        }
    }

    private struct Expression: Hashable {
        let op: TensorProgram.Step.Kernel
        let inputs: [String]
        let backend: Backend
    }

    private static func bill(
        _ path: ColdLayout, program: TensorProgram, rows: Int, analysis a: Dataflow.Analysis,
        profile: HardwareProfile
    ) throws -> Bill? {
        let stages = path.route.stages.dropFirst()
        let devices = Set(stages.map(\.backend))
        guard stages.count == program.steps.count, !devices.isEmpty else { return nil }
        var cost = Bill(route: path.route.id, execution: devices.count == 1 ? .whole : .mixed)
        let cpu = Double(max(4, min(profile.cores, 16) * 2))
        let maxWidth = path.generated.maxWidth
        let temporary = try maxWidth > 0 ? product([rows, maxWidth, 8]) : 0
        guard path.scoreBytes <= 512 << 20, path.route.additionalBytes <= 512 << 20,
            temporary <= 512 << 20 else { return nil }
        cost.peak = a.peakBytes + path.scoreBytes + path.route.additionalBytes
        if !path.generated.blocks.isEmpty {
            cost.peak += temporary
            cost.largest = temporary / 2
        }
        // Model the same host/row/channel views as ActivationStore. A
        // fan-out needs at most one copy per value and destination order.
        enum View: Hashable { case host, rows, channels }
        var views: [String: Set<View>] = ["input": [.host]]
        func access(_ key: String, as view: View) {
            var present = views[key, default: []]
            guard !present.contains(view), let bytes = a.bytes[key] else { return }
            if view == .host {
                cost.boundary += bytes
                if !present.contains(.rows) && rows > 1 && bytes / rows > 4 { cost.layout += bytes }
            } else {
                if !present.contains(.rows) && !present.contains(.channels) {
                    cost.boundary += bytes
                    present.insert(.rows)
                }
                if !present.contains(view) && rows > 1 && bytes / rows > 4 { cost.layout += bytes }
            }
            present.insert(view)
            views[key] = present
        }
        var memo = Set<Expression>()
        for (stage, step) in zip(stages, program.steps) {
            guard stage.name == step.name, let width = a.bytes[step.name], let source = step.inputs.first,
                let first = a.bytes[source], let macs = a.multiplyAccumulates[step.name]
            else { return nil }
            let generated = path.generated.owner[step.name]
            if generated == nil {
                let key = Expression(op: step.kernel, inputs: step.inputs, backend: stage.backend)
                for name in step.inputs { access(name, as: .host) }
                views[step.name] = [.host]
                if !memo.insert(key).inserted { continue }
            }
            let input = step.inputs.reduce(0) { $0 + (a.bytes[$1] ?? 0) }
            let weight = step.kernel.parameters.reduce(0) {
                $0 + (program.weights[$1]?.elements.count ?? 0) * 4
            }
            var traffic = Double(input + width + weight) / 4
            var arithmetic = Double(macs)
            var parallel = cpu
            switch step.kernel {
            case .identity: traffic = 1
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
                    access(block.region.input, as: ane ? .channels : .rows)
                    cost.submissions += 1
                    let setup = (ane ? 64.0 : 16.0) * 1_048_576 + Double(block.weightBytes)
                    cost.preparation.append((block.id, setup))
                    cost.overhead += ane ? 524_288 : 262_144
                    cost.ane = cost.ane || ane
                    // Even a Core ML preference can bind through shared
                    // Metal buffers when the tensor executor has a device.
                    cost.metal = cost.metal || !ane || profile.metal != nil
                }
                if step.name == block.region.output { views[step.name] = [ane ? .channels : .rows] }
                cost.largest = max(cost.largest, width, weight)
                cost.device += max(traffic / 2, arithmetic / (cpu * (ane ? 5 : 4)))
            } else if stage.backend == .metal {
                // A standalone MPS product packs two inputs and waits for
                // one readback, even next to another MPS product.
                guard case .projection(let id) = step.kernel, let matrix = program.weights[id] else { return nil }
                guard matrix.columns <= 65_536 && matrix.rows <= 65_536 else { return nil }
                let stride = MPSMatrixDescriptor.rowBytes(fromColumns: matrix.columns, dataType: .float32)
                let result = MPSMatrixDescriptor.rowBytes(fromColumns: matrix.rows, dataType: .float32)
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
        access(program.output, as: .host)
        return cost
    }

    func rank(
        resources: Resources, resident: Set<String>, expectedUses: Int, excluding: Set<String> = [],
        residentBlocks: Set<String> = []
    ) throws -> ColdStartEstimate
    {
        try require(expectedUses > 0, "missing expected use count")
        let choices = bills.compactMap { bill in
            excluding.contains(bill.route) ? nil : bill.price(
                hardware: hardware, resources: resources, warm: resident.contains(bill.route),
                residentBlocks: residentBlocks, uses: expectedUses)
        }
        guard let host = choices.first(where: { $0.route == baseline }) else {
            throw AdmissionFailure.insufficientMemory
        }
        // Give the intact implementation the tie. A proposed accelerator
        // must beat the host even when overheads move against it.
        let intact = choices.filter { $0.execution == .whole && $0.route != baseline }
        let alternate = intact.min { $0.upperScore < $1.upperScore }
        let whole = alternate.flatMap { $0.upperScore < 0.9 * host.score ? $0 : nil } ?? host
        let control = intact.reduce(host) { $1.score < $0.score ? $1 : $0 }
        let split = choices.filter { $0.execution == .mixed }.min { $0.upperScore < $1.upperScore }
        let recommendation: Candidate
        let reason: String
        if let split, split.upperScore < 0.9 * control.score {
            recommendation = split
            reason = "split covers transfers, synchronization and uncertainty"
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
            let checks = 2 * (host.score + recommendation.compute + recommendation.transfer)
            let threshold = (checks + fixed) / (host.score - steady)
            guard threshold.isFinite && threshold >= 0 && threshold < Double(Int.max / 2) else {
                throw AdaptiveError("invalid analytical reuse bound")
            }
            minimumUses = max(3, Int(threshold) + 1)
        }
        return ColdStartEstimate(
            expectedUses: expectedUses, reference: host, whole: whole, splitControl: control, split: split,
            splitMargin: split.map { 1 - $0.upperScore / control.score }, minimumUsesForCheck: minimumUses,
            recommendation: recommendation, reason: reason, considered: choices.count, excluded: bills.count - choices.count)
    }
}
