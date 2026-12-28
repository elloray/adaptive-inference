import Foundation

extension StreamCompiler {
    /// Prefer a self-contained decoder. Other generated regions may need
    /// separate cold specializations and are outside this transfer protocol.
    var continuationTarget: String? {
        let eligible = placements.values.filter {
            $0.storage == .privateMetal && $0.path.blocks.isEmpty && !$0.promptOnlyRegions && $0.experts == nil
        }
        return eligible.sorted {
            if $0.residentRows != $1.residentRows { return $0.residentRows }
            return $0.route.id < $1.route.id
        }.first?.route.id
    }
}

extension EditableModel: TransitionModel {
    var transitionCompiler: StreamCompiler? { streaming }

    /// Exercise both directions in private sessions before moving any
    /// application state. All timed rows have a corresponding host result.
    func probeTransition(
        _ request: RequestClass, route: String, capacity: Int, resources: Resources
    ) async throws -> TransitionRates {
        let start = ContinuousClock.now
        guard let compiler = streaming, compiler.accepts(request), request.phase == StreamCompiler.openPhase,
            route == compiler.continuationTarget else { throw AdmissionFailure.unavailable }
        let prompt = request.shape[0]
        let steps = TransitionSamples.steps
        let rows = prompt + steps
        let limit = min(64 << 20, resources.available / 4)
        guard rows <= capacity, rows <= 8192, compiler.rowAnalysis.peakBytes <= limit / rows,
            let spec = try? compiler.footprint(
                request, route: route, capacity: capacity, resources: resources, interface: .session),
            spec.peak <= resources.available / 3,
            UInt64(spec.peak) <= (identity.hardware.metalWorkingSet ?? 0)
        else { throw AdmissionFailure.insufficientMemory }
        let work = try program.analyze(rows: rows)
        guard work.peakBytes <= limit,
            work.multiplyAccumulates.values.reduce(0.0, { $0 + Double($1) }) <= 4_294_967_296 else {
            throw AdmissionFailure.unavailable
        }
        let control = try await graph.bind(
            RequestClass("forward", shape: [rows, program.inputWidth]), route: baseline, resources: resources)
        let local = try await compiler.bind(
            request, route: baseline, capacity: prompt + 3, resources: resources, continuingTo: capacity)
        _ = try await compiler.bind(request, route: route, capacity: capacity, resources: resources)
        var samples = TransitionSamples()
        for pass in 0..<2 {
            try Task.checkCancellation()
            let x = try program.probe(rows: rows, pass: pass)
            let reference = try await control.run(x).tensor
            var state = try local.makeState()
            let first = try await state.append(x.taking(0..<prompt))
            guard try first.worstRowError(to: reference.taking(0..<prompt)) < 0.005 else {
                throw AdaptiveError("initial state failed transition check")
            }
            try await samples.measure(
                compiler: compiler, initial: state, request: request, route: route, resources: resources,
                inputs: { i in try x.taking((prompt + i)..<(prompt + i + 1)) },
                verify: { i, result in
                    let range = (prompt + i)..<(prompt + i + 1)
                    guard try result.worstRowError(to: reference.taking(range)) < 0.005 else {
                        throw AdaptiveError("state transfer disagrees with host")
                    }
                })
        }
        return try samples.rates(
            route: route, schema: compiler.schema, prompt: prompt, capacity: capacity, start: start)
    }
}

/// Timing excludes tokenization, output transforms and checking. Both
/// directions and the row immediately following each copy are exercised.
struct TransitionSamples: Sendable {
    private var host = [Double](), device = [Double](), upload = [Double](), download = [Double]()
    private var firstUploadStepMS = 0.0, firstDownloadStepMS = 0.0
    static let steps = 10

    mutating func measure(
        compiler: StreamCompiler, initial: StreamState, request: RequestClass, route: String,
        resources: Resources, inputs: (Int) throws -> Matrix, verify: (Int, Matrix) throws -> Void
    ) async throws {
        var state = initial
        for i in 0..<Self.steps {
            try Task.checkCancellation()
            let input = try inputs(i)
            if i == 3 || i == 8 {
                let before = ContinuousClock.now
                state = try await compiler.move(
                    state, to: i == 3 ? route : "host", request: request, resources: resources,
                    through: request.shape[0] + (i == 3 ? 8 : Self.steps))
                let ms = milliseconds(.now - before)
                if i == 3 { upload.append(ms) } else { download.append(ms) }
            }
            let tick = ContinuousClock.now
            let result = try await state.append(input)
            let ms = milliseconds(.now - tick)
            try verify(i, result)
            // Charge a cold resume once, never on every remaining row.
            switch i {
            case 3: firstUploadStepMS = max(firstUploadStepMS, ms)
            case 8: firstDownloadStepMS = max(firstDownloadStepMS, ms)
            case 4..<8: device.append(ms)
            default: host.append(ms)
            }
        }
    }

    func rates(
        route: String, schema: GraphStateSchema, prompt: Int, capacity: Int, start: ContinuousClock.Instant
    ) throws -> TransitionRates {
        let up = try KVTransfer(schema: schema, position: prompt + 3, capacity: capacity)
        let down = try KVTransfer(schema: schema, position: prompt + 8, capacity: capacity)
        return TransitionRates(
            route: route, hostMS: median(host), deviceMS: median(device),
            uploadMS: upload.max() ?? .infinity, downloadMS: download.max() ?? .infinity,
            uploadBytes: up.bytes, downloadBytes: down.bytes,
            qualificationMS: milliseconds(.now - start),
            firstUploadStepMS: firstUploadStepMS, firstDownloadStepMS: firstDownloadStepMS)
    }
}
