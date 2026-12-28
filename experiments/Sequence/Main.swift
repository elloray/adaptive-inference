import AdaptiveInference
import Foundation

private struct Trial: Codable, Sendable {
    let arm: String
    let route: String?
    let source: Int?
    let goal: Goal
    let steps, round: Int
    let clips: [Int]
}

private struct Job: Decodable, Sendable {
    let length: Int
    let minimumMS: Int?
    let seeds: [Int]
    let variants: [Candidate]
    let baseline: String
    let trials: [Trial]
}

private struct Validation: Encodable {
    let seed: Int
    let route: String
    let errors: [Double]
    let firstMS: Double
}

private struct Sample: Encodable {
    let clip: Int
    let elapsedMS, prefillMS, relativeL2: Double
    let decodeMS: [Double]
    let decision: Decision
}

private struct Window: Encodable {
    let trial: Trial
    let cycles, warmup: Int
    let warmMS, start, end, ms: Double
    let results: [Sample]
    var observation: FeedbackRun.Reading?
}

private struct Load: Encodable {
    let reuse: Reuse
    let source: Specialization
    let waitMS: Double
}

private struct Batch: Encodable {
    let identity: PlanIdentity
    let loading: [String: Load]
    let planDigest: String?
    let validation: [Validation]
    let windows: [Window]
}

/// Timed workers contain no Python. A full request includes selection, a
/// fresh session, prefill, sequential waits and materializing the last query.
/// All arrays for identical prompts are prepared before the timed window.
@main
enum SequenceLab {
    static func main() async {
        do { try await run() } catch {
            FileHandle.standardError.write(Data("SequenceLab: \(error)\n".utf8))
            exit(1)
        }
    }

    private static func run() async throws {
        let command = CommandLine.arguments.dropFirst().first ?? ""
        let contention = command == "contention", live = command == "feedback"
        let replay = command == "replay"
        let args = CommandLine.arguments.dropFirst(contention || live || replay ? 2 : 1).map {
            URL(fileURLWithPath: $0)
        }
        if replay {
            try check(args.count == 3, "usage: SequenceLab replay RESULT FIRST SECOND")
            return try FeedbackRun.replay(args[0], args[1], args[2])
        }
        try check(
            live ? args.count == 7 : args.count == 4 || args.count == 5,
            "usage: SequenceLab [feedback] ASSETS INPUTS JOB RESULT [PLAN [PLAN POWER]]")
        let job = try Evidence.read(Job.self, at: args[2])
        try check(
            (1...4096).contains(job.length) && !job.seeds.isEmpty && Set(job.seeds).count == job.seeds.count,
            "invalid job")
        let minimum = job.minimumMS ?? 2000
        try check((2000...30000).contains(minimum), "invalid measurement duration")
        let programs = try job.variants.map { try $0.bind(assets: args[0], length: job.length) }
        if contention {
            try check(
                args.count == 5 && job.seeds.count == 2, "contention requires two inputs and an existing plan")
            let features = try job.seeds.map { try Features(args[1], seed: $0, length: job.length) }
            return try await compete(
                variants: programs, baseline: job.baseline, samples: features,
                planURL: args[4], destination: args[3])
        }
        let model = try await Recurrent(revision: "causal-layer-v1", baseline: job.baseline, variants: programs)
        {
            RequestClass("layer", shape: [$0.features.n], expectedSteps: $0.steps)
        }
        try check(model.failures.isEmpty, "unexpected rejection \(model.failures)")
        let plan = try args.count == 5 ? Calibration.load(from: args[4], identity: model.identity) : nil
        let planDigest = try args.count == 5 ? Evidence.digest(file: args[4]) : nil
        let loading = model.loading.mapValues { Load(reuse: $0.reuse, source: $0.source, waitMS: $0.waitMS) }
        var features = [Int: Features]()
        for seed in job.seeds { features[seed] = try Features(args[1], seed: seed, length: job.length) }
        var validation = [Validation]()
        for route in model.resident.sorted() {
            for seed in job.seeds {
                guard let feature = features[seed] else { throw AdaptiveError("missing input") }
                let trace = Trace()
                let start = ContinuousClock.now
                let full = try await model.execute(
                    SequenceInput(features: feature, steps: 16, trace: trace), route: route)
                let elapsed = milliseconds(.now - start)
                var values = trace.values.withLock { $0 }
                values.append(try feature.error(full.value, after: 16))
                try check(values.count == 17, "did not see the entire sequence")
                validation.append(Validation(seed: seed, route: route, errors: values, firstMS: elapsed))
            }
        }
        var controllers: FeedbackRun?
        let log: ChipPowerLog?
        if live {
            controllers = try FeedbackRun(identity: model.identity, first: args[4], second: args[5])
            try check(controllers?.available == model.resident, "feedback expects resident variants")
            log = try ChipPowerLog(args[6])
        } else {
            log = nil
        }
        var windows = [Window]()
        for (i, trial) in job.trials.enumerated() {
            try check(
                Set(trial.clips) == Set(job.seeds) && trial.clips.count == job.seeds.count
                    && (1...16).contains(trial.steps), "unexpected test order or step count")
            let inputs = try trial.clips.map { seed in
                guard let feature = features[seed] else { throw AdaptiveError("missing input") }
                return SequenceInput(features: feature, steps: trial.steps)
            }
            var choice: FeedbackRun.Choice?
            let mode: ExecutionMode
            if live {
                let requests = try Set(inputs.map { try model.classify($0) })
                guard trial.goal == .energy && trial.route == nil && requests.count == 1,
                    ["live", "frozen", "shared"].contains(trial.arm), let request = requests.first,
                    let source = trial.source,
                    let selected = try controllers?.choose(
                        source: source, live: trial.arm != "frozen", shared: trial.arm == "shared",
                        request: request)
                else { throw AdaptiveError("expected a homogeneous feedback window") }
                choice = selected
                mode = .fixed(selected.decision.route)
            } else if let route = trial.route {
                mode = .fixed(route)
            } else {
                try check(
                    plan != nil && ["dynamic", "frozen"].contains(trial.arm), "missing plan or invalid arm")
                mode = trial.arm == "dynamic" ? .dynamic : .frozen
            }
            let engine = try Adaptive.load(model: model, goal: trial.goal, mode: mode, calibration: plan)
            var row = try await measure(engine, inputs, trial, Double(minimum))
            if let choice, let log {
                let window = try Calibrator.Window(
                    start: Date(timeIntervalSince1970: row.start),
                    end: Date(timeIntervalSince1970: row.end), ms: row.ms, requests: row.results.count)
                let power = try await log.measure(window)
                row.observation = controllers?.observe(choice, window: window, power: power)
            }
            windows.append(row)
            FileHandle.standardError.write(
                Data(
                    "\(i+1)/\(job.trials.count) \(trial.arm) \(trial.steps) \(row.results.count) requests\n"
                        .utf8))
        }
        let batch = Batch(
            identity: model.identity, loading: loading, planDigest: planDigest,
            validation: validation, windows: windows)
        try Evidence.save(batch, at: args[3])
    }

    private static func measure(
        _ engine: Engine<Recurrent>, _ inputs: [SequenceInput],
        _ trial: Trial, _ minimumMS: Double
    ) async throws -> Window {
        let before = ContinuousClock.now
        var warmup = 0
        repeat {
            _ = try await engine.run(inputs[warmup % inputs.count])
            warmup += 1
        } while warmup < 12 || milliseconds(.now - before) < 450
        let warmMS = milliseconds(.now - before)
        var pending = [(Inference<Recurrent.Output>, Double)]()
        var cycles = 0
        let start = Date(), tick = ContinuousClock.now
        repeat {
            for input in inputs {
                let t = ContinuousClock.now
                let result = try await engine.run(input)
                pending.append((result, milliseconds(.now - t)))
            }
            cycles += 1
        } while milliseconds(.now - tick) < minimumMS
        let end = Date(), ms = milliseconds(.now - tick)
        // No reference arithmetic, power reads or file I/O in the hot loop.
        var samples = [Sample]()
        for (n, item) in pending.enumerated() {
            let index = n % inputs.count
            let (result, elapsed) = item
            let output = result.output, receipt = result.receipt
            try check(
                receipt.request.expectedSteps == trial.steps && output.decodeMS.count == trial.steps
                    && receipt.declined.isEmpty, "unexpected request shape or route rejection")
            let error = try inputs[index].features.error(output.value, after: trial.steps)
            samples.append(
                Sample(
                    clip: trial.clips[index], elapsedMS: elapsed, prefillMS: output.prefillMS,
                    relativeL2: error, decodeMS: output.decodeMS, decision: receipt.decision))
        }
        return Window(
            trial: trial, cycles: cycles, warmup: warmup, warmMS: warmMS, start: start.timeIntervalSince1970,
            end: end.timeIntervalSince1970, ms: ms, results: samples)
    }
}
