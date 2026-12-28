import Foundation

/// Shape-local evidence from generated rows. These values include the
/// complete TensorGraph forward pass, not an application's preprocessing.
public struct ExpertTrial: Codable, Sendable {
    public let reference, gpu: String
    public let parallel, selected: String?
    public let rounds: Int
    public let samplesMS: [String: [Double]]
    public let rejected: [String: String]
    public let preparationAndChecksMS, additionalParallelMS: Double
    public let minimumUses, gpuMinimumUses: Int?

    static let roundCount = 6

    static func decide(
        reference: String, gpu: String, parallel: String?, samples: [String: [Double]],
        failures: [String: String], elapsedMS: Double, parallelMS: Double
    ) throws -> Self {
        guard let host = samples[reference], host.count == roundCount,
            host.allSatisfy({ $0.isFinite && $0 > 0 }), elapsedMS.isFinite, elapsedMS >= 0,
            parallelMS.isFinite, parallelMS >= 0, parallelMS <= elapsedMS else {
            throw AdaptiveError("incomplete expert comparison")
        }
        var rejected = failures
        func valid(_ name: String) -> [Double]? {
            guard failures[name] == nil, let series = samples[name],
                series.count == roundCount, series.allSatisfy({ $0.isFinite && $0 > 0 }) else { return nil }
            return series
        }
        func repay(_ series: [Double], over control: [Double], spent: Double) -> Int? {
            guard ProgramTrial.beats(series, control) else { return nil }
            let saving = median(control) - median(series)
            guard saving > 0 else { return nil }
            let calls = spent / saving
            return calls < 4096 ? max(3, Int(calls) + 1) : nil
        }
        let gpuTimes = valid(gpu)
        let gpuUses = gpuTimes.flatMap { repay($0, over: host, spent: elapsedMS) }
        var selected = gpuUses == nil ? nil : gpu
        var uses = gpuUses
        if gpuUses == nil && rejected[gpu] == nil { rejected[gpu] = "no stable repayable GPU gain" }
        if let parallel, rejected[parallel] == nil {
            if let gpuTimes, let times = valid(parallel),
                let whole = repay(times, over: host, spent: elapsedMS),
                let incremental = repay(times, over: gpuTimes, spent: parallelMS)
            {
                selected = parallel
                uses = max(whole, incremental)
            } else {
                rejected[parallel] = "missing control or insufficient paired gain over both CPU and GPU"
            }
        }
        return Self(
            reference: reference, gpu: gpu, parallel: parallel, selected: selected, rounds: roundCount,
            samplesMS: samples, rejected: rejected, preparationAndChecksMS: elapsedMS,
            additionalParallelMS: parallelMS, minimumUses: uses, gpuMinimumUses: gpuUses)
    }

    /// The GPU alone can amortize sooner. It also remains the known
    /// alternative after an online veto of the concurrent implementation.
    func route(uses: Int, ready: Set<String>, vetoParallel: Bool) -> String? {
        if let selected, let minimumUses, uses >= minimumUses, ready.contains(selected),
            !vetoParallel || selected != parallel { return selected }
        if let gpuMinimumUses, uses >= gpuMinimumUses, ready.contains(gpu) { return gpu }
        return nil
    }
}

struct ExpertOffer: Sendable {
    let gpu: String
    let parallel: String?
    let minimumUses: Int
    let peak: Int

    /// A cheap screen using *steady* work. Model uncertainty can justify
    /// measuring a near tie, but never override a poor measured outcome.
    init?(_ estimate: ColdStartEstimate, available: Int) {
        guard let choices = estimate.expertCandidates,
            let control = choices.first(where: { $0.experts?.parallelLayers == 0 }) else { return nil }
        let host = estimate.reference.score
        let steady = control.compute + control.transfer
        let split = choices.filter {
            ($0.experts?.parallelLayers ?? 0) > 0 && $0.peakBytes <= available / 4
                && ($0.compute + $0.transfer) * 0.75 < min(host, steady)
        }.min { $0.score < $1.score }
        let best = min(steady, split.map { $0.compute + $0.transfer } ?? .infinity)
        let potential = host - 0.75 * best
        guard potential > 0 else { return nil }
        let study = control.setup + (split?.setup ?? 0)
            + Double(ExpertTrial.roundCount + 2) * (host + steady + (split?.compute ?? 0) + (split?.transfer ?? 0))
        guard (study / potential).isFinite, study / potential < 4096 else { return nil }
        minimumUses = max(3, Int(study / potential) + 1)
        gpu = control.route
        parallel = split?.route
        peak = max(estimate.reference.peakBytes, control.peakBytes, split?.peakBytes ?? 0)
    }
}

extension TensorGraph {
    /// Compare only generated inputs. All methods use the same shape,
    /// context islands, row values and output fence as a forward request.
    func compareExperts(
        _ offer: ExpertOffer, for request: RequestClass, streaming: StreamCompiler? = nil,
        scope: ColdScope = .request, current: @Sendable () -> Resources
    ) async throws -> ExpertTrial {
        let start = ContinuousClock.now
        let names = [baseline, offer.gpu] + [offer.parallel].compactMap { $0 }
        let prompt = request.shape[0]
        let sequence = request.phase == StreamCompiler.phase
        let rows = prompt + request.expectedSteps
        guard rows <= 65_536 && (!sequence || streaming != nil) else { throw AdmissionFailure.unavailable }
        var failures = [String: String]()
        var bindings = [String: BoundRoute<Matrix, Matrix>]()
        var samples = [String: [Double]]()
        var parallelMS = 0.0
        func supply() throws -> Resources {
            try Task.checkCancellation()
            let live = current()
            guard live.permitsExploration(on: identity.hardware), offer.peak <= live.available / 3 else {
                throw AdmissionFailure.busy
            }
            return live
        }
        func prepare(
            _ name: String, _ resources: Resources, checking: Bool
        ) async throws -> BoundRoute<Matrix, Matrix> {
            if sequence, let streaming {
                let capacity: Int
                let interface: StreamCompiler.Interface
                switch scope {
                case .session(let limit):
                    capacity = limit ?? rows
                    interface = .session
                case .request:
                    capacity = rows
                    interface = .closed
                default: throw AdmissionFailure.unavailable
                }
                let binding = try await streaming.bind(
                    request, route: name, capacity: capacity, resources: resources, interface: interface,
                    checkingExperts: checking)
                return BoundRoute { x in
                    let prefix = rows == prompt ? x : try x.taking(0..<prompt)
                    let tail = rows == prompt ? nil : try x.taking(prompt..<rows)
                    return try await binding.run(prefix, continuation: tail)
                }
            }
            let bound = try await bind(request, route: name, resources: resources, checkingExperts: checking)
            return BoundRoute { try await bound.run($0).tensor }
        }
        let full = RequestClass("forward", shape: [rows, program.inputWidth])
        let reference = try await bind(full, route: baseline, resources: supply())
        for name in names {
            let resources = try supply()
            if name == offer.parallel && bindings[offer.gpu] == nil {
                failures[name] = "GPU control unavailable"
                continue
            }
            let begin = ContinuousClock.now
            var issue = "expert specialization unavailable"
            do {
                let bound = try await prepare(name, resources, checking: false)
                if name != baseline || sequence {
                    let checked = try await prepare(name, resources, checking: true)
                    issue = "generated execution failed during qualification"
                    for pass in 0..<2 {
                        _ = try supply()
                        let x = try program.probe(rows: rows, pass: pass)
                        let expected = try await reference.run(x)
                        let result = try await checked.run(x)
                        guard try result.worstRowError(to: expected.tensor) < 0.005 else {
                            throw ExpertCheckFailure.output
                        }
                    }
                }
                bindings[name] = bound
            } catch is CancellationError {
                throw CancellationError()
            } catch AdmissionFailure.busy {
                throw AdmissionFailure.busy
            } catch {
                if name == baseline { throw error }
                failures[name] = (error as? ExpertCheckFailure)?.rawValue ?? issue
            }
            if name == offer.parallel { parallelMS += milliseconds(.now - begin) }
        }
        guard bindings[offer.gpu] != nil else {
            return ExpertTrial(
                reference: baseline, gpu: offer.gpu, parallel: offer.parallel, selected: nil, rounds: 0,
                samplesMS: [:], rejected: failures, preparationAndChecksMS: milliseconds(.now - start),
                additionalParallelMS: parallelMS, minimumUses: nil, gpuMinimumUses: nil)
        }
        for pass in 0..<ExpertTrial.roundCount {
            let x = try program.probe(rows: rows, pass: pass + 2)
            // Six rounds give each of three implementations every position
            // twice and balance the immediately preceding implementation.
            let order = pass.isMultiple(of: 2) ? names : Array(names.reversed())
            let shift = (pass / 2) % order.count
            var values = [String: Matrix]()
            for name in Array(order.dropFirst(shift)) + Array(order.prefix(shift)) {
                guard let bound = bindings[name], failures[name] == nil else { continue }
                _ = try supply()
                let tick = ContinuousClock.now
                do {
                    let result = try await bound.run(x)
                    let ms = milliseconds(.now - tick)
                    if name == offer.parallel { parallelMS += ms }
                    samples[name, default: []].append(ms)
                    values[name] = result
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    if name == baseline { throw error }
                    failures[name] = "generated execution failed"
                }
            }
            guard let truth = values[baseline] else { throw AdmissionFailure.unavailable }
            for (name, value) in values where name != baseline {
                if try value.worstRowError(to: truth) >= 0.005 { failures[name] = "per-row disagreement" }
            }
        }
        _ = try supply()
        return try ExpertTrial.decide(
            reference: baseline, gpu: offer.gpu, parallel: offer.parallel, samples: samples, failures: failures,
            elapsedMS: milliseconds(.now - start), parallelMS: parallelMS)
    }
}
