import Foundation

/// Local generated rows only. A complete, fenced request is the unit of
/// selection. Per-stage counters explain a decision without replacing it.
public struct EncoderDecoderTrial: Codable, Sendable {
    public let reference: String
    public let selected, singleDevice: String?
    public let minimumUses, singleDeviceUses: Int?
    public let preparationAndChecksMS, additionalSplitMS: Double
    public let samplesMS: [String: [Double]]
    public let activities: [String: [EncoderDecoderActivity]]
    public let rejected: [String: String]
    static let rounds = 6

    static func decide(
        reference: String, forms: [String: GraphExecution], times: [String: [Double]],
        activities: [String: [EncoderDecoderActivity]], failures: [String: String], elapsedMS: Double,
        splitMS: Double = 0
    ) throws -> Self {
        func valid(_ name: String) -> Bool {
            guard failures[name] == nil, let samples = times[name], samples.count == rounds else { return false }
            return samples.allSatisfy { $0.isFinite && $0 > 0 }
        }
        guard forms[reference] == .whole, valid(reference), let host = times[reference],
            elapsedMS >= 0, elapsedMS.isFinite, splitMS >= 0, splitMS <= elapsedMS
        else { throw AdaptiveError("missing encoder-decoder control") }
        var rejected = failures
        let single = forms.keys.filter { forms[$0] == .whole && valid($0) }
        let incomplete = forms.keys.contains { forms[$0] == .whole && !valid($0) }
        func winner(mixed: Bool) -> (name: String, cost: Double, uses: Int)? {
            var best: (String, Double, Int)?
            for name in forms.keys.sorted() where name != reference && (forms[name] == .mixed) == mixed {
                guard valid(name), let samples = times[name] else {
                    if rejected[name] == nil { rejected[name] = "incomplete comparison" }
                    continue
                }
                let controls = mixed ? single : [reference]
                guard (!mixed || !incomplete), controls.allSatisfy({ control in
                    guard let anchor = times[control] else { return false }
                    return ProgramTrial.beats(samples, anchor) && median(samples) < median(anchor)
                }) else {
                    rejected[name] = mixed ? "missing control or unstable gain over intact routes"
                        : "no stable gain over CPU"
                    continue
                }
                let cost = median(samples)
                // A faster intact route can repay most of the CPU delta
                // without the mixed-route setup and timing passes.
                let anchor = controls.compactMap { times[$0] }.map { median($0) }.min() ?? median(host)
                let repayment = max(
                    elapsedMS / (median(host) - cost),
                    mixed ? splitMS / (anchor - cost) : 0)
                guard repayment.isFinite, repayment >= 0, repayment < 4096 else {
                    rejected[name] = "comparison cost exceeds reuse budget"
                    continue
                }
                if cost < (best?.1 ?? .infinity) { best = (name, cost, max(3, Int(repayment) + 1)) }
            }
            return best
        }
        let anchor = winner(mixed: false)
        let split = winner(mixed: true)
        let selected = split ?? anchor
        return Self(
            reference: reference, selected: selected?.name, singleDevice: anchor?.name,
            minimumUses: selected?.uses, singleDeviceUses: anchor?.uses, preparationAndChecksMS: elapsedMS,
            additionalSplitMS: splitMS, samplesMS: times, activities: activities, rejected: rejected)
    }

    func choose(uses: Int, ready: Set<String>, vetoSplit: Bool) -> String? {
        if let selected, let minimumUses, uses >= minimumUses, ready.contains(selected),
            !vetoSplit || selected == singleDevice { return selected }
        if let singleDevice, let singleDeviceUses, uses >= singleDeviceUses,
            ready.contains(singleDevice) { return singleDevice }
        return nil
    }
}

struct EncoderDecoderOffer {
    let names: [String]
    let minimumUses, peak: Int

    private struct Direction: Hashable {
        let source, owner: Backend
    }

    init?(_ estimate: ColdStartEstimate, available: Int) {
        guard let choices = estimate.encoderDecoderCandidates else { return nil }
        let host = estimate.reference
        func steady(_ candidate: ColdStartEstimate.Candidate) -> Double { candidate.compute + candidate.transfer }
        let ordered = choices.filter { $0.route != host.route }.sorted {
            let a = steady($0), b = steady($1)
            return a == b ? $0.route < $1.route : a < b
        }
        // Keep the strongest intact alternative even if a split prices
        // lower. Explore at most one pair per direction before trying a
        // second layout of the same route.
        var menu = [host]
        var bytes = host.peakBytes
        let limit = available / 3
        guard bytes <= limit else { return nil }
        if let anchor = ordered.first(where: { $0.execution == .whole }) {
            guard anchor.peakBytes <= limit - bytes else { return nil }
            menu.append(anchor)
            bytes += anchor.peakBytes
        }
        var seen = Set<Direction>()
        let control = menu.map(steady).min() ?? steady(host)
        for choice in ordered where choice.execution == .mixed && menu.count < 5 {
            guard let stage = choice.encoderDecoder, let owner = choice.state?.owner,
                choice.peakBytes <= limit - bytes, 0.75 * steady(choice) < control,
                seen.insert(Direction(source: stage.producer, owner: owner)).inserted else { continue }
            menu.append(choice)
            bytes += choice.peakBytes
        }
        guard let best = menu.dropFirst().map(steady).min() else { return nil }
        let potential = steady(host) - 0.75 * best
        guard potential > 0 else { return nil }
        let passes = Double(EncoderDecoderTrial.rounds + 2)
        let study = menu.reduce(passes * steady(host)) { $0 + $1.setup + passes * steady($1) }
        let uses = study / potential
        guard uses.isFinite, uses < 4096 else { return nil }
        names = menu.map(\.route)
        peak = bytes
        minimumUses = max(3, Int(uses) + 1)
    }
}

extension EncoderDecoder {
    func compare(
        _ offer: EncoderDecoderOffer, request: RequestClass, current: @Sendable () -> Resources
    ) async throws -> EncoderDecoderTrial {
        let start = ContinuousClock.now
        let shape = try shape(request)
        func supply() throws -> Resources {
            try Task.checkCancellation()
            let live = current()
            guard live.permitsExploration(on: identity.hardware), offer.peak <= live.available / 3 else {
                throw AdmissionFailure.busy
            }
            return live
        }
        let live = try supply()
        guard shape.capacity <= 65_536,
            stream.rowAnalysis.peakBytes <= min(128 << 20, live.available / 3) / shape.capacity
        else { throw AdmissionFailure.insufficientMemory }
        let reference = try await control(request, resources: live)
        var bindings = [String: EncoderDecoderBinding]()
        var failures = [String: String]()
        var splitMS = 0.0
        var times = [String: [Double]]()
        var activities = [String: [EncoderDecoderActivity]]()
        for name in offer.names {
            let resource = try supply()
            let prepareStart = ContinuousClock.now
            defer {
                if graphExecutions[name] == .mixed { splitMS += milliseconds(.now - prepareStart) }
            }
            do {
                bindings[name] = try await prepare(request, route: name, resources: resource)
            } catch is CancellationError { throw CancellationError() }
            catch AdmissionFailure.busy { throw AdmissionFailure.busy }
            catch {
                if name == baseline { throw error }
                failures[name] = "specialization unavailable"
            }
        }
        for pass in 0..<(EncoderDecoderTrial.rounds + 2) {
            _ = try supply()
            let input = try generated(shape, pass: pass)
            let data = try inputs(input, key: request)
            let truth = try await reference.run(data)
            let order = pass.isMultiple(of: 2) ? offer.names : Array(offer.names.reversed())
            let shift = (pass / 2) % order.count
            for name in Array(order.dropFirst(shift)) + Array(order.prefix(shift)) {
                guard let binding = bindings[name], failures[name] == nil else { continue }
                _ = try supply()
                let checkStart = ContinuousClock.now
                defer {
                    if graphExecutions[name] == .mixed { splitMS += milliseconds(.now - checkStart) }
                }
                do {
                    if pass < 2 {
                        try await binding.check(data, against: truth)
                        continue
                    }
                    let tick = ContinuousClock.now
                    let result = try await binding.run(inputs(input, key: request))
                    let published = try decoder.program.array(result.output)
                    let ms = milliseconds(.now - tick)
                    let output = try decoder.program.outputMatrix(published, width: decoder.summary.outputWidth)
                    guard try output.worstRowError(to: truth.output) < 0.005,
                        let activity = result.traffic.encoderDecoder, activity.steps == request.expectedSteps
                    else { throw AdaptiveError("invalid encoder-decoder comparison") }
                    times[name, default: []].append(ms)
                    activities[name, default: []].append(activity)
                } catch is CancellationError { throw CancellationError() }
                catch {
                    if name == baseline { throw error }
                    failures[name] = "generated execution or row check failed"
                }
            }
        }
        _ = try supply()
        let forms = graphExecutions.filter { offer.names.contains($0.key) }
        return try EncoderDecoderTrial.decide(
            reference: baseline, forms: forms, times: times, activities: activities,
            failures: failures, elapsedMS: milliseconds(.now - start), splitMS: splitMS)
    }
}
