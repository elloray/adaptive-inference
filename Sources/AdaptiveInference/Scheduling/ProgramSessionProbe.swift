import CoreAI
import Foundation

/// Only synthesized frames enter this harness. Each pass allocates private
/// state and exercises the same prefill/decode code as an application stream.
struct SequenceProbe: Sendable {
    let contract: SequenceSession.Contract
    let prompt: [String: NDArray]
    let tokens: [[String: NDArray]]
    let frames: [ProgramStepShape]

    private func checkState(_ stream: SequenceSession, after step: Int) throws {
        guard stream.dynamicStateShapes == frames[step].state else {
            throw AdaptiveError("generated request changed feedback extents")
        }
    }

    init(
        _ input: FunctionInput, contract: SequenceSession.Contract, program: Program, frames: [ProgramStepShape]
    ) throws {
        self.frames = frames
        let steps = frames.count - 1
        guard steps > 0, let a = program.descriptors[contract.prefill], let b = program.descriptors[contract.decode] else {
            throw AdmissionFailure.unavailable
        }
        self.contract = contract
        prompt = try SequenceBindings.read(input, a.inputNames.filter { !contract.zeroed.contains($0) }, "prefill/")
        let owned = Set(contract.links.keys).union(contract.retained.keys)
        let names = b.inputNames.filter { !owned.contains($0) }
        tokens = try (0..<steps).map { try SequenceBindings.read(input, names, "decode/\($0)/") }
    }

    typealias Sample = ProgramPhase.Sample

    func measure(
        _ program: Program, budget: MemoryBudget, phase: ProgramTransfer? = nil,
        current: @Sendable () -> Resources, check: @Sendable () throws -> Void
    ) async throws -> (Sample, [String: NDArray]) {
        try check()
        let stream = try SequenceSession(program: program, contract: contract, stateBudget: budget)
        let tick = ContinuousClock.now
        let first = try await stream.prefill(prompt)
        let prefillMS = milliseconds(.now - tick)
        try checkState(stream, after: 0)
        var outputs = [String: NDArray]()
        for (name, tensor) in first { outputs["prefill/" + name] = tensor }
        var moveMS = 0.0, stepsMS = 0.0
        var transport: ProgramTransport?
        if let phase {
            guard program === phase.reference, phase.budget === budget else { throw AdmissionFailure.unavailable }
            try check()
            let start = ContinuousClock.now
            transport = try await stream.handoffForProbe(
                phase, resources: current(), nextState: frames[1].state)
            moveMS = milliseconds(.now - start)
        }
        for (index, token) in tokens.enumerated() {
            try check()
            let step = ContinuousClock.now
            let values = try await stream.decode(token)
            stepsMS += milliseconds(.now - step)
            try checkState(stream, after: index + 1)
            for (name, tensor) in values { outputs["decode/\(index)/" + name] = tensor }
        }
        return (Sample(promptMS: prefillMS, decodeMS: stepsMS, moveMS: moveMS, transport: transport), outputs)
    }

    struct Handoff: Sendable {
        var up = 0.0, down = 0.0
        var firstUp = 0.0, firstDown = 0.0
        var outbound, inbound: ProgramTransport?

        mutating func record(_ sample: Self) throws {
            guard let a = sample.outbound, let b = sample.inbound,
                outbound == nil || outbound == a, inbound == nil || inbound == b
            else { throw AdmissionFailure.unavailable }
            outbound = a
            inbound = b
            up = max(up, sample.up)
            down = max(down, sample.down)
            firstUp = max(firstUp, sample.firstUp)
            firstDown = max(firstDown, sample.firstDown)
        }
    }

    /// Recheck the winning whole stream in lockstep. A private update
    /// may diverge before any public output does. A handoff needs another,
    /// separate comparison that actually changes owner in both directions.
    func verify(
        reference: Program, startingOn owner: Program, budget: MemoryBudget,
        transfer: ProgramTransfer? = nil, phase: ProgramTransfer? = nil,
        current: @Sendable () -> Resources,
        check: @Sendable () throws -> Void
    ) async throws -> Handoff {
        if let transfer {
            guard tokens.count >= 3, owner === reference, transfer.reference === owner,
                transfer.budget === budget else { throw AdmissionFailure.unavailable }
        }
        let control = try SequenceSession(program: reference, contract: contract, stateBudget: budget)
        let switched = try SequenceSession(program: owner, contract: contract, stateBudget: budget)
        try check()
        let expected = try await control.prefill(prompt)
        let actual = try await switched.prefill(prompt)
        try checkState(control, after: 0)
        try checkState(switched, after: 0)
        guard try ProgramResponse.matches(actual, expected) else { throw AdmissionFailure.unavailable }
        try await switched.verifyState(against: control)
        var sample = Handoff()
        if let phase {
            guard transfer == nil, phase.reference === owner, phase.budget === budget else {
                throw AdmissionFailure.unavailable
            }
            sample.outbound = try await switched.handoffForProbe(
                phase, resources: current(), nextState: frames[1].state)
            try await switched.verifyState(against: control)
        }
        for (i, token) in tokens.enumerated() {
            try check()
            if let bridge = transfer, i == 1 || i == tokens.count - 1 {
                let start = ContinuousClock.now
                let traffic = try await switched.handoffForProbe(
                    bridge, resources: current(), nextState: frames[i + 1].state)
                let elapsed = milliseconds(.now - start)
                if i == 1 {
                    sample.up = elapsed
                    sample.outbound = traffic
                } else {
                    sample.down = elapsed
                    sample.inbound = traffic
                }
                try await switched.verifyState(against: control)
            }
            let reference = try await control.decode(token)
            let start = ContinuousClock.now
            let result = try await switched.decode(token)
            let elapsed = milliseconds(.now - start)
            try checkState(control, after: i + 1)
            try checkState(switched, after: i + 1)
            if transfer != nil {
                if i == 1 { sample.firstUp = elapsed }
                if i == tokens.count - 1 { sample.firstDown = elapsed }
            }
            guard try ProgramResponse.matches(result, reference) else {
                throw AdaptiveError("preference change altered a public result")
            }
            try await switched.verifyState(against: control)
        }
        if transfer != nil && (sample.up <= 0 || sample.down <= 0 || sample.firstUp <= 0 || sample.firstDown <= 0) {
            throw AdmissionFailure.unavailable
        }
        return sample
    }
}

extension ProgramSearch {
    /// Raw native sessions can call other entries with the same state ABI.
    /// Require the alternate to preserve the entire callable interface.
    private func compatible(_ target: ProgramPlacement, with base: ProgramPlacement) -> Bool {
        let program = target.owner, reference = base.owner
        guard target.native.keys == base.native.keys else { return false }
        for (name, a) in reference.descriptors {
            guard let b = program.descriptors[name], Set(a.inputNames) == Set(b.inputNames),
                Set(a.outputNames) == Set(b.outputNames), Set(a.stateNames) == Set(b.stateNames) else { return false }
            func same(_ lhs: InferenceValue.Descriptor?, _ rhs: InferenceValue.Descriptor?) -> Bool {
                guard case .ndArray(let x) = lhs, case .ndArray(let y) = rhs else { return false }
                return x.shape == y.shape && x.scalarType == y.scalarType
            }
            for key in a.inputNames where !same(a.inputDescriptor(of: key), b.inputDescriptor(of: key)) { return false }
            for key in a.outputNames where !same(a.outputDescriptor(of: key), b.outputDescriptor(of: key)) { return false }
            let ownsState = Set(a.stateNames) == Set(base.native.keys)
            for key in a.stateNames {
                if ownsState, let x = base.native[key], let y = target.native[key] {
                    guard x == y || ProgramTransfer.canCopy(x, y) else { return false }
                    // Preserve the same set of callable successors in either direction.
                    let source: Void? = try? ProgramState.validate(x, against: a.stateDescriptor(of: key))
                    let destination: Void? = try? ProgramState.validate(y, against: b.stateDescriptor(of: key))
                    guard (source != nil) == (destination != nil) else { return false }
                } else {
                    guard case .ndArray(let x) = a.stateDescriptor(of: key),
                        case .ndArray(let y) = b.stateDescriptor(of: key),
                        x == y || ProgramTransfer.canCopy(x, y) else { return false }
                }
            }
        }
        return true
    }

    func compareStream(
        _ model: CoreWorkload, key: ProgramStreamKey, frames: [ProgramStepShape],
        current: @escaping @Sendable () -> Resources
    ) async throws -> ProgramStreamPlan {
        guard !comparing else { throw ProbeFailure.unavailable }
        guard streamChecks < 4, frames.count >= 2 else { throw AdmissionFailure.unavailable }
        let start = ContinuousClock.now
        let (request, response) = try ProgramStepShape.request(frames)
        let probe = try ProgramProbe(model: model, key: request, observed: response, sequence: key.contract)
        let steps = request.expectedSteps
        let reference = try model.stateOwner()
        let hardware = model.identity.hardware, budget = model.stateBudget
        let base = try ProgramPlacement(owner: reference, contract: key.contract)
        let stateBytes = try base.statePeak(frames)
        @Sendable func check() throws {
            try Task.checkCancellation()
            let live = current()
            guard live.permitsExploration(on: hardware),
                max(probe.workingBytes, stateBytes) <= live.available / 8 else { throw ProbeFailure.unavailable }
        }
        guard stateBytes <= budget.remaining else { throw ProbeFailure.unavailable }
        try check()
        comparing = true
        streamChecks += 1
        defer { comparing = false }
        let baseline = reference.preference
        let first = try probe.input(pass: 0)
        var placements = [baseline: base]
        var peaks = [baseline: stateBytes]
        var issues = [String: String]()
        for unit in alternatives(for: model) {
            try check()
            do {
                try asset.summary.checkRecurrent(on: unit)
                let pair = try await store.open(asset, preference: unit)
                let stream = try SequenceSession(program: pair.program, contract: key.contract)
                let peak = try stream.base.statePeak(frames)
                guard peak <= budget.remaining, peak <= current().available / 8,
                    compatible(stream.base, with: base) else {
                    throw AdmissionFailure.unavailable
                }
                placements[unit] = stream.base
                peaks[unit] = peak
            } catch is CancellationError { throw CancellationError() } catch {
                issues[unit.rawValue] = "specialization or session ABI unavailable"
            }
        }
        let programs = placements.mapValues(\.owner)
        let order = programs.keys.sorted { $0.rawValue < $1.rawValue }
        let rounds = 4
        var collected = [Preference: [SequenceProbe.Sample]]()
        for round in 0..<rounds {
            try check()
            let sequence = try SequenceProbe(
                round == 0 ? first : probe.input(pass: round),
                contract: key.contract, program: reference, frames: frames)
            var values = [Preference: [String: NDArray]]()
            let offset = round % order.count
            for unit in Array(order.dropFirst(offset)) + Array(order.prefix(offset)) where issues[unit.rawValue] == nil {
                guard let program = programs[unit] else { continue }
                do {
                    let (sample, result) = try await sequence.measure(program, budget: budget, current: current, check: check)
                    guard ProgramResponse(result) == response else { throw ProbeFailure.unknownOutput }
                    values[unit] = result
                    collected[unit, default: []].append(sample)
                } catch is CancellationError { throw CancellationError() }
                catch ProbeFailure.unavailable { throw ProbeFailure.unavailable }
                catch {
                    if unit == baseline { throw error }
                    issues[unit.rawValue] = "invalid stage or output extent"
                }
            }
            guard let truth = values[baseline] else { throw AdmissionFailure.unavailable }
            for (unit, result) in values where unit != baseline {
                if (try? ProgramResponse.matches(result, truth)) != true {
                    issues[unit.rawValue] = "a step disagreed with the reference"
                }
            }
        }
        try check()
        let samples = collected
        let valid = order.filter { issues[$0.rawValue] == nil && samples[$0]?.count == rounds }
        func times(_ unit: Preference, decode: Bool) -> [Double] {
            (samples[unit] ?? []).map { decode ? $0.decodeMS / Double(steps) : $0.total }
        }
        func best(decode: Bool) -> Preference? {
            let control = times(baseline, decode: decode)
            return valid.filter { $0 != baseline && ProgramTrial.beats(times($0, decode: decode), control) }
                .min { median(times($0, decode: decode)) < median(times($1, decode: decode)) }
        }
        let totals = Dictionary(uniqueKeysWithValues: valid.map { ($0.rawValue, median(times($0, decode: false))) })
        let comparisonLimit = min(512 << 20, current().available / 3) / (steps + 2)
        var winner = best(decode: false)
        if let unit = winner, let candidate = programs[unit] {
            do {
                guard let peak = peaks[unit], max(peak, stateBytes) <= comparisonLimit,
                    peak <= budget.remaining - stateBytes else {
                    throw AdmissionFailure.insufficientMemory
                }
                let input = try SequenceProbe(
                    probe.input(pass: rounds), contract: key.contract, program: reference, frames: frames)
                _ = try await input.verify(
                    reference: reference, startingOn: candidate, budget: budget, current: current, check: check)
            } catch is CancellationError { throw CancellationError() }
            catch ProbeFailure.unavailable { throw ProbeFailure.unavailable }
            catch AdmissionFailure.insufficientMemory {
                issues[unit.rawValue + "/whole"] = "insufficient headroom to verify private state"
                winner = nil
            } catch {
                issues[unit.rawValue] = "whole stream failed independent state or output checks"
                winner = nil
            }
        }
        var link: ProgramTransfer?
        var measured: SequenceProbe.Handoff?
        // A whole-session win does not authorize moving live state. Even
        // a slow starter can qualify as a faster continuation specialist.
        // Screen an uninterrupted control and one live session. The actual
        // handoff reserves only the nonshared groups and a successor write.
        let room = budget.remaining
        if let next = best(decode: true) ?? winner, let candidate = programs[next],
            let peak = peaks[next], issues[next.rawValue] == nil, steps >= 3,
            max(peak, stateBytes) <= comparisonLimit, stateBytes <= room,
            max(peak, stateBytes) <= room - stateBytes {
            do {
                let bridge = try ProgramTransfer(
                    reference: reference, candidate: candidate, contract: key.contract,
                    budget: budget)
                var worst = SequenceProbe.Handoff()
                for pass in (rounds + 1)...(rounds + 2) {
                    let input = try SequenceProbe(
                        probe.input(pass: pass), contract: key.contract, program: reference, frames: frames)
                    let sample = try await input.verify(
                        reference: reference, startingOn: reference, budget: budget,
                        transfer: bridge, current: current, check: check)
                    try worst.record(sample)
                }
                link = bridge
                measured = worst
            } catch is CancellationError { throw CancellationError() }
            catch ProbeFailure.unavailable { throw ProbeFailure.unavailable }
            catch { issues[next.rawValue + "/transfer"] = "state not portable or round trip failed" }
        }
        // Phase times nominate one ordered pair. They never qualify a
        // change of owner, even if both whole programs passed individually.
        var phased: ProgramPhaseProbe.Result?
        let eligible = samples.filter { issues[$0.key.rawValue] == nil && $0.value.count == rounds }
        if key.contract.prefill != key.contract.decode,
            let pair = ProgramPhase.Pair.propose(eligible),
            let prompt = programs[pair.prompt], let decode = programs[pair.decode],
            let control = programs[pair.control], let a = peaks[pair.prompt], let b = peaks[pair.decode] {
            do {
                let room = budget.remaining
                guard max(a, b, stateBytes) <= comparisonLimit, stateBytes <= room,
                    max(a, b) <= room - stateBytes else {
                    throw AdmissionFailure.insufficientMemory
                }
                let transfer = try ProgramTransfer(
                    reference: prompt, candidate: decode, contract: key.contract, budget: budget)
                phased = try await ProgramPhaseProbe(
                    pair: pair, bridge: transfer, control: control, reference: reference,
                    frames: frames, probe: probe
                ).compare(start: rounds + 3, rounds: rounds, current: current, check: check)
            } catch is CancellationError { throw CancellationError() }
            catch ProbeFailure.unavailable { throw ProbeFailure.unavailable }
            catch ProgramPhaseProbe.PhaseRejection.noGain {
                issues[pair.label] = "complete two-phase requests did not beat intact control"
            } catch AdmissionFailure.insufficientMemory {
                issues[pair.label] = "insufficient headroom for phase verification"
            } catch {
                issues[pair.label] = "phase boundary, state or outputs failed independent checks"
            }
        }
        try check()
        let elapsed = milliseconds(.now - start)
        let prices: TransitionRates?
        if let link, let measured, let up = measured.outbound, let down = measured.inbound {
            prices = TransitionRates(
                route: link.candidate.preference.rawValue, hostMS: median(times(baseline, decode: true)),
                deviceMS: median(times(link.candidate.preference, decode: true)),
                uploadMS: measured.up, downloadMS: measured.down,
                uploadBytes: up.logical, downloadBytes: down.logical, qualificationMS: elapsed,
                firstUploadStepMS: measured.firstUp, firstDownloadStepMS: measured.firstDown,
                outbound: up, inbound: down)
        } else { prices = nil }
        var fresh: ProgramPlacement?, minimum: Int?
        if let winner, let control = totals[baseline.rawValue], let cost = totals[winner.rawValue], cost < control {
            let threshold = elapsed / (control - cost)
            if threshold.isFinite && threshold < 4096 {
                fresh = placements[winner]
                minimum = max(3, Int(threshold) + 1)
            }
        }
        let phase = phased?.phase(steps: steps, preparation: elapsed)
        let trial = ProgramTrial(
            reference: baseline.rawValue, selected: fresh?.preference.rawValue, mediansMS: totals, rejected: issues,
            preparationAndChecksMS: elapsed, minimumUses: minimum, rounds: rounds,
            hasIntegerInputs: probe.hasIntegerInputs, dynamicOutputBytes: probe.dynamicOutputBytes,
            inferredIntegerInputs: probe.inferredIntegerInputs.isEmpty ? nil : probe.inferredIntegerInputs,
            phases: phase?.comparison)
        return ProgramStreamPlan(
            trial: trial, frames: frames, fresh: fresh, bridge: link, rates: prices,
            growth: ProgramGrowth(trace: frames), phase: phase)
    }
}
