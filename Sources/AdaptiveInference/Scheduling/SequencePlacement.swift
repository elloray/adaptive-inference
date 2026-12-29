import Foundation

extension EditableModel: ColdStartSource {
    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot {
        if request.phase == "forward" {
            return try await graph.coldSnapshot(request, scope: scope, resources: resources, cached: cached)
        }
        guard let streaming, streaming.accepts(request) else { throw AdmissionFailure.unavailable }
        if scope == .request {
            guard let limit = summary.maxCollectedRows,
                request.shape[0] + request.expectedSteps <= limit else { throw AdmissionFailure.unavailable }
        }
        return try await streaming.forecast(
            request, scope: scope, hardware: identity.hardware, resources: resources,
            baseline: baseline, forms: graphExecutions, cached: cached)
    }

    /// The qualification state is separate from all real sessions. A full
    /// host evaluation of a causal program supplies every expected row.
    func checkColdRoute(_ id: String, for request: RequestClass, resources: Resources) async throws {
        if request.phase == "forward" {
            return try await graph.checkColdRoute(id, for: request, resources: resources)
        }
        guard let streaming, streaming.accepts(request), request.phase == StreamCompiler.phase
        else { throw AdmissionFailure.unavailable }
        let prompt = request.shape[0], total = prompt + request.expectedSteps
        guard total <= 65_536,
            streaming.rowAnalysis.peakBytes <= min(128 << 20, resources.available / 3) / total
        else { throw AdmissionFailure.insufficientMemory }
        let full = RequestClass("forward", shape: [total, program.inputWidth])
        let reference = try await graph.bind(full, route: graph.baseline, resources: resources)
        let candidate = try await streaming.bind(
            request, route: id, capacity: total, resources: resources, interface: .session)
        for pass in 0..<2 {
            try Task.checkCancellation()
            let x = try program.probe(rows: total, pass: pass)
            let expected = try await reference.run(x).tensor
            var state = try candidate.makeState()
            for step in 0...request.expectedSteps {
                try Task.checkCancellation()
                let range = step == 0 ? 0..<prompt : (prompt + step - 1)..<(prompt + step)
                let actual = try await state.append(x.taking(range))
                guard try actual.worstRowError(to: expected.taking(range)) < 0.005 else {
                    throw AdaptiveError("generated streaming output disagrees with host at step \(step)")
                }
            }
        }
    }
}

public extension ModelHandle {
    /// Estimate a closed call. Only names and shapes enter the cost model.
    func estimatePlacement(
        for input: FunctionInput, expectedUses: Int = 1, resources: Resources = .current()
    ) async throws -> ColdStartEstimate {
        let snapshot: ColdSnapshot
        switch self {
        case .encoderDecoder(let engine):
            snapshot = try await engine.model.coldSnapshot(
                engine.model.classify(input), scope: .request, resources: resources, cached: nil)
        case .editable(let engine):
            snapshot = try await engine.model.coldSnapshot(
                engine.model.classify(input), scope: .request, resources: resources, cached: nil)
        case .graph(let engine):
            snapshot = try await engine.model.coldSnapshot(
                engine.model.classify(input), scope: .request, resources: resources, cached: nil)
        case .family(let engine):
            snapshot = try await engine.model.coldSnapshot(
                engine.model.classify(input), scope: .request, resources: resources, cached: nil)
        default: throw AdaptiveError("expected an editable graph or Core AI program")
        }
        return try snapshot.rank(resources: resources, uses: expectedUses)
    }

    /// Same capacity rules as GraphSession.prefill. An unknown horizon
    /// reports initial residency only and cannot authorize a switch.
    func estimateSequencePlacement(
        promptRows: Int, expectedSteps: Int? = nil, capacity: Int? = nil,
        expectedUses: Int = 1, resources: Resources = .current()
    ) async throws -> ColdStartEstimate {
        guard case .editable(let engine) = self, let compiler = engine.model.streaming else {
            throw AdaptiveError("expected a streamable graph")
        }
        let limit = capacity ?? compiler.maxRows, steps = expectedSteps ?? 0
        guard promptRows > 0, promptRows <= limit, limit <= compiler.maxRows,
            steps >= 0, steps <= limit - promptRows else { throw AdmissionFailure.unavailable }
        let open = expectedSteps == nil && promptRows < limit
        let request = RequestClass(
            open ? StreamCompiler.openPhase : StreamCompiler.phase,
            shape: [promptRows, compiler.program.inputWidth], expectedSteps: steps)
        let snapshot = try await engine.model.coldSnapshot(
            request, scope: .session(capacity: open ? capacity : promptRows + steps),
            resources: resources, cached: nil)
        return try snapshot.rank(resources: resources, uses: expectedUses)
    }

    /// The last prompt row produces the first token. Maximum is an upper
    /// bound on returned tokens, not the number of decode calls.
    func estimateGenerationPlacement(
        promptTokens: Int, maximum: Int, expectedUses: Int = 1, resources: Resources = .current()
    ) async throws -> ColdStartEstimate {
        try require(maximum > 0, "expected a positive generation limit")
        let request = RequestClass("generation", shape: [promptTokens], expectedSteps: maximum - 1)
        switch self {
        case .text(let engine):
            let snapshot = try await engine.model.coldSnapshot(
                request, scope: .request, resources: resources, cached: nil)
            return try snapshot.rank(resources: resources, uses: expectedUses)
        case .compactText(let engine):
            let snapshot = try await engine.model.coldSnapshot(
                request, scope: .request, resources: resources, cached: nil)
            return try snapshot.rank(resources: resources, uses: expectedUses)
        default:
            throw AdaptiveError("expected a text decoder")
        }
    }
}
