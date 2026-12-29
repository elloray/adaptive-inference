import CoreAI

extension CoreWorkload {
    /// An explicitly composed whole function is authoritative. Otherwise
    /// never pick the first function in an unordered asset, or choose by a
    /// name such as "main" or "predict" that has no Core AI semantics.
    func singleCall(_ tensors: [String: NDArray]) throws -> FunctionInput {
        if let composedEntry { return FunctionInput(composedEntry, tensors) }
        var matches = summary.entries.filter { Set($0.inputs) == Set(tensors.keys) }
        if matches.count > 1 {
            let program = try stateOwner()
            matches = matches.filter { (try? program.validateInputs($0.name, inputs: tensors)) != nil }
        }
        guard matches.count == 1, let match = matches.first else {
            throw AdaptiveError("specify a Core AI function for ambiguous or unmatched inputs")
        }
        if match.states.isEmpty { return FunctionInput(match.name, tensors) }
        guard let contract = sequenceContract, contract.prefill == match.name,
            contract.links.isEmpty, contract.retained.isEmpty else {
            throw AdaptiveError("use a stateful stream or a declared recurrent request")
        }
        return .recurrent(prefill: tensors, decode: [])
    }
}

public extension ModelHandle {
    /// Run one complete tensor request using only its public input names.
    /// No state from an earlier request is reused. Explicit FunctionInput
    /// remains available for multi-function assets and calibration fixtures.
    func call(_ inputs: [String: NDArray], goal: Goal? = nil) async throws -> Inference<[String: NDArray]> {
        switch self {
        case .encoderDecoder(let engine):
            return try await engine.run(FunctionInput(EncoderDecoder.entry, inputs), goal: goal)
        case .editable(let engine):
            let model = engine.model
            let limit = max(model.summary.maxCollectedRows ?? 0, model.summary.maxRows)
            let rows = try model.program.checkedRows(inputs, limit: limit)
            if rows > model.summary.maxRows {
                return try await engine.run(.sequence(prompt: inputs), goal: goal)
            }
            return try await engine.run(FunctionInput(model.summary.entry, inputs), goal: goal)
        case .coreML(let engine):
            return try await engine.run(FunctionInput(engine.model.interface.entry, inputs), goal: goal)
        case .family(let engine):
            return try await engine.run(FunctionInput(engine.model.entry, inputs), goal: goal)
        case .graph(let engine):
            let input = try engine.model.singleCall(inputs)
            let result = try await engine.run(input, goal: goal)
            guard result.receipt.request.phase == SequenceBindings.phase else { return result }
            var output = [String: NDArray]()
            let prefix = "prefill/"
            for (name, value) in result.output {
                try require(name.hasPrefix(prefix), "unexpected single-call sequence output")
                output[String(name.dropFirst(prefix.count))] = value
            }
            return Inference(output: output, receipt: result.receipt)
        case .speech, .text, .compactText:
            throw AdaptiveError("expected a tensor model")
        }
    }

    /// The caller needs only the public tensor names. Backend-specific
    /// entry points expose additional controls for an explicit contract,
    /// position limit, or known continuation length.
    func stream() throws -> TensorStream { try TensorStream(self) }
}

/// The underlying session serializes mutations. Copying this handle refers
/// to the same history. Call model.stream() again for an independent stream.
public struct TensorStream: Sendable {
    private enum Owner: Sendable {
        case editable(GraphSession, output: String)
        case pair(EncoderDecoderSession, output: String)
        case program(SequenceSession)
        case native(NativeTensorStream)
        case coreML(CoreMLSession)
    }
    private let owner: Owner

    fileprivate init(_ model: ModelHandle) throws {
        switch model {
        case .encoderDecoder(let engine):
            owner = .pair(engine.session(), output: engine.model.decoder.summary.output)
        case .editable(let engine):
            owner = .editable(try engine.session(), output: engine.model.summary.output)
        case .graph(let engine):
            if let contract = model.sequenceContract, engine.model.declared?.binding == nil {
                owner = .program(try model.sequenceSession(contract))
            } else {
                owner = .native(try NativeTensorStream(engine))
            }
        case .coreML: owner = .coreML(try model.coreMLSession())
        default: throw AdaptiveError("model has no automatic tensor stream")
        }
    }

    /// Editable graph sessions report measured decisions and logical
    /// residency. Core AI sessions report preference changes in programStatus.
    public var graphStatus: GraphSession.Status? {
        get async {
            switch owner {
            case .editable(let stream, _): return await stream.status
            case .pair(let session, _): return await session.status
            default: return nil
            }
        }
    }

    /// Decisions for automatically managed Core AI sessions. Fixed programs,
    /// installed plans and disabled learning do not enter the cold policy.
    public var programStatus: ProgramSessionStatus? {
        get async {
            switch owner {
            case .program(let stream): return await stream.status
            case .native(let stream): return await stream.status
            default: return nil
            }
        }
    }

    /// Resolved output-backed slots only. Native buffers and editable
    /// pages expose their costs separately and never escape as arrays.
    public var dynamicStateShapes: [String: [Int]] {
        switch owner {
        case .program(let stream): return stream.dynamicStateShapes
        case .native(let stream): return stream.dynamicStateShapes
        default: return [:]
        }
    }

    /// Core AI reports the current owner's live state reservation. Multi-entry
    /// streams resolved from inputs have no state estimate until prefill.
    public var stateCost: ColdStartEstimate.StateCost? {
        get async {
            switch owner {
            case .program(let stream): return stream.stateCost
            case .native(let stream): return stream.stateCost
            case .pair(let stream, _): return await stream.stateCost
            case .editable(let stream, _):
                guard let status = await stream.status else { return nil }
                if status.migrations == 0, let forecast = status.decision.coldStart {
                    let owner = status.decision.route == forecast.reference.route
                        ? forecast.reference : forecast.recommendation
                    if owner.route == status.decision.route, owner.state?.capacity == status.capacity {
                        return owner.state
                    }
                }
                guard let shape = try? stream.schema.footprint(capacity: status.capacity, storage: status.storage)
                else { return nil }
                return .init(
                    owner: status.storage == .privateMetal ? .metal : .accelerate,
                    capacity: status.capacity, stateBytes: status.reservedBytes, kvBytes: shape.kv,
                    kvReadBytes: nil, kvWriteBytes: nil, nativeBytes: nil, feedbackBytes: nil,
                    retainedBytes: nil, decodeSteps: status.position - status.request.shape[0])
            case .coreML: return nil
            }
        }
    }

    public var preference: Preference? {
        switch owner {
        case .editable, .pair: return nil
        case .program(let stream): return stream.preference
        case .native(let stream): return stream.preference
        case .coreML(let stream): return stream.preference
        }
    }

    public func prefill(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        switch owner {
        case .editable(let stream, let name): return [name: try await stream.prefill(inputs)]
        case .pair(let stream, let name):
            return [name: try await stream.prefill(FunctionInput(EncoderDecoder.entry, inputs))]
        case .program(let stream): return try await stream.prefill(inputs)
        case .native(let stream): return try await stream.submit(inputs, replacing: true)
        case .coreML(let stream): return try await stream.prefill(inputs)
        }
    }

    public func decode(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        switch owner {
        case .editable(let stream, let name): return [name: try await stream.decode(inputs)]
        case .pair(let stream, let name):
            try require(inputs.count == 1, "expected one continuation row")
            return [name: try await stream.decode(inputs.tensor("continuation"))]
        case .program(let stream): return try await stream.decode(inputs)
        case .native(let stream): return try await stream.submit(inputs, replacing: false)
        case .coreML(let stream): return try await stream.decode(inputs)
        }
    }

    public func reset() async throws {
        switch owner {
        case .editable(let stream, _): try await stream.reset()
        case .pair(let stream, _): try await stream.reset()
        case .program(let stream): try await stream.reset()
        case .native(let stream): try await stream.reset()
        case .coreML(let stream): try await stream.reset()
        }
    }
}
