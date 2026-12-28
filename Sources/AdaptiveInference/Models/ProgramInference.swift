import CoreAI

/// A description of the public evidence used by a loaded .aimodel. This
/// carries no inputs, weight data, configuration strings or runtime samples.
public struct ProgramInference: Sendable, Encodable {
    public enum SequenceSource: String, Sendable, Encodable {
        case declaration, repeatedNative, pairedNative, feedback, unavailable
    }

    public enum LinkSource: String, Sendable, Encodable {
        case sharedName, pairedNames, uniqueSignature
    }

    public enum ShapeSource: String, Sendable, Encodable {
        case declaration, endpoints, siblingFunctions, pairedBuffer, modelMetadata, combined
    }

    public enum Issue: String, Error, Sendable, Encodable {
        case incompleteInterface, unknownPhases, ambiguousPhases, ambiguousFeedback
        case incompatibleFeedback, incompatibleState, unavailablePlacement, missingInitialShape
        case conflictingVocabulary, unboundVocabulary, needsPromptShape
    }

    public internal(set) var source: SequenceSource = .unavailable
    /// Keyed by the decode input. Includes carried and retained ports.
    public internal(set) var links = [String: LinkSource]()
    public internal(set) var stateShapes = [String: [Int]]()
    public internal(set) var shapeSources = [String: ShapeSource]()
    /// Public prefill axes needed before a native state can be allocated.
    public internal(set) var stateInputAxes = [String: [Int]]()
    /// If phase ordering is unknown, raw starts are still independently usable.
    public internal(set) var nativeStarts = [String: [String: [Int]]]()
    public internal(set) var unresolvedStarts = [String]()
    public internal(set) var vocabularySize: Int?
    /// Domain evidence by function and public token input. Manual probe
    /// rules still have priority on every invocation.
    public internal(set) var tokenInputs = [String: [String: ProgramIntegerInput]]()
    public internal(set) var issues = [Issue]()
}

extension ProgramInference {
    /// A declaration is authoritative even when specialization is partial.
    /// Automatic relationships require the complete reference interface.
    static func resolve(
        asset: Artifact, topology: ProgramTopology, reference: Program?
    ) -> (contract: SequenceSession.Contract?, report: Self, binding: ProgramPromptBinding?) {
        var report = Self()
        let entries = asset.summary.entries
        var contract = topology.sequence
        if contract != nil { report.source = .declaration }
        else if let single = SequenceSession.Contract.implicitNative(entries) {
            contract = single
            report.source = .repeatedNative
        }
        let facts = asset.facts
        if facts.vocabularyConflict { report.issues.append(.conflictingVocabulary) }
        else { report.vocabularySize = facts.vocabulary }
        guard let program = reference, let interface = program.interface, interface.matches(entries) else {
            report.issues.append(.incompleteInterface)
            return (contract, report, nil)
        }
        if report.vocabularySize != nil {
            report.tokenInputs = interface.tokenDomains(facts: facts, operations: asset.summary.operations)
            if report.tokenInputs.isEmpty { report.issues.append(.unboundVocabulary) }
        }

        // Composition is a stateless graph contract. Do not repurpose its
        // internal boundaries as feedback merely because a port is repeated.
        if contract == nil, topology.entry == nil {
            do {
                let proposal = try ProgramFeedback.infer(interface)
                contract = proposal.contract
                report.links = proposal.sources
                report.source = proposal.sources.isEmpty ? .pairedNative : .feedback
            } catch {
                let issue = error as? Issue ?? .incompatibleFeedback
                if entries.count > 1 || issue != .unknownPhases { report.issues.append(issue) }
            }
        }
        guard let proposed = contract else {
            report.describeStarts(program, entries)
            return (nil, report, nil)
        }
        do {
            let placement = try ProgramPlacement(owner: program, contract: proposed)
            report.stateShapes = placement.native.mapValues(\.shape)
            report.shapeSources = placement.binding.sources
            // Freeze concrete dynamic native slots for every subsequent
            // preference, transfer and history key. Growing links stay free.
            var pins = proposed.stateShapes
            for (key, shape) in report.stateShapes {
                let dynamic = [proposed.prefill, proposed.decode].contains { entry in
                    interface.functions[entry]?.states[key]?.shape.contains(where: { $0 < 0 }) == true
                }
                if dynamic { pins[key] = shape }
            }
            return (proposed.pinning(pins), report, nil)
        } catch {
            if (error as? Issue) == .missingInitialShape,
                let binding = ProgramPromptBinding(proposed, in: interface, facts: facts) {
                report.stateInputAxes = binding.axes
                report.issues.append(.needsPromptShape)
                return (proposed, report, binding)
            }
            report.issues.append(error as? Issue ?? .unavailablePlacement)
            if report.source == .declaration || report.source == .repeatedNative {
                return (proposed, report, nil)
            }
            report.source = .unavailable
            report.links = [:]
            report.describeStarts(program, entries)
            return (nil, report, nil)
        }
    }

    private mutating func describeStarts(_ program: Program, _ entries: [ProgramSummary.Entry]) {
        for entry in entries where !entry.states.isEmpty {
            let raw = SequenceSession.Contract(
                prefill: entry.name, decode: entry.name, limit: 1, native: Set(entry.states))
            if let placement = try? ProgramPlacement(owner: program, contract: raw) {
                nativeStarts[entry.name] = placement.native.mapValues(\.shape)
            } else {
                unresolvedStarts.append(entry.name)
            }
        }
        unresolvedStarts.sort()
    }
}

extension SequenceSession.Contract {
    func pinning(_ shapes: [String: [Int]]) -> Self {
        Self(
            prefill: prefill, decode: decode, limit: limit, links: links, retained: retained, native: native,
            zeroed: zeroed, stateShapes: shapes, promptLinks: promptLinks)
    }
}

public extension ModelHandle {
    var programInference: ProgramInference? {
        guard case .graph(let engine) = self else { return nil }
        return engine.model.programInference
    }
}
