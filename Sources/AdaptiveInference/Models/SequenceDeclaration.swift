import Foundation

/// A model author can declare a feedback contract without distributing a
/// client-specific loader. This is data only. It never specifies a device,
/// an executable, a route preference or a state migration rule.
extension SequenceSession.Contract {
    /// Repeating the only mutable function needs no conjecture about
    /// separate entry order, output feedback, masks, positions or KV layout.
    /// The transport bound is independent of model-specific input validity.
    static func implicitNative(_ entries: [ProgramSummary.Entry]) -> Self? {
        let mutable = entries.filter { !$0.states.isEmpty }
        guard mutable.count == 1, let step = mutable.first,
            !step.name.isEmpty, !step.outputs.isEmpty,
            !entries.contains(where: { $0.name.hasPrefix(SequenceBindings.prefix) })
        else { return nil }
        return Self(
            prefill: step.name, decode: step.name,
            limit: SequenceBindings.maximumSteps, native: Set(step.states))
    }

    private struct Declaration: Decodable {
        let version, limit: Int
        let prefill, decode: String
        let links, promptLinks, retained: [String: String]?
        let zeroed: [String]?
        let stateShapes: [String: [Int]]?
    }

    static func parse(_ json: String, entries: [ProgramSummary.Entry]) throws -> Self {
        guard json.utf8.count <= 16_384 else { throw AdaptiveError("oversized sequence metadata") }
        let bytes = Data(json.utf8)
        let allowed: Set<String> = [
            "version", "limit", "prefill", "decode", "links", "promptLinks", "retained", "zeroed", "stateShapes",
        ]
        guard let fields = try JSONSerialization.jsonObject(with: bytes) as? [String: Any],
            Set(fields.keys).isSubset(of: allowed)
        else { throw AdaptiveError("unknown adaptive.sequence field") }
        let source = try JSONDecoder().decode(Declaration.self, from: bytes)
        guard source.version == 1, source.limit > 0, !source.prefill.isEmpty, !source.decode.isEmpty,
            let a = entries.first(where: { $0.name == source.prefill }),
            let b = entries.first(where: { $0.name == source.decode }),
            Set(a.states) == Set(b.states)
        else { throw AdaptiveError("invalid adaptive.sequence entries or state ownership") }
        let links = source.links ?? [:], retained = source.retained ?? [:]
        let native = Set(a.states), initial = source.zeroed ?? [], zeroed = Set(initial)
        let inputs = Set(links.keys).union(retained.keys)
        let promptLinks = source.promptLinks ?? [:]
        let initialLinks = links.merging(promptLinks) { _, first in first }
        let outputs = Set(initialLinks.values).union(retained.values)
        let shapes = source.stateShapes ?? [:]
        guard Set(shapes.keys).isSubset(of: inputs.union(native)) else {
            throw AdaptiveError("unknown stateShapes binding")
        }
        for shape in shapes.values { _ = try ProgramDimensions.unify([shape], with: shape) }
        guard !native.isEmpty || !inputs.isEmpty, zeroed.count == initial.count,
            Set(promptLinks.keys).isSubset(of: links.keys), Set(links.values).count == links.count,
            inputs.count == links.count + retained.count, outputs.count == inputs.count,
            inputs.isDisjoint(with: native), inputs.isSubset(of: b.inputs),
            outputs.isSubset(of: a.outputs), Set(links.values).isSubset(of: b.outputs),
            zeroed.isSubset(of: links.keys), zeroed.isSubset(of: a.inputs)
        else { throw AdaptiveError("invalid or shared adaptive.sequence ports") }
        return Self(
            prefill: a.name, decode: b.name, limit: source.limit, links: links,
            retained: retained, native: native, zeroed: zeroed, stateShapes: shapes, promptLinks: promptLinks)
    }
}

public extension Artifact {
    /// Prefer the author's contract. An invalid declaration is fatal even
    /// when a single stateful function could otherwise be repeated.
    func resolvedSequence() throws -> SequenceSession.Contract? {
        try declaredSequence() ?? SequenceSession.Contract.implicitNative(summary.entries)
    }

    /// Reads only the public summary and creator metadata. Shape and dtype
    /// checks are completed against the selected program before the first call.
    func declaredSequence() throws -> SequenceSession.Contract? {
        guard let json = try ProgramTopology.metadata("adaptive.sequence", at: url) else { return nil }
        return try SequenceSession.Contract.parse(json, entries: summary.entries)
    }
}
