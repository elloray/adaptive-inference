/// A property of the registered implementation, not a hardware counter.
public enum GraphExecution: String, Codable, Sendable {
    /// One intact function or an editable graph using one compute backend.
    case whole
    /// Several separately invoked functions with one backend preference.
    case staged
    /// Several compute backends or different Core AI preferences.
    case mixed

    static func functions(_ routes: [Route]) -> [String: Self] {
        Dictionary(uniqueKeysWithValues: routes.map { route -> (String, Self) in
            if route.stages.count == 1 && route.decodeStages == nil && route.stages[0].parallelBackend == nil {
                return (route.id, .whole)
            }
            let units = Set((route.stages + (route.decodeStages ?? [])).flatMap(\.backends))
            return (route.id, units.count == 1 ? .staged : .mixed)
        })
    }
}

/// Evidence for a partition at a specific request class, objective and
/// residency. Scores are medians of ms, mJ, or paired ms × mJ per request.
public struct GraphDecision: Codable, Sendable {
    public struct Comparison: Codable, Sendable {
        /// The first failed control on rejection, otherwise the lowest-cost
        /// control. The baseline can fail a paired test even if another passes.
        public let reference, candidate: String
        public let referenceCost, candidateCost: Double
        /// Fractional savings in matched rounds. Positive means lower cost.
        public let medianSaving, medianAbsoluteDeviation: Double
        public let wins, rounds: Int
        /// Passed against every required control, including the baseline.
        public let accepted: Bool

        fileprivate init(_ candidate: Series, over reference: Series, gain: Series.PairedGain) {
            self.reference = reference.name
            self.candidate = candidate.name
            referenceCost = reference.score
            candidateCost = candidate.score
            medianSaving = gain.middle
            medianAbsoluteDeviation = gain.deviation
            wins = gain.wins
            rounds = gain.rounds
            accepted = gain.passes
        }

        static func evaluate(_ candidate: Series, against controls: [Series]) -> Self? {
            var primary: Self?
            for control in controls {
                guard let gain = candidate.pairedGain(over: control) else { return nil }
                let comparison = Self(candidate, over: control, gain: gain)
                if !comparison.accepted { return comparison }
                if primary == nil { primary = comparison }
            }
            return primary
        }
    }

    /// An absent comparison means the corresponding control was
    /// unavailable in the effective objective for this request.
    public struct ParallelControl: Codable, Sendable {
        public let unsplit: String
        public let comparison, reference: Comparison?
        public var accepted: Bool { comparison?.accepted == true && reference?.accepted == true }
    }
    public internal(set) var parallelControls: [String: ParallelControl]?
    /// The actual dispatch may retain another qualified placement or run a trial.
    public let selected: GraphExecution
    /// Lowest matched cost among feasible intact implementations, if any.
    public let whole: String?
    /// Cheapest passing contender per group, or its cheapest rejected one.
    public let staged, mixed: Comparison?
}

/// Compare complete matched requests. Cost already includes host binding,
/// synchronization and intermediate copies. Do not add a per-cut tariff.
/// The cache is valid only for the same scoring objective, candidate order
/// and warm costs. Cold loads are evaluated again on each reuse estimate.
struct GraphScreen: Sendable {
    let names: [String]
    let preferred: String
    let excluded: Set<String>
    let whole: String?
    let staged, mixed: GraphDecision.Comparison?

    init?(options: [Series], executions: [String: GraphExecution], baseline: String) {
        guard !options.isEmpty else { return nil }
        names = options.map(\.name)
        let intact = options.filter { executions[$0.name] == .whole }
        let base = intact.first { $0.name == baseline }
        let anchor: Series?
        if let base {
            anchor = intact.reduce(base) { best, item in
                item.score < best.score && item.improvement(over: base) != nil ? item : best
            }
        } else {
            anchor = intact.min { $0.score < $1.score }
        }
        // The cheapest intact graph may itself be within noise of the
        // baseline. A mixed path must still clear it. Otherwise two small
        // improvements can look like one large win against the baseline.
        let cheapest = intact.min { $0.score < $1.score }
        whole = cheapest?.name

        var denied = Set<String>()
        // A small joint win can qualify an intact replacement. Adding
        // partition boundaries requires a win in the actual objective.
        func screen(_ kind: GraphExecution, controls: [Series]) -> (Series?, GraphDecision.Comparison?) {
            let group = options.filter { executions[$0.name] == kind }
            guard !controls.isEmpty else {
                // Admission can remove every intact implementation. Keep the
                // measured alternatives usable without claiming a speedup.
                return (group.min { $0.score < $1.score }, nil)
            }
            var winner: Series?
            var evidence: GraphDecision.Comparison?
            for candidate in group {
                let check = GraphDecision.Comparison.evaluate(candidate, against: controls)
                if check?.accepted == true {
                    if let winner, candidate.score >= winner.score { continue }
                    winner = candidate
                } else {
                    denied.insert(candidate.name)
                    if winner != nil || candidate.score >= (evidence?.candidateCost ?? .infinity) { continue }
                }
                evidence = check
            }
            return (winner, evidence)
        }

        var references = [Series]()
        for item in [cheapest, anchor, base].compactMap({ $0 }) {
            if !references.contains(where: { $0.name == item.name }) { references.append(item) }
        }
        let (single, stagedEvidence) = screen(.staged, controls: references)
        staged = stagedEvidence
        if let single { references.insert(single, at: 0) }
        // Also compare against the cheapest single preference even when
        // its own improvement is too small to replace the intact baseline.
        if let other = options.filter({ executions[$0.name] == .staged }).min(by: { $0.score < $1.score }),
            other.score < (references.first?.score ?? .infinity)
        {
            references.insert(other, at: 0)
        }
        let (split, mixedEvidence) = screen(.mixed, controls: references)
        mixed = mixedEvidence
        guard let best = split ?? single ?? anchor else { return nil }
        preferred = best.name
        excluded = denied
    }

    func receipt(for selected: GraphExecution) -> GraphDecision {
        GraphDecision(selected: selected, whole: whole, staged: staged, mixed: mixed)
    }
}
