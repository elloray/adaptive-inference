extension Dataflow {
    /// Each menu lists actual implementations, in preference order. Indivisible
    /// storage and a named mutable state constrain the entire component, even
    /// when its users are separated by unrelated operations.
    public func placements(
        on implementations: [String: [Backend]], limit: Int = 32,
        shapes: [String: [Int]] = [:]
    ) throws -> [[String: Backend]] {
        try require((1...1024).contains(limit), "invalid placement limit")
        try require(Set(implementations.keys) == Set(self.shapes.keys), "incomplete backend menus")
        let analysis = try analyze(specializations: shapes)
        let indices = Dictionary(uniqueKeysWithValues: nodes.enumerated().map { ($1.name, $0) })
        var parent = Array(nodes.indices)
        func root(_ start: Int) -> Int {
            var i = start
            while parent[i] != i { i = parent[i] }
            var j = start
            while j != i {
                let next = parent[j]
                parent[j] = i
                j = next
            }
            return i
        }
        func join(_ a: Int, _ b: Int) {
            let x = root(a), y = root(b)
            parent[max(x, y)] = min(x, y)
        }
        var state = [String: Int]()
        for (i, node) in nodes.enumerated() {
            if let key = node.state {
                if let previous = state[key] { join(previous, i) }
                state[key] = i
            }
            for input in node.inputs {
                let source = indices[input]!
                if !nodes[source].mayTransfer { join(source, i) }
            }
        }

        let groups = Dictionary(grouping: nodes.indices, by: root)
        let keys = groups.keys.sorted()
        var menus = [Int: [Backend]]()
        var work = [Int: Int]()
        var devices = [Backend]()
        for key in keys {
            var menu = implementations[nodes[key].name]!
            for i in groups[key]! {
                let name = nodes[i].name
                let options = implementations[name]!
                try require(Set(options).count == options.count, "duplicate backend")
                menu.removeAll { !options.contains($0) }
                // Priority for exploration only. MACs never become timings.
                work[key] = max(work[key] ?? 0, analysis.multiplyAccumulates[name] ?? 0)
            }
            try require(!menu.isEmpty, "no common implementation for \(nodes[key].name)")
            menus[key] = menu
            for device in menu where !devices.contains(device) { devices.append(device) }
        }
        let free = keys.filter { menus[$0]!.count > 1 }
        var result = [[String: Backend]]()
        var seen = Set<[Backend]>()
        func propose(_ choose: (Int, [Backend]) -> Backend) {
            guard result.count < limit else { return }
            let selected = Dictionary(uniqueKeysWithValues: keys.map { ($0, choose($0, menus[$0]!)) })
            let vector = nodes.indices.map { selected[root($0)]! }
            if seen.insert(vector).inserted {
                result.append(Dictionary(uniqueKeysWithValues: zip(nodes.map(\.name), vector)))
            }
        }
        propose { _, menu in menu[0] }
        for device in devices {
            propose { _, menu in menu.contains(device) ? device : menu[0] }
        }
        if result.count == limit || free.isEmpty { return result }

        // Exhaust small products. For larger ones, explore graph neighborhoods
        // before filling spare slots with deterministic mixed-radix choices.
        var combinations = 1
        for key in free {
            if combinations > limit / menus[key]!.count {
                combinations = limit + 1
                break
            }
            combinations *= menus[key]!.count
        }
        if combinations > limit {
            var adjacent = [Int: Set<Int>]()
            for (i, node) in nodes.enumerated() {
                let dst = root(i)
                for input in node.inputs {
                    let src = root(indices[input]!)
                    adjacent[src, default: []].insert(dst)
                    adjacent[dst, default: []].insert(src)
                }
            }
            let priorities = free.sorted {
                work[$0] == work[$1] ? $0 < $1 : work[$0]! > work[$1]!
            }
            for pivot in priorities {
                if result.count == limit { break }
                let near = adjacent[pivot, default: []].union([pivot])
                let siblings = near.reduce(into: near) { $0.formUnion(adjacent[$1] ?? []) }
                for device in menus[pivot]!.dropFirst() {
                    for members in [Set([pivot]), near, siblings] {
                        for inside in [true, false] {
                            propose { key, menu in
                                members.contains(key) == inside && menu.contains(device) ? device : menu[0]
                            }
                        }
                    }
                }
            }
        }
        // At most 'limit' distinct vectors are needed, even for an enormous
        // product. Computing its full cardinality could overflow.
        for value in 0..<min(limit, combinations) where result.count < limit {
            var n = value
            propose { _, menu in
                let digit = n % menu.count
                n /= menu.count
                return menu[digit]
            }
        }
        return result
    }

    public struct Ranking: Sendable {
        /// Estimated break-even point against the cheapest feasible whole
        /// placement. Scores use the effective objective after power fallback.
        public struct Comparison: Sendable {
            public let score, wholeScore: Double
            /// Fraction of the whole score saved after all costs. Positive wins.
            public let improvement: Double
            public var coversTransfer: Bool { score <= wholeScore }
            /// Total transfer allowed after execution and amortized setup.
            /// A negative budget loses even with free transfers. EDP holds
            /// the other total fixed when solving for each limit separately.
            /// An unused or unrepresentable limit is nil.
            public let transferBudgetMS, transferBudgetMJ: Double?

            fileprivate init?(_ estimate: RouteEstimate, against whole: RouteEstimate, goal: Goal) {
                guard let score = goal.cost(estimate.ms, estimate.mj),
                    let reference = goal.cost(whole.ms, whole.mj)
                else { return nil }
                let gain = (reference - score) / reference
                guard gain.isFinite else { return nil }
                self.score = score
                wholeScore = reference
                improvement = gain
                let time: Double?, energy: Double?
                switch goal {
                case .performance:
                    time = reference
                    energy = nil
                case .energy:
                    time = nil
                    energy = reference
                case .balanced:
                    guard let totalMJ = estimate.mj else { return nil }
                    time = reference / totalMJ
                    energy = reference / estimate.ms
                }
                if let time, time.isFinite {
                    transferBudgetMS = time - (estimate.executionMS + estimate.amortizedLoadMS)
                } else {
                    transferBudgetMS = nil
                }
                if let energy, energy.isFinite, let work = estimate.executionMJ,
                    let setup = estimate.amortizedLoadMJ
                {
                    transferBudgetMJ = energy - (work + setup)
                } else {
                    transferBudgetMJ = nil
                }
            }
        }

        public struct Candidate: Sendable {
            public let index: Int
            public let estimate: RouteEstimate
            /// Different backend preferences across non-input nodes.
            public let isSplit: Bool
            /// Nil without a whole comparator or a representable gain.
            public let comparison: Comparison?
        }
        public let requested, objective: Goal
        /// Index in the supplied placements. Input transfers are charged
        /// even when every computation runs on the same backend.
        public let wholeIndex: Int?
        public let candidates: [Candidate]
        public let excluded: [Int: String]
    }

    /// Score already legal placements for one request class. A missing
    /// direction or failed transfer probe excludes that candidate only.
    /// Cancellation propagates. Zero incremental cost must be explicit, e.g.
    /// when the measured stage already includes host conversion and a fence.
    public func rank(
        _ placements: [[String: Backend]], costs: [String: [RouteEstimate.Stage]],
        goal: Goal, uses: Int = 1, resident: Set<String> = [],
        shapes: [String: [Int]] = [:], available: Int = .max,
        transfer: (Cut, Backend, Backend, Int) throws -> (ms: Double, mj: Double?, bytes: Int)?
    ) throws -> Ranking {
        try require(uses > 0 && available >= 0, "invalid screening budget")
        let analysis = try analyze(specializations: shapes)
        var table = [String: [Backend: RouteEstimate.Stage]]()
        for (name, stages) in costs {
            try require(self.shapes[name] != nil, "unknown timing source")
            for stage in stages {
                try require(table[name]?[stage.device] == nil, "duplicate stage measurement")
                table[name, default: [:]][stage.device] = stage
            }
        }
        let operations = nodes.compactMap { node -> String? in
            if case .input = node.operation { return nil }
            return node.name
        }
        typealias Feasible = (index: Int, estimate: RouteEstimate, isSplit: Bool)
        var ranked = [Feasible](), excluded = [Int: String]()
        for (index, placement) in placements.enumerated() {
            try Task.checkCancellation()
            do {
                var stages = [String: RouteEstimate.Stage]()
                for (name, device) in placement {
                    guard let cost = table[name]?[device] else { throw AdaptiveError("missing stage cost") }
                    stages[name] = cost
                }
                let estimate = try RouteEstimate(
                    graph: self, analysis: analysis, stages: stages, uses: uses, resident: resident
                ) { cut in
                    guard let move = try transfer(
                        cut, placement[cut.source]!, placement[cut.destination]!, analysis.bytes[cut.source]!)
                    else { throw AdaptiveError("unavailable boundary") }
                    return move
                }
                try require(estimate.ms > 0, "missing execution cost")
                try require(estimate.peakBytes <= available, "insufficient working memory")
                let devices = Set(operations.compactMap { placement[$0] })
                ranked.append((index, estimate, devices.count > 1))
            } catch is CancellationError {
                throw CancellationError()
            } catch let failure as AdaptiveError {
                excluded[index] = failure.description
            } catch {
                try Task.checkCancellation()
                excluded[index] = "transfer measurement unavailable"
            }
        }
        let covered = !ranked.isEmpty && ranked.allSatisfy {
            goal.cost($0.estimate.ms, $0.estimate.mj) != nil
        }
        let objective: Goal = covered ? goal : .performance
        func value(_ item: Feasible) -> Double {
            objective.cost(item.estimate.ms, item.estimate.mj)!
        }
        ranked.sort { value($0) == value($1) ? $0.index < $1.index : value($0) < value($1) }
        let whole = operations.isEmpty ? nil : ranked.first { !$0.isSplit }
        let candidates = ranked.map { item in
            Ranking.Candidate(
                index: item.index, estimate: item.estimate, isSplit: item.isSplit,
                comparison: whole.flatMap {
                    Ranking.Comparison(item.estimate, against: $0.estimate, goal: objective)
                })
        }
        return Ranking(
            requested: goal, objective: objective, wholeIndex: whole?.index,
            candidates: candidates, excluded: excluded)
    }
}
