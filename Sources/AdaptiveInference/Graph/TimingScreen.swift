extension TensorGraph {
    /// Compare only ordinary CPU and MPS placements with identical semantics.
    /// This screen never supplies observations to the production scheduler.
    static func shortlist(
        _ graph: Dataflow, routes: [Route], controls: [Route] = [],
        samples: [String: [Backend: [Double]]],
        shape: [Int], budget: Int
    ) throws -> Set<String> {
        let all = Set(routes.map(\.id))
        guard budget > 0, routes.count > budget else { return all }
        var costs: [String: [RouteEstimate.Stage]] = ["input": [.init(device: .accelerate, ms: 0)]]
        for (name, readings) in samples {
            for (device, times) in readings {
                guard times.count >= 3, times.allSatisfy({ $0.isFinite && $0 > 0 }) else { return all }
                costs[name, default: []].append(.init(device: device, ms: median(times)))
            }
        }
        let choices = (routes + controls).map { route in
            Dictionary(uniqueKeysWithValues: route.stages.map { ($0.name, $0.backend) })
        }
        let ranked = try graph.rank(
            choices, costs: costs, goal: .performance, shapes: ["input": shape]
        ) { _, _, _, _ in
            // Each projection starts and ends with a host Matrix. MPS
            // packing, waiting and copying back are already timed.
            (0, nil, 0)
        }
        guard ranked.excluded.isEmpty else { return all }

        // A strict separation of the observed ranges is required to
        // defer a route. Cancel common operations, including their noise.
        func canCatch(_ index: Int, _ other: Int) -> Bool {
            let path = choices[index], rival = choices[other]
            var best = 0.0, worst = 0.0
            for node in graph.nodes where path[node.name] != rival[node.name] {
                guard let left = path[node.name], let right = rival[node.name],
                    let lower = samples[node.name]?[left]?.min(),
                    let upper = samples[node.name]?[right]?.max()
                else { return true }
                best += lower
                worst += upper
            }
            return best <= worst
        }

        // Preserve the most promising split as an end-to-end control even
        // when the additive model predicts no gain. Never time the anchors
        // against the split budget. They are always retained by the caller.
        let partial = ranked.candidates.filter { $0.index < routes.count }
        var leaders = [Int]()
        var keep = Set<String>()
        for item in partial {
            if !leaders.isEmpty, let whole = ranked.wholeIndex,
                let comparison = item.comparison, !comparison.coversTransfer,
                !canCatch(item.index, whole)
            { continue }
            if leaders.count < budget {
                leaders.append(item.index)
            } else if !leaders.contains(where: { canCatch(item.index, $0) }) {
                continue
            }
            keep.insert(routes[item.index].id)
        }
        return keep
    }
}
