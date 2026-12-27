extension TensorGraph {
    /// Compare only ordinary CPU and MPS placements with identical semantics.
    /// This screen never supplies observations to the production scheduler.
    static func shortlist(
        _ graph: Dataflow, routes: [Route], samples: [String: [Backend: [Double]]],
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
        let choices = routes.map { route in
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

        // Treat the timing budget as a target. If a candidate can catch
        // any finalist within the observed spread, time it in full too.
        // Cancel common stages first so their noise cannot mask a difference.
        let leaders = ranked.candidates.prefix(budget).map(\.index)
        var keep = Set(leaders.map { routes[$0].id })
        for item in ranked.candidates.dropFirst(budget) {
            let path = choices[item.index]
            for i in leaders {
                let rival = choices[i]
                var best = 0.0, worst = 0.0
                for node in graph.nodes where path[node.name] != rival[node.name] {
                    guard let left = path[node.name], let right = rival[node.name],
                        let lower = samples[node.name]?[left]?.min(),
                        let upper = samples[node.name]?[right]?.max()
                    else { return all }
                    best += lower
                    worst += upper
                }
                if best <= worst {
                    keep.insert(routes[item.index].id)
                    break
                }
            }
        }
        return keep
    }
}
