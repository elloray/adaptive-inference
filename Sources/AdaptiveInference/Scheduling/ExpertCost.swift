import Foundation

extension ColdCosts.Bill {
    /// Compare serial work with a partially overlapped critical path.
    /// This determines whether to pay for a comparison. Only paired
    /// observations can authorize actual placement on the parallel path.
    mutating func charge(
        _ layer: ExpertPlan.Layer, rows: Int, cpu: Double, runs: Int = 1, includeSetup: Bool = true
    ) {
        let g = layer.geometry
        let definition = layer.definition
        let n = Double(rows)
        let slots = n * Double(definition.topK)
        let input = rows * g.input * 4
        let output = rows * g.output * 4
        let logits = n * Double(g.routingMACs)
        let selection = slots * Double(definition.routed.count)
        let sparse = n * Double(g.sparseMACs)
        let distinctWeights = min(sparse, Double(g.packedElements - g.routingMACs))
        let inputs = Double(input) / 4
        let outputs = Double(output) / 4
        let hidden = slots * Double(g.maxHidden)
        let reads = inputs + Double(g.routingMACs) + distinctWeights + 2 * hidden + outputs
        let routed = max(reads / 2, (logits + sparse) / (cpu * 4)) + selection
        let split = layer.split
        var dense = 0.0, join = 0.0
        submissions += runs
        overhead += Double(runs) * 262_144
        if let block = layer.shared {
            let parameters = Double(g.sharedMACs)
            dense = max((inputs + parameters + outputs) / 2, n * parameters / (cpu * (split ? 5 : 4)))
            join = 3 * outputs / 2
            submissions += runs
            if includeSetup {
                preparation.append((block.id, (split ? 64.0 : 16.0) * 1_048_576 + Double(block.weightBytes)))
            }
            overhead += Double(runs) * (split ? 524_288 : 262_144)
        }
        if split {
            ane = true
            // Fan-out and join require fences even with shared backings.
            // Unlike the all-GPU control, the join needs a separate command.
            submissions += runs
            switches += 2 * runs
            overhead += Double(runs) * 262_144
            directHandoff += output * runs
            if rows > 1 {
                if g.input > 1 { strided += Double(runs) * Double(input) * Double(definition.topK + 1) }
                if g.output > 1 { strided += Double(runs) * Double(output) }
            }
        }
        // The two branches share bandwidth. Charge some of the shorter
        // branch even before the higher uncertainty premium on ANE work.
        let work = split ? max(dense, routed) + 0.25 * min(dense, routed) : dense + routed
        device += Double(runs) * (work + join)
        var detail = experts ?? ColdStartEstimate.ExpertCost()
        detail.layers += runs
        detail.parallelLayers += split ? runs : 0
        detail.sharedInputBytes += split ? input * runs : 0
        detail.joinBytes += layer.shared == nil ? 0 : output * runs
        detail.routedWork += Double(runs) * routed
        detail.sharedWork += Double(runs) * dense
        detail.combinedWork += Double(runs) * work
        detail.joinWork += Double(runs) * join
        experts = detail
    }
}
