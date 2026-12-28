import Foundation

/// A route is a *joint* choice. A candidate never composes independently
/// calibrated medians from different requests, machines or power states.
struct StagePair: Sendable {
    let encoder, decoder: String
    let storage: GraphStateSchema.Storage
    let attention: Backend?
    let route: Route
    let execution: GraphExecution

    static func menu(
        encoder: TensorGraph, decoder: StreamCompiler, connection: EncoderDecoder.Connection
    ) -> [Self] {
        let options = decoder.stagePlacements
        return encoder.encoderRoutes.flatMap { first in
            options.compactMap { placement -> Self? in
                let second = placement.route
                let state: Backend = placement.storage == .privateMetal ? .metal : .accelerate
                let attention = connection.geometry.map { _ in state }
                if let geometry = connection.geometry, state == .metal && geometry.width > 256 { return nil }
                let id = first.id == encoder.baseline && second.id == "host"
                    ? "host" : "encode/" + first.id + "/decode/" + second.id
                func stages(_ items: [Route.Stage], _ role: String) -> [Route.Stage] {
                    items.dropFirst().map {
                        .init(role + "/" + $0.name, on: $0.backend, variant: $0.variant,
                              parallelBackend: $0.parallelBackend)
                    }
                }
                var steps = stages(first.stages, "encoder")
                if let attention { steps.append(.init("memory", on: attention, variant: "cross-attention")) }
                steps += stages(second.stages, "decoder")
                if let later = second.decodeStages { steps += stages(later, "continuation") }
                let devices = Set(steps.flatMap(\.backends))
                let route = Route(id, stages: steps, additionalBytes: first.additionalBytes + second.additionalBytes)
                return Self(
                    encoder: first.id, decoder: second.id, storage: placement.storage, attention: attention,
                    route: route, execution: devices.count == 1 ? .whole : .mixed)
            }
        }
    }
}

extension StreamCompiler {
    /// Keep a CPU control, Metal state with shared parameters or generated
    /// regions, prompt-only offload and dense ANE regions with both state
    /// owners. A parallel expert experiment needs its own paired controls.
    var stagePlacements: [Placement] {
        var result = [Placement]()
        if let cpu = placements["host"] { result.append(cpu) }
        let candidates = placements.values.filter { $0.route.pairedControl == nil && $0.route.id != "host" }
            .sorted { $0.route.id < $1.route.id }
        func add(_ accepts: (Placement) -> Bool) {
            if let p = candidates.first(where: accepts), !result.contains(where: { $0.route.id == p.route.id }) {
                result.append(p)
            }
        }
        let ane: (Placement) -> Bool = { $0.path.blocks.contains { $0.target.backend == .coreMLNeuralEngine } }
        add { $0.experts != nil }
        add { $0.storage == .privateMetal && $0.residentRows && $0.path.blocks.isEmpty && $0.experts == nil }
        add {
            $0.storage == .privateMetal && $0.experts == nil && !$0.residentRows && !ane($0)
                && (!$0.path.blocks.isEmpty || $0.route.stages.dropFirst().allSatisfy { $0.backend == .metal })
        }
        add { $0.promptOnlyRegions && $0.residentRows && !ane($0) }
        if !result.contains(where: { $0.storage == .privateMetal }) {
            add { $0.storage == .privateMetal && !ane($0) }
            add { $0.promptOnlyRegions && $0.storage == .pagedCPU && !ane($0) }
        }
        for owner in [GraphStateSchema.Storage.pagedCPU, .privateMetal] {
            let paths = candidates.filter { ane($0) && $0.storage == owner }
            // Prefer a fused projection and matching channel layout when
            // offered. Every resulting pair still needs qualification.
            let fuse = paths.contains { $0.path.blocks.contains { $0.target.fused } }
            let direct = paths.contains { !$0.layout.isEmpty && $0.path.blocks.contains { $0.target.fused == fuse } }
            for prompt in [false, true] {
                add {
                    $0.storage == owner && $0.promptOnlyRegions == prompt && ane($0)
                        && $0.path.blocks.contains { $0.target.fused == fuse } && $0.layout.isEmpty != direct
                }
            }
        }
        return result
    }
}
