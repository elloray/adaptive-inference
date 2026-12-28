import Foundation

/// A structural estimate in relative work units. Decoder state and
/// encoder memory have independent lifetimes and read patterns.
public struct EncoderDecoderCost: Codable, Sendable {
    public let encoder, decoder: String
    public let producer: Backend
    /// Prefix rows enter the decoder once and have no persistent bank.
    public let memoryOwner: Backend?
    public let sourceRows, prefillRows, sourceBytes, retainedBytes: Int
    public let encoderWork, connectionWork, decoderWork: Double
    /// K/V bytes read across all query heads, including grouped reuse.
    public let memoryReadBytes: Double
}

struct StageOrigin: Sendable {
    let view: ColdViews.View
    let backend: Backend
    static let host = Self(view: .host, backend: .accelerate)
    static let metal = Self(view: .rows, backend: .metal)
}

private struct ConnectionCost {
    var prompt = StageOrigin.host, decode = StageOrigin.host
    var memoryReadBytes = 0.0
    var bill: ColdCosts.Bill

    init(
        _ model: EncoderDecoder, shape: EncoderDecoder.Shape, pair: StagePair, source: StageOrigin,
        payload: Int, hardware: HardwareProfile
    ) {
        bill = ColdCosts.Bill(route: pair.route.id, execution: pair.execution)
        let rows = shape.source, count = shape.sequence.shape[0]
        let oneTile = count <= model.stream.chunkRows
        var views = ColdViews()
        views.store("input", source.view, backend: source.backend)
        switch model.connection {
        case .prefix:
            if oneTile && shape.prompt == 0 {
                // Stream pricing observes the actual first reader(s).
                prompt = source
                return
            }
            views.access("input", as: .host, bytes: payload, rows: rows)
            if source.backend != .accelerate { bill.switches += 1 }
            if shape.prompt > 0 { bill.host += 2 * Double(count * model.decoder.program.inputWidth) }
        case .crossAttention(let g, let residual):
            let onGPU = pair.attention == .metal
            let consumer: Backend = onGPU ? .metal : .accelerate
            let view: ColdViews.View = onGPU ? (source.view == .host ? .rows : source.view) : .host
            views.access("input", as: view, bytes: payload, rows: rows, backend: consumer)
            if source.backend != consumer { bill.switches += 1 }
            let steps = shape.sequence.expectedSteps
            let queries = Double(shape.capacity)
            let pairs = Double(rows) * queries
            let arithmetic = pairs * Double(2 * g.queryWidth + 4 * g.heads)
            let lanes = Double(max(4, min(hardware.cores, 16) * 2))
            let inputs = shape.capacity * g.queryWidth * 4
            memoryReadBytes = pairs * Double(g.queryWidth) * 8
            let traffic = memoryReadBytes / 4 + Double(inputs) / 4 * (residual ? 3 : 2)
            if onGPU {
                bill.metal = true
                bill.largest = max(payload, count * g.queryWidth * 4)
                bill.preparation.append((MetalCrossAttention.component, 16 * 1_048_576))
                bill.device += max(arithmetic / (lanes * 4), traffic / 2)
                if view == .channels && rows > 1 { bill.strided += memoryReadBytes }
                // One source crossing, one query upload per invocation.
                // The read kernel fences before the decoder consumes it.
                bill.boundary += inputs
                bill.submissions += steps + 1
                bill.overhead += Double(steps + 1) * 262_144
                bill.switches += steps
                decode = .metal
                if oneTile {
                    prompt = .metal
                } else {
                    bill.boundary += count * g.queryWidth * 4
                    bill.switches += 1
                }
            } else {
                // Split [K | V] once, then read the bank for every query.
                bill.host += Double(payload) / 2 + max(arithmetic / lanes, traffic)
            }
        }
        bill.account(views)
    }
}

private extension ColdCosts.Bill {
    mutating func addStage(_ other: Self, namespace: String) {
        host += other.host
        device += other.device
        overhead += other.overhead
        preparation += other.preparation.map { (namespace + $0.id, $0.cost) }
        boundary += other.boundary
        layout += other.layout
        weights += other.weights
        submissions += other.submissions
        switches += other.switches
        largest = max(largest, other.largest)
        metal = metal || other.metal
        ane = ane || other.ane
        strided += other.strided
        directHandoff += other.directHandoff
        reorderedHandoff += other.reorderedHandoff
        hostLayout += other.hostLayout
        layoutSubmissions += other.layoutSubmissions
        if let more = other.experts {
            var detail = experts ?? ColdStartEstimate.ExpertCost()
            detail.layers += more.layers
            detail.parallelLayers += more.parallelLayers
            detail.sharedInputBytes += more.sharedInputBytes
            detail.joinBytes += more.joinBytes
            detail.routedWork += more.routedWork
            detail.sharedWork += more.sharedWork
            detail.combinedWork += more.combinedWork
            detail.joinWork += more.joinWork
            experts = detail
        }
    }
}

extension EncoderDecoder: ColdStartSource {
    /// Estimate without compiling a graph, submitting a query or learning
    /// from a user's features. Prompt rows exclude an encoded prefix.
    public func estimatePlacement(
        sourceRows: Int, promptRows: Int = 0, expectedSteps: Int = 0,
        expectedUses: Int = 1, resources: Resources = .current()
    ) async throws -> ColdStartEstimate {
        let key = try requestClass(sourceRows: sourceRows, promptRows: promptRows, steps: expectedSteps)
        let result = try await coldSnapshot(key, scope: .request, resources: resources, cached: nil)
        return try result.rank(resources: resources, uses: expectedUses)
    }

    private func combined(
        _ shape: Shape, pair: StagePair, encoder: ColdCosts.Bill, room: Budget,
        plan: StreamCompiler.Footprint
    ) throws -> ColdCosts.Bill {
        let link = ConnectionCost(
            self, shape: shape, pair: pair, source: encoder.output, payload: room.sourceBytes,
            hardware: identity.hardware)
        var cost = try stream.price(
            shape.sequence, plan: plan, id: pair.route.id, form: pair.execution,
            hardware: identity.hardware, vocabulary: nil, steps: shape.sequence.expectedSteps,
            promptInput: link.prompt, decodeInput: link.decode)
        let decoderWork = cost.host + cost.device
        cost.preparation = cost.preparation.map { ("decoder/" + $0.id, $0.cost) }
        cost.addStage(encoder, namespace: "encoder/")
        cost.addStage(link.bill, namespace: "")
        guard let state = cost.state else { throw AdmissionFailure.unavailable }
        cost.state = .init(
            owner: state.owner, capacity: state.capacity, stateBytes: state.stateBytes + room.retained,
            kvBytes: state.kvBytes, kvReadBytes: state.kvReadBytes, kvWriteBytes: state.kvWriteBytes,
            nativeBytes: nil, feedbackBytes: nil, retainedBytes: room.retained, decodeSteps: state.decodeSteps)
        cost.encoderDecoder = EncoderDecoderCost(
            encoder: pair.encoder, decoder: pair.decoder, producer: encoder.output.backend,
            memoryOwner: pair.attention, sourceRows: shape.source,
            prefillRows: shape.sequence.shape[0], sourceBytes: room.sourceBytes, retainedBytes: room.retained,
            encoderWork: encoder.host + encoder.device, connectionWork: link.bill.host + link.bill.device,
            decoderWork: decoderWork, memoryReadBytes: link.memoryReadBytes)
        return cost
    }

    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot {
        let shape = try shape(request)
        let open = request.phase == Self.openEntry
        let session = ColdScope.session(capacity: open ? nil : shape.capacity)
        guard (scope == .request && !open) || scope == session, decoder.program.steps.count <= 2048 else {
            throw AdmissionFailure.unavailable
        }
        let encoders = try cached?.retainedEncoderBills
            ?? ColdCosts(encoder.graph, request: shape.encoding, retainingOutput: true).bills
        let first = Dictionary(uniqueKeysWithValues: encoders.map { ($0.route, $0) })
        var blocks = Set(await encoder.graph.residentBlocks(rows: shape.source).map { "encoder/" + $0 })
        blocks.formUnion(await stream.readyComponents(shape.sequence).map { "decoder/" + $0 })
        if let metal = stream.metal, MetalCrossAttention.isReady(metal) { blocks.insert(MetalCrossAttention.component) }
        var warm = Set<String>(), bills = [ColdCosts.Bill]()
        // The same encoder may feed several decoder implementations.
        // Query its live workspace once per snapshot.
        var workspace = [String: Int]()
        for id in Set(pairs.values.map(\.encoder)) where first[id] != nil {
            workspace[id] = try? encoder.graph.stageBytes(shape.encoding, route: id)
        }
        for route in identity.routes {
            guard let pair = pairs[route.id], let component = first[pair.encoder],
                let bytes = workspace[pair.encoder],
                let room = try? budget(shape, pair: pair, resources: resources, encoderBytes: bytes),
                let plan = try? stream.footprint(
                    shape.sequence, route: pair.decoder, capacity: shape.capacity, resources: resources,
                    interface: open ? .session : .closed, outputScratch: room.scratch),
                RegionCache.canRetainGroup(plan.placement.path, shapes: plan.shapes.count)
            else { continue }
            if let phases = plan.placement.experts {
                let paths = GeneratedPath(plan.placement.path.blocks + phases.prompt.shared.blocks)
                guard RegionCache.canRetainGroup(paths, shapes: plan.expertItems.count) else { continue }
            }
            guard let cost = cached?.streamBill(route: route.id, footprint: plan, steps: request.expectedSteps)
                ?? (try? combined(shape, pair: pair, encoder: component, room: room, plan: plan))
            else { continue }
            if cost.preparation.allSatisfy({ blocks.contains($0.id) }) { warm.insert(route.id) }
            bills.append(cost)
        }
        let host = bills.first(where: { $0.route == baseline })?.host ?? .infinity
        let hold = shape.capacity > 65_536 || request.expectedSteps > 4096 || host > 4_294_967_296
            ? "outside bounded encoder-decoder comparison budget" : nil
        var costs = ColdCosts(hardware: identity.hardware, baseline: baseline, bills: bills, hold: hold)
        costs.retainedEncoderBills = encoders
        return ColdSnapshot(costs: costs, resident: warm, blocks: blocks)
    }

    func checkColdRoute(_ id: String, for request: RequestClass, resources: Resources) async throws {
        let binding = try await prepare(request, route: id, resources: resources)
        let reference = try await control(request, resources: resources)
        for pass in 0..<2 {
            let sample = try inputs(generated(binding.shape, pass: pass), key: request)
            let truth = try await reference.run(sample)
            try await binding.check(sample, against: truth)
        }
    }
}
