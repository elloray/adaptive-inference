import CoreAI
import Foundation

/// A Core AI descriptor exposes a contract, not per-device compute times.
/// A large state buffer may be updated sparsely. Do not bill it as a
/// round trip to the host on every invocation.
enum ProgramCosts {
    private static func add(_ n: Int, times: Int = 1, to value: inout Int) throws {
        guard n >= 0, times >= 0, times == 0 || n <= (Int.max - value) / times else {
            throw AdmissionFailure.insufficientMemory
        }
        value += n * times
    }

    private static func fixed(_ port: InferenceValue.Descriptor?) throws -> Int {
        guard case .ndArray(let d) = port else { throw AdmissionFailure.unavailable }
        if d.hasDynamicShape { return 0 }
        guard d.minimumByteCount > 0 else { throw AdmissionFailure.unavailable }
        return d.minimumByteCount
    }

    /// Recover logical dense bytes from the same rank-prefixed shape key
    /// as FunctionInput. No tensor, address or generated value is needed.
    private static func dynamicInputs(
        _ descriptor: InferenceFunctionDescriptor, names: [String], shape: [Int],
        offset: inout Int, count: Int
    ) throws -> Int {
        guard count > 0, !names.isEmpty else { return 0 }
        var result = 0
        let ports = try names.map { name -> NDArrayDescriptor in
            guard case .ndArray(let d) = descriptor.inputDescriptor(of: name) else {
                throw AdmissionFailure.unavailable
            }
            return d
        }
        let stride = ports.reduce(0) { $0 + 1 + $1.shape.count }
        guard count <= (shape.count - offset) / stride else { throw AdmissionFailure.unavailable }
        if !ports.contains(where: { $0.hasDynamicShape }) {
            offset += count * stride
            return 0
        }
        for _ in 0..<count {
            for port in ports {
                let end = offset + 1 + port.shape.count
                guard shape[offset] == end - offset else { throw AdmissionFailure.unavailable }
                defer { offset = end }
                guard port.hasDynamicShape else { continue }
                let dims = Array(shape[(offset + 1)..<end])
                guard zip(port.shape, dims).allSatisfy({ $1 > 0 && ($0 < 0 || $0 == $1) }) else {
                    throw AdmissionFailure.unavailable
                }
                guard let width = port.scalarType.probeWidth else { continue }
                try add(product(dims + [width]), to: &result)
            }
        }
        return result
    }

    /// Input dimensions alone cannot resolve a data-dependent result. Price
    /// only concrete public extents seen on a completed call of the same key.
    private static func dynamicOutputs(
        _ program: Program, entry: String, prefix: String, observed: ProgramResponse?, hidden: Set<String> = []
    ) throws -> Int {
        guard let observed, let descriptor = program.descriptors[entry] else { return 0 }
        var result = 0
        for name in descriptor.outputNames where !hidden.contains(name) {
            guard case .ndArray(let d) = descriptor.outputDescriptor(of: name), d.hasDynamicShape else { continue }
            guard let actual = observed.ports[prefix + name], actual.matches(d) else {
                throw ProbeFailure.unknownOutput
            }
            try add(actual.bytes, to: &result)
        }
        return result
    }

    private static func visible(
        _ program: Program, entry: String, owned: Set<String> = [], hidden: Set<String> = []
    ) throws -> (inputs: Int, outputs: Int) {
        guard let d = program.descriptors[entry] else { throw AdmissionFailure.unavailable }
        var inputs = 0, outputs = 0
        for name in d.inputNames where !owned.contains(name) {
            try add(fixed(d.inputDescriptor(of: name)), to: &inputs)
        }
        for name in d.outputNames where !hidden.contains(name) {
            try add(fixed(d.outputDescriptor(of: name)), to: &outputs)
        }
        return (inputs, outputs)
    }

    static func function(
        _ program: Program, entry: String, route: String, shape: [Int]? = nil, names: [String]? = nil,
        native: ColdStartEstimate.StateCost? = nil, observed: ProgramResponse? = nil
    ) throws -> ColdCosts.Bill {
        guard let descriptor = program.descriptors[entry],
            descriptor.stateNames.isEmpty == (native == nil) else {
            throw AdmissionFailure.unavailable
        }
        var io = try visible(program, entry: entry)
        try add(dynamicOutputs(program, entry: entry, prefix: "", observed: observed), to: &io.outputs)
        var bill = ColdCosts.Bill(route: route, execution: .whole)
        bill.boundaryOnly = true
        bill.submissions = 1
        bill.overhead = 65_536
        bill.boundary = io.inputs
        if let shape {
            var offset = 0
            try add(dynamicInputs(
                descriptor, names: names ?? descriptor.inputNames.sorted(),
                shape: shape, offset: &offset, count: 1), to: &bill.boundary)
            guard offset == shape.count else { throw AdmissionFailure.unavailable }
        }
        try add(io.outputs, to: &bill.boundary)
        bill.peak = io.outputs
        if let native {
            bill.state = native
            try add(native.stateBytes, to: &bill.peak)
            bill.host = Double(native.stateBytes) / 4
        }
        return bill
    }

    static func sequence(
        _ program: Program, session: SequenceSession, route: String, steps: Int, collect: Bool,
        shape: [Int]? = nil, observed: ProgramResponse? = nil
    ) throws -> ColdCosts.Bill {
        let c = session.contract, s = session.baseCost
        guard steps >= 0, steps <= c.limit, steps < Int.max,
            s.owner == .coreAI(program.preference) else { throw AdmissionFailure.unavailable }
        let updated = Set(c.links.values)
        let first = try visible(
            program, entry: c.prefill, owned: c.zeroed, hidden: updated.union(c.retained.values))
        let next = try visible(
            program, entry: c.decode, owned: Set(c.links.keys).union(c.retained.keys), hidden: updated)
        var bill = ColdCosts.Bill(route: route, execution: .whole)
        bill.boundaryOnly = true
        bill.submissions = 1 + steps
        bill.overhead = 65_536 * Double(bill.submissions)
        bill.state = .init(
            owner: s.owner, capacity: nil, stateBytes: s.stateBytes, kvBytes: nil,
            kvReadBytes: nil, kvWriteBytes: nil, nativeBytes: s.nativeBytes,
            feedbackBytes: s.feedbackBytes, retainedBytes: s.retainedBytes, decodeSteps: steps,
            unresolvedSlots: s.unresolvedSlots)
        for size in [first.inputs, first.outputs] { try add(size, to: &bill.boundary) }
        for size in [next.inputs, next.outputs] { try add(size, times: steps, to: &bill.boundary) }
        if let shape, let a = program.descriptors[c.prefill], let b = program.descriptors[c.decode] {
            var offset = 0
            let initial = a.inputNames.filter { !c.zeroed.contains($0) }.sorted()
            let owned = Set(c.links.keys).union(c.retained.keys)
            let token = b.inputNames.filter { !owned.contains($0) }.sorted()
            try add(dynamicInputs(a, names: initial, shape: shape, offset: &offset, count: 1), to: &bill.boundary)
            try add(dynamicInputs(b, names: token, shape: shape, offset: &offset, count: steps), to: &bill.boundary)
            guard offset == shape.count else { throw AdmissionFailure.unavailable }
        }
        // Carry stays on the owning program. Old and next feedback coexist
        // until publication. Retained prompt outputs have no second copy.
        var seeds = 0
        for port in session.base.zeroed.values { try add(port.minimumByteCount, to: &seeds) }
        let feedback = s.feedbackBytes ?? 0
        var peak = s.stateBytes
        try add(first.outputs, to: &peak)
        var initial = peak
        try add(seeds, to: &initial)
        if steps > 0 {
            if !collect && steps > 1 {
                peak = s.stateBytes
                try add(max(first.outputs, next.outputs), to: &peak)
            }
            try add(next.outputs, times: collect ? steps : 1, to: &peak)
            try add(feedback, to: &peak)
        }
        bill.peak = max(peak, initial)
        if let observed, collect {
            var extra = try dynamicOutputs(
                program, entry: c.prefill, prefix: "prefill/", observed: observed,
                hidden: updated.union(c.retained.values))
            for i in 0..<steps {
                try add(dynamicOutputs(
                    program, entry: c.decode, prefix: "decode/\(i)/", observed: observed, hidden: updated),
                    to: &extra)
            }
            try add(extra, to: &bill.peak)
            try add(extra, to: &bill.boundary)
        }
        // Charge initialization and one output write per explicit update.
        // This is local work, not a transfer between compute preferences.
        bill.host = (Double(seeds) + Double(s.stateBytes) + Double(steps) * Double(feedback)) / 4
        return bill
    }

    /// The declared part functions are visible in the reference program.
    /// Inspect them there, without opening speculative specializations.
    static func composition(
        _ program: Program, entry: String, route: Route, whole: ColdCosts.Bill,
        observed: ProgramResponse? = nil
    ) throws -> ColdCosts.Bill {
        guard let reference = program.descriptors[entry] else { throw AdmissionFailure.unavailable }
        let inputs = Set(reference.inputNames), outputs = Set(reference.outputNames)
        var ports = [String: InferenceValue.Descriptor]()
        var views = [String: Set<Backend>]()
        var sizes = [String: Int]()
        var last: Backend?
        var bill = ColdCosts.Bill(
            route: route.id, execution: Set(route.stages.map(\.backend)).count > 1 ? .mixed : .staged)
        bill.boundaryOnly = true
        bill.boundary = whole.boundary
        bill.submissions = route.stages.count
        bill.overhead = 65_536 * Double(bill.submissions)
        var uses = [String: Int]()
        for stage in route.stages {
            guard let d = program.descriptors[stage.name], d.stateNames.isEmpty else {
                throw AdmissionFailure.unavailable
            }
            for name in d.inputNames { uses[name, default: 0] += 1 }
        }
        var live = 0
        for stage in route.stages {
            guard let d = program.descriptors[stage.name] else { throw AdmissionFailure.unavailable }
            if let last, last != stage.backend { bill.switches += 1 }
            last = stage.backend
            for name in d.inputNames {
                let port = d.inputDescriptor(of: name)
                if inputs.contains(name) {
                    try GraphPipeline.checkPort(port, reference.inputDescriptor(of: name))
                } else {
                    try GraphPipeline.checkPort(ports[name], port)
                    guard let n = sizes[name], n > 0 else { throw AdmissionFailure.unavailable }
                    if views[name, default: []].insert(stage.backend).inserted {
                        try add(n, to: &bill.boundary)
                    }
                }
            }
            for name in d.outputNames {
                let port = d.outputDescriptor(of: name)
                if outputs.contains(name) { try GraphPipeline.checkPort(port, reference.outputDescriptor(of: name)) }
                var n = try fixed(port)
                if n == 0, outputs.contains(name), case .ndArray(let d) = port,
                    let actual = observed?.ports[name], actual.matches(d) { n = try actual.bytes }
                guard n > 0 else { throw AdmissionFailure.unavailable }
                ports[name] = port
                sizes[name] = n
                views[name] = [stage.backend]
                try add(n, to: &live)
            }
            bill.peak = max(bill.peak, live)
            for name in d.inputNames {
                uses[name, default: 0] -= 1
                if uses[name] == 0 && !outputs.contains(name) { live -= sizes[name] ?? 0 }
            }
        }
        return bill
    }

    static func snapshot(
        _ bill: ColdCosts.Bill, hardware: HardwareProfile, resources: Resources,
        alternatives: [ColdCosts.Bill] = []
    ) -> ColdSnapshot {
        let reason = bill.state == nil
            ? "opaque function, no qualified compute advantage over intact program"
            : "opaque state pinned to one program, no qualified migration or compute advantage"
        let unavailable = alternatives.compactMap {
            $0.price(hardware: hardware, resources: resources, warm: true, residentBlocks: [], uses: 1)
        }
        return ColdSnapshot(
            costs: ColdCosts(hardware: hardware, baseline: bill.route, bills: [bill], hold: reason),
            resident: [bill.route], blocks: [], alternatives: unavailable)
    }
}

/// Descriptors alone cannot qualify hidden computation. Eligible standalone
/// assets have a separate, bounded ProgramSearch outside this forecast.
protocol OpaqueColdSource: ColdStartSource {}

extension OpaqueColdSource {
    func checkColdRoute(_ id: String, for request: RequestClass, resources: Resources) async throws {
        throw AdmissionFailure.unavailable
    }
}

extension CoreWorkload {
    func coldSnapshot(
        _ request: RequestClass, scope: ColdScope, resources: Resources, cached: ColdCosts?
    ) async throws -> ColdSnapshot {
        let observed: ProgramResponse?
        switch scope {
        case .request: observed = nil
        case .program(let response): observed = response
        default: throw AdmissionFailure.unavailable
        }
        let program = try stateOwner()
        let id = program.preference.rawValue
        let bill: ColdCosts.Bill
        var alternatives = [ColdCosts.Bill]()
        if request.phase == NativeSequence.phase, let contract = sequenceContract {
            let session = try SequenceSession(program: program, contract: contract)
            guard session.stateBytes <= stateBudget.remaining else { throw AdmissionFailure.insufficientMemory }
            bill = try ProgramCosts.sequence(
                program, session: session, route: id, steps: request.expectedSteps, collect: true,
                shape: request.shape, observed: observed)
        } else {
            guard request.phase.hasPrefix("function/") else { throw AdmissionFailure.unavailable }
            let entry = String(request.phase.dropFirst("function/".count))
            let inputs = summary.entries.first { $0.name == entry }?.inputs
            bill = try ProgramCosts.function(
                program, entry: entry, route: id, shape: request.shape,
                names: entry == composedEntry ? nil : inputs, observed: observed)
            if entry == composedEntry {
                for route in identity.routes where route.stages.count > 1 {
                    if let price = try? ProgramCosts.composition(
                        program, entry: entry, route: route, whole: bill, observed: observed) {
                        alternatives.append(price)
                    }
                }
            }
        }
        return ProgramCosts.snapshot(
            bill, hardware: identity.hardware, resources: resources, alternatives: alternatives)
    }
}
