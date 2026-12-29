import Foundation

public enum Goal: String, Codable, CaseIterable, Sendable {
    case performance, energy, balanced

    func cost(_ ms: Double, _ mj: Double?) -> Double? {
        guard ms.isFinite, ms > 0 else { return nil }
        if self == .performance { return ms }
        guard let mj, mj.isFinite, mj > 0 else { return nil }
        let value = self == .energy ? mj : ms * mj
        return value.isFinite && value > 0 ? value : nil
    }
}

public enum Backend: Codable, Hashable, Sendable {
    case accelerate, metal, coreAI(Preference), coreMLNeuralEngine, coreML(Preference)
}

/// The runtime owns the implementations. A plan references only locally registered routes.
public struct Route: Hashable, Codable, Sendable {
    public struct Stage: Hashable, Codable, Sendable {
        public let name: String
        public let backend: Backend
        public let variant: String
        /// A second executor shares the input and joins at this stage.
        public let parallelBackend: Backend?
        var backends: [Backend] { [backend] + [parallelBackend].compactMap { $0 } }

        public init(_ name: String, on backend: Backend, variant: String = "default", parallelBackend: Backend? = nil) {
            self.name = name
            self.backend = backend
            self.variant = variant
            self.parallelBackend = parallelBackend
        }
    }

    public let id: String
    public let stages: [Stage]
    /// Optional per-node continuation placement, chosen with the prompt
    /// placement. A state owner cannot change between these two schedules.
    public let decodeStages: [Stage]?
    public let additionalBytes: Int
    /// A split implementation must also beat its corresponding
    /// unsplit implementation, even in a pipeline with a common CPU prefix.
    public let pairedControl: String?
    public init(
        _ id: String, stages: [Stage], additionalBytes: Int = 0, decodeStages: [Stage]? = nil,
        pairedControl: String? = nil
    ) {
        self.id = id
        self.stages = stages
        self.decodeStages = decodeStages
        self.pairedControl = pairedControl
        self.additionalBytes = additionalBytes
    }
}

public struct RequestClass: Hashable, Codable, Sendable {
    public let phase: String
    public let shape: [Int]
    public let expectedSteps: Int
    public init(_ phase: String, shape: [Int], expectedSteps: Int = 0) {
        self.phase = phase
        self.shape = shape
        self.expectedSteps = expectedSteps
    }
}

public struct PlanIdentity: Codable, Equatable, Sendable {
    public let model: String
    public let revision: String
    public let hardware: HardwareProfile
    public let routes: [Route]

    public init(model: String, revision: String, routes: [Route], hardware: HardwareProfile = .current()) throws
    {
        self.model = model
        self.revision = revision
        self.hardware = hardware
        self.routes = routes
        try validate()
    }

    func validate() throws {
        try require(
            !model.isEmpty && !revision.isEmpty && !routes.isEmpty
                && Set(routes.map(\.id)).count == routes.count, "missing or duplicated plan identity")
        for r in routes {
            try require(
                !r.id.isEmpty && !r.stages.isEmpty && r.additionalBytes >= 0
                    && r.stages.allSatisfy { !$0.name.isEmpty && !$0.variant.isEmpty }, "invalid route")
            if let control = r.pairedControl {
                try require(
                    routes.contains { $0.id == control && $0.pairedControl == nil },
                    "missing independent placement control")
            }
            if let decode = r.decodeStages {
                try require(
                    decode.count == r.stages.count && zip(r.stages, decode).allSatisfy {
                        $0.name == $1.name && !$1.variant.isEmpty
                    }, "inconsistent continuation schedule")
            }
        }
    }
}

/// A matched round times complete requests. Per-stage projections are diagnostics,
/// never a substitute for an observed full request.
public struct RequestMeasurement: Codable, Sendable {
    public let route: String
    public let request: RequestClass
    public let round: Int
    public let sequence: String
    public let ms: Double
    public let mj: Double?
    public let samples: Int
    public let correct: Bool
    public let loadMS: Double
    public let loadMJ: Double?
    public let requestCount: Int?
    /// Mean actual repeat count on calibration inputs, independent of the
    /// candidate, for optional online latency feedback only.
    public let meanUnits: Double?
    public struct Timing: Codable, Sendable {
        public let start, end, warmMS: Double
        public let warmups: Int
        public init(start: Double, end: Double, warmMS: Double, warmups: Int) {
            self.start = start
            self.end = end
            self.warmMS = warmMS
            self.warmups = warmups
        }
    }
    public let timing: Timing?

    public init(
        _ route: String, request: RequestClass, round: Int, sequence: String,
        ms: Double, mj: Double? = nil, samples: Int = 0, correct: Bool,
        loadMS: Double = 0, loadMJ: Double? = nil, requestCount: Int? = nil, timing: Timing? = nil,
        meanUnits: Double? = nil
    ) {
        self.route = route
        self.request = request
        self.round = round
        self.sequence = sequence
        self.ms = ms
        self.mj = mj
        self.samples = samples
        self.correct = correct
        self.loadMS = loadMS
        self.loadMJ = loadMJ
        self.requestCount = requestCount
        self.meanUnits = meanUnits
        self.timing = timing
    }

    public static func estimate(prefill: Double, perStep: Double, steps: Int) throws -> Double {
        let cost = prefill + Double(steps) * perStep
        try require(prefill > 0 && perStep >= 0 && steps >= 0 && cost.isFinite, "invalid stage times")
        return cost
    }
}

func median(_ values: [Double]) -> Double {
    let v = values.sorted()
    guard !v.isEmpty else { return .infinity }
    return v.count.isMultiple(of: 2) ? v[v.count / 2 - 1] / 2 + v[v.count / 2] / 2 : v[v.count / 2]
}

public struct Calibration: Codable, Sendable {
    /// A valid short request cannot qualify a different shape. Keep numerical
    /// failures local to the class in which they were observed.
    public struct Rejection: Codable, Hashable, Sendable {
        public let request: RequestClass
        public let route, reason: String

        public init(request: RequestClass, route: String, reason: String) {
            self.request = request
            self.route = route
            self.reason = reason
        }
    }

    /// One separately measured interactive mix. The source classes
    /// identify the horizons, without recording any tensors or prompts.
    public struct ContinuationMix: Codable, Equatable, Sendable {
        public struct Bin: Codable, Equatable, Sendable {
            public let source: RequestClass
            public let examples: Int
            public let qualification: Int
        }
        public let request: RequestClass
        public let bins: [Bin]
    }

    public let identity: PlanIdentity
    public let observations: [RequestMeasurement]
    public let failures: [String: String]
    public let rejections: [Rejection]?
    public let continuationMixes: [ContinuationMix]?
    public let rounds: Int
    public let baseline: String

    public init(
        identity: PlanIdentity, observations: [RequestMeasurement], rounds: Int, baseline: String,
        failures: [String: String] = [:], rejections: [Rejection] = [],
        continuationMixes: [ContinuationMix] = []
    ) throws {
        self.identity = identity
        self.observations = observations
        self.rounds = rounds
        self.baseline = baseline
        self.failures = failures
        self.rejections = rejections.isEmpty ? nil : rejections
        self.continuationMixes = continuationMixes.isEmpty ? nil : continuationMixes
        try validate()
    }

    func validate() throws {
        try identity.validate()
        let names = Set(identity.routes.map(\.id))
        try require(
            (3...10000).contains(rounds) && names.contains(baseline) && failures[baseline] == nil
                && !observations.isEmpty && Set(failures.keys).isSubset(of: names), "incomplete calibration")
        for row in observations {
            try require(
                names.contains(row.route) && (0..<rounds).contains(row.round) && !row.sequence.isEmpty
                    && !row.request.phase.isEmpty && row.request.expectedSteps >= 0
                    && row.request.shape.allSatisfy { $0 > 0 } && row.ms.isFinite && row.ms > 0
                    && row.loadMS.isFinite && row.loadMS >= 0 && row.samples >= 0
                    && (row.requestCount ?? 1) > 0,
                "invalid measurement")
            if let units = row.meanUnits {
                try require(units.isFinite && units > 0 && units <= Double(Int.max), "invalid reference work")
            }
            if let time = row.timing {
                try require(
                    time.start.isFinite && time.end.isFinite && time.end > time.start && time.warmMS >= 0
                        && time.warmMS.isFinite && time.warmups >= 0
                        && abs((time.end - time.start) * 1000 - Double(row.requestCount ?? 1) * row.ms) <= 20,
                    "inconsistent measurement window")
            }
        }
        let byClass = Dictionary(grouping: observations, by: \.request)
        for refusal in rejections ?? [] {
            try require(
                refusal.route != baseline && names.contains(refusal.route) && !refusal.reason.isEmpty
                    && byClass[refusal.request] != nil, "invalid route rejection")
        }
        for group in byClass.values {
            let base = group.filter { $0.route == baseline }
            try require(complete(base), "missing or disqualified reference route")
            let units = base.compactMap(\.meanUnits)
            if !units.isEmpty {
                try require(
                    units.count == rounds && Set(units).count == 1
                        && group.allSatisfy { $0.meanUnits == units[0] }, "inconsistent reference work")
            } else {
                try require(group.allSatisfy { $0.meanUnits == nil }, "missing reference work")
            }
        }
        if let mixes = continuationMixes {
            let eligible = matched
            var seen = Set<RequestClass>()
            for mix in mixes {
                guard seen.insert(mix.request).inserted, mix.request.expectedSteps == 0,
                    let targets = eligible[mix.request], targets[baseline] != nil,
                    mix.bins.count >= 2, Set(mix.bins.map { $0.source.expectedSteps }).count == mix.bins.count
                else { throw AdaptiveError("invalid interactive calibration mix") }
                for bin in mix.bins {
                    guard bin.source.shape == mix.request.shape, bin.source.expectedSteps > 0,
                        bin.examples > 0, bin.qualification > 0, let source = eligible[bin.source],
                        targets.keys.allSatisfy({ source[$0] != nil })
                    else { throw AdaptiveError("missing qualified continuation coverage") }
                }
            }
        }
    }

    func complete(_ rows: [RequestMeasurement]) -> Bool {
        rows.count == rounds && Set(rows.map(\.round)).count == rounds && rows.allSatisfy(\.correct)
    }

    /// A single gate for preparation and dispatch. Pairs are matched by the
    /// entire ordered round sequence, even if a faster route ran more cycles.
    var matched: [RequestClass: [String: [RequestMeasurement]]] {
        let rejected = Dictionary(grouping: rejections ?? [], by: \.request)
        var result = [RequestClass: [String: [RequestMeasurement]]]()
        for (request, rows) in Dictionary(grouping: observations, by: \.request) {
            let groups = Dictionary(grouping: rows, by: \.route)
            let denied = Set(rejected[request, default: []].map(\.route))
            let order = groups[baseline, default: []].sorted { $0.round < $1.round }.map(\.sequence)
            for (id, samples) in groups where failures[id] == nil && !denied.contains(id) && complete(samples) {
                let sorted = samples.sorted { $0.round < $1.round }
                if sorted.map(\.sequence) == order { result[request, default: [:]][id] = sorted }
            }
        }
        return result
    }

    private struct Storage: Codable {
        let version: Int
        let sha256: String
        let table: Calibration
    }

    public func save(at file: URL) throws {
        try validate()
        try Evidence.save(
            Storage(version: 1, sha256: Evidence.digest(Evidence.data(self)), table: self), at: file)
    }

    public static func load(from file: URL, identity: PlanIdentity) throws -> Self {
        let item = try Evidence.read(Storage.self, at: file)
        let hash = try Evidence.digest(Evidence.data(item.table))
        try require(
            item.version == 1 && hash == item.sha256 && identity == item.table.identity,
            "incompatible or damaged calibration")
        try item.table.validate()
        return item.table
    }

    /// Loads a plan whose model, revision, routes and static silicon hardware
    /// match even if transient power supply or Low Power Mode changed.
    public static func loadCompatible(from file: URL, identity: PlanIdentity) throws -> Self {
        let item = try Evidence.read(Storage.self, at: file)
        let hash = try Evidence.digest(Evidence.data(item.table))
        let stored = item.table.identity
        try require(
            item.version == 1 && hash == item.sha256
                && stored.model == identity.model
                && stored.revision == identity.revision
                && stored.routes == identity.routes
                && stored.hardware.matchesStaticHardware(identity.hardware),
            "incompatible or damaged calibration")
        try item.table.validate()
        return item.table
    }
}

public struct Decision: Codable, Sendable {
    public let route: String
    /// Application intent, even on a fallback.
    public let requested: Goal
    /// Dispatch policy. A policy alone does not imply a measured comparison.
    public let objective: Goal
    /// True only when the requested objective had matching evidence.
    public let calibrated: Bool
    public let reason: String
    public let switched: Bool
    public let estimatedMS: Double?
    public let estimatedMJ: Double?
    /// Paired comparisons from calibration, separate from the final
    /// online choice. Absent for unmeasured, pinned and non-graph calls.
    public internal(set) var graph: GraphDecision? = nil
    /// Matched controls for stage adapters without a whole-graph taxonomy.
    public internal(set) var stageControls: [String: GraphDecision.ParallelControl]? = nil
    /// Structural estimates never populate graph evidence, estimatedMS or
    /// estimatedMJ. The actual route can remain the reference during admission.
    public internal(set) var coldStart: ColdStartEstimate? = nil
    public internal(set) var coldStatus: ColdStartStatus? = nil
    /// Generated comparisons on the current host. Never plan evidence.
    public internal(set) var programTrial: ProgramTrial? = nil
    /// Generated, complete graph comparisons for an expert placement.
    public internal(set) var expertTrial: ExpertTrial? = nil
    /// Generated paired timings for an independent encoder and decoder.
    public internal(set) var encoderDecoderTrial: EncoderDecoderTrial? = nil
    /// The route on a generation receipt describes admission. Committed
    /// changes of state owner follow in execution order.
    public internal(set) var transfers: [ContinuationDecision]? = nil
    /// Estimated cost covers this sample distribution, not a known future length.
    public internal(set) var continuationMix: Calibration.ContinuationMix? = nil
    /// Optional inter-token pacing interval (ms) recommended under `.serious`/`.critical`
    /// thermal tiers on passively cooled iPhone/iPad hardware.
    public internal(set) var recommendedPacingMS: Double? = nil

    /// The cost actually used to rank routes. Nil for an unmeasured reference
    /// or an explicit route. Also works on receipts from earlier versions.
    public var measuredGoal: Goal? { estimatedMS == nil ? nil : objective }
}

struct Series: Sendable {
    let name: String
    private let latency: [Double]
    private let energy: [Double]?
    private let costs: [Double]
    let ms: Double
    let mj: Double?
    let score: Double

    init?(_ name: String, rows: [RequestMeasurement], goal: Goal, resident: Bool, uses: Int) {
        let loads = resident ? 0 : 1 / Double(uses)
        var latency = [Double](), energy = [Double](), costs = [Double]()
        for r in rows {
            let ms = r.ms + r.loadMS * loads
            var mj: Double?
            if let value = r.mj, value.isFinite && value > 0 && r.samples >= 10 {
                if loads == 0 || (r.loadMS == 0 && (r.loadMJ ?? 0) == 0) {
                    mj = value
                } else if let setup = r.loadMJ, setup >= 0 && setup.isFinite {
                    mj = value + setup * loads
                }
            }
            guard let cost = goal.cost(ms, mj) else { return nil }
            costs.append(cost)
            latency.append(ms)
            if let mj { energy.append(mj) }
        }
        self.name = name
        self.latency = latency
        self.energy = energy.count == rows.count ? energy : nil
        self.costs = costs
        score = median(costs)
        self.ms = median(latency)
        self.mj = self.energy.map(median)
    }

    // Pair each round across variants before applying a noise margin. This avoids
    // treating machine-wide power drift as a speed or energy advantage.
    private static let margin = 0.03

    func consistentlyBeats(_ incumbent: Series) -> Bool {
        costs.count == incumbent.costs.count
            && zip(costs, incumbent.costs).allSatisfy { $0 < $1 * (1 - Self.margin) }
    }

    struct PairedGain {
        let middle, deviation: Double
        let wins, rounds: Int
        let passes: Bool
    }

    private static func compare(_ costs: [Double], over reference: [Double]) -> PairedGain? {
        guard costs.count == reference.count && !costs.isEmpty else { return nil }
        let gains = zip(reference, costs).map { ($0 - $1) / $0 }
        guard gains.allSatisfy(\.isFinite) else { return nil }
        let middle = median(gains)
        let mad = median(gains.map { abs($0 - middle) })
        let wins = gains.filter { $0 > 0 }.count
        let passes = median(costs) < median(reference) * (1 - margin)
            && middle > max(margin, mad) && wins > gains.count / 2
        return PairedGain(middle: middle, deviation: mad, wins: wins, rounds: gains.count, passes: passes)
    }

    func pairedGain(over reference: Series) -> PairedGain? {
        Self.compare(costs, over: reference.costs)
    }

    enum Improvement { case objective, both }

    func improvement(over old: Series) -> Improvement? {
        guard name != old.name, score < old.score else { return nil }
        if pairedGain(over: old)?.passes == true { return .objective }

        // A narrow win in the requested metric may still dominate the reference.
        // Require strict improvements on *both* axes in *every* matched round.
        // Apply the original margin to paired products, including cold-load costs.
        guard let energy, let previous = old.energy,
            zip(latency, old.latency).allSatisfy({ $0 < $1 }),
            zip(energy, previous).allSatisfy({ $0 < $1 })
        else { return nil }
        let joint = zip(latency, energy).map(*)
        let reference = zip(old.latency, previous).map(*)
        guard (joint + reference).allSatisfy({ $0.isFinite && $0 > 0 }),
            Self.compare(joint, over: reference)?.passes == true
        else { return nil }
        return .both
    }
}
