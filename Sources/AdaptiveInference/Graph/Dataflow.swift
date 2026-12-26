import Foundation

/// A visible tensor contract. -1 denotes a dynamic dimension, never the byte count.
public struct TensorShape: Equatable, Sendable {
    public enum Precision: String, Sendable { case f32, f16, i32, u16, i8 }
    public let dimensions: [Int]
    public let precision: Precision
    public let layout: String

    public init(_ dimensions: [Int], _ precision: Precision = .f32, layout: String = "row") throws {
        _ = try product(dimensions.map { $0 == -1 ? 1 : $0 })
        try require(!layout.isEmpty, "missing layout")
        self.dimensions = dimensions
        self.precision = precision
        self.layout = layout
    }

    public func bytes(at concrete: [Int]? = nil) throws -> Int {
        let shape = concrete ?? dimensions
        try require(
            shape.count == dimensions.count && zip(shape, dimensions).allSatisfy { $1 == -1 || $0 == $1 },
            "shape violates specialization")
        let width: Int
        switch precision {
        case .f32, .i32: width = 4
        case .f16, .u16: width = 2
        case .i8: width = 1
        }
        return try product(shape + [width])
    }
}

/// A topologically ordered, single-assignment DAG. Each node represents one
/// output. Imported functions are opaque regions and only expose declared ports.
public struct Dataflow: Sendable {
    public enum Operation: Sendable {
        case input(TensorShape)
        case linear(channels: Int)
        case activation
        case residual
        case multiply
        case concatenate
        case attention(Attention)
        case region(TensorShape)
    }

    public struct Node: Sendable {
        public let name: String
        public let operation: Operation
        public let inputs: [String]
        public let state: String?
        public let mayTransfer: Bool

        public init(
            _ name: String, _ operation: Operation, inputs: [String] = [],
            state: String? = nil, mayTransfer: Bool = true
        ) {
            self.name = name
            self.operation = operation
            self.inputs = inputs
            self.state = state
            self.mayTransfer = mayTransfer
        }

        fileprivate func infer(_ sources: [TensorShape]) throws -> TensorShape {
            if case .input(let shape) = operation {
                try require(sources.isEmpty && state == nil, "invalid graph input")
                return shape
            }
            guard let first = sources.first else { throw AdaptiveError("missing graph edge for \(name)") }
            func output(_ channels: Int) throws -> TensorShape {
                try require(channels > 0 && !first.dimensions.isEmpty, "invalid output channels")
                return try TensorShape(
                    Array(first.dimensions.dropLast()) + [channels], first.precision, layout: first.layout)
            }
            switch operation {
            case .input: throw AdaptiveError("invalid input")
            case .linear(let channels):
                try require(sources.count == 1, "linear arity")
                return try output(channels)
            case .activation:
                try require(sources.count == 1, "activation arity")
                return first
            case .residual, .multiply:
                try require(sources.count == 2 && first == sources[1], "elementwise shape mismatch")
                return first
            case .concatenate:
                var width = 0
                for item in sources {
                    guard item.precision == first.precision, item.layout == first.layout,
                        item.dimensions.dropLast() == first.dimensions.dropLast(),
                        let channels = item.dimensions.last, channels > 0, channels <= Int.max - width
                    else {
                        throw AdaptiveError("invalid concatenation")
                    }
                    width += channels
                }
                return try output(width)
            case .attention(let g):
                guard sources.count == 3, sources[1] == sources[2], first.precision == sources[1].precision,
                    first.layout == sources[1].layout, first.dimensions.count >= 2,
                    sources[1].dimensions.count == first.dimensions.count,
                    first.dimensions.dropLast(2) == sources[1].dimensions.dropLast(2),
                    first.dimensions.last == g.queryWidth, sources[1].dimensions.last == g.kvWidth
                else { throw AdaptiveError("attention ABI") }
                return first
            case .region(let shape): return shape
            }
        }
    }

    public let nodes: [Node]
    public let shapes: [String: TensorShape]
    public let lastUse: [String: Int]
    public let outputs: [String]

    public init(_ nodes: [Node], outputs: [String]) throws {
        var shapes = [String: TensorShape](), last = [String: Int]()
        for (index, node) in nodes.enumerated() {
            try require(
                !node.name.isEmpty && shapes[node.name] == nil && node.state?.isEmpty != true,
                "empty or duplicate graph value")
            let inputs = try node.inputs.map { source in
                guard let type = shapes[source] else {
                    throw AdaptiveError("unresolved or cyclic dependency \(source)")
                }
                last[source] = index
                return type
            }
            shapes[node.name] = try node.infer(inputs)
            last[node.name] = index
        }
        try require(
            !outputs.isEmpty && Set(outputs).count == outputs.count && outputs.allSatisfy { shapes[$0] != nil },
            "invalid output set")
        for key in outputs { last[key] = nodes.count }
        self.nodes = nodes
        self.shapes = shapes
        self.lastUse = last
        self.outputs = outputs
    }

    public struct Cut: Equatable, Sendable {
        public let source, destination: String
    }

    /// Check cuts at declared values. States with the same name must keep an
    /// owner, even if an intermediate is itself transferable.
    public func cuts(for assignments: [String: Backend]) throws -> [Cut] {
        try require(Set(assignments.keys) == Set(shapes.keys), "incomplete graph placement")
        var stateOwners = [String: Backend]()
        let definitions = Dictionary(uniqueKeysWithValues: nodes.map { ($0.name, $0) })
        var cuts = [Cut]()
        for node in nodes {
            let device = assignments[node.name]!
            if let state = node.state {
                try require(
                    stateOwners[state] == nil || stateOwners[state] == device, "no state migration protocol")
                stateOwners[state] = device
            }
            for source in Set(node.inputs).sorted() where assignments[source] != device {
                try require(definitions[source]?.mayTransfer == true, "cannot split internal storage")
                cuts.append(Cut(source: source, destination: node.name))
            }
        }
        return cuts
    }

    /// Estimate peak live tensor size. Weights, framework workspaces and driver
    /// allocations must be budgeted separately. Aliasing is never assumed.
    public func peakBytes(specializations: [String: [Int]] = [:]) throws -> Int {
        var largest = 0, live = 0
        var releases = [Int: Int]()
        for (index, node) in nodes.enumerated() {
            let bytes = try shapes[node.name]!.bytes(at: specializations[node.name])
            try require(bytes <= Int.max - live, "live size overflow")
            live += bytes
            largest = max(largest, live)
            releases[lastUse[node.name]!, default: 0] += bytes
            live -= releases[index, default: 0]
        }
        return largest
    }
}

public struct RouteEstimate: Sendable {
    public struct Stage: Sendable {
        public let device: Backend
        public let ms: Double
        public let mj: Double?
        public let loadMS: Double
        public let loadMJ: Double?
        public let scratch: Int
        public init(
            device: Backend, ms: Double, mj: Double? = nil, loadMS: Double = 0,
            loadMJ: Double? = nil, scratch: Int = 0
        ) {
            self.device = device
            self.ms = ms
            self.mj = mj
            self.loadMS = loadMS
            self.loadMJ = loadMJ
            self.scratch = scratch
        }
    }

    public let ms: Double
    public let mj: Double?
    public let peakBytes: Int
    public let cuts: [Dataflow.Cut]

    /// Candidate screen for serial stages. Every boundary includes actual
    /// conversion and synchronization costs. Only whole-request measurements
    /// can graduate a screened candidate to the normal scheduler.
    public init(
        graph: Dataflow, stages: [String: Stage], uses: Int, resident: Set<String> = [],
        shapes: [String: [Int]] = [:],
        transfer: (Dataflow.Cut) throws -> (ms: Double, mj: Double?, bytes: Int)
    ) throws {
        try require(uses > 0, "missing expected use count")
        cuts = try graph.cuts(for: stages.mapValues(\.device))
        var total = 0.0, energy: Double? = 0, extra = 0
        func charge(_ time: Double, _ joules: Double?, _ bytes: Int) throws {
            try require(time >= 0 && time.isFinite && bytes >= 0, "invalid stage measurement")
            total += time
            if let joules, joules.isFinite, joules >= 0 {
                energy = energy.map { $0 + joules }
            } else {
                energy = nil
            }
            extra = max(extra, bytes)
        }
        for node in graph.nodes {
            let stage = stages[node.name]!
            try charge(stage.ms, stage.mj, stage.scratch)
            if !resident.contains(node.name) && stage.loadMS != 0 {
                try charge(stage.loadMS / Double(uses), stage.loadMJ.map { $0 / Double(uses) }, 0)
            }
        }
        for cut in cuts {
            let move = try transfer(cut)
            try charge(move.ms, move.mj, move.bytes)
        }
        let live = try graph.peakBytes(specializations: shapes)
        try require(extra <= Int.max - live && total.isFinite && energy?.isFinite != false, "cost overflow")
        peakBytes = live + extra
        ms = total
        mj = energy
    }
}
