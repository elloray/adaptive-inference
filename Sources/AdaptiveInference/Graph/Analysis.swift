extension Dataflow {
    /// Import an unordered DAG. Validate the entire declaration, including
    /// dead branches, before keeping the ancestors of outputs and state writes.
    /// A tie between independent nodes is resolved by name within each layer.
    public static func ordered(_ nodes: [Node], outputs: [String]) throws -> Dataflow {
        try imported(nodes, outputs: outputs).graph
    }

    /// Keep the full set of inferred shapes available to importers validating
    /// external parameter dimensions before discarded values disappear.
    static func imported(_ nodes: [Node], outputs: [String]) throws -> (
        graph: Dataflow, declared: [String: TensorShape]
    ) {
        var index = [String: Int]()
        for (i, node) in nodes.enumerated() {
            try require(!node.name.isEmpty && index[node.name] == nil, "empty or duplicate graph value")
            index[node.name] = i
        }
        var readers = Array(repeating: [Int](), count: nodes.count)
        var pending = nodes.map { $0.inputs.count }
        for (i, node) in nodes.enumerated() {
            for input in node.inputs {
                guard let source = index[input] else { throw AdaptiveError("unknown graph value \(input)") }
                readers[source].append(i)
            }
        }
        var order = [Node]()
        var ready = nodes.indices.filter { pending[$0] == 0 }
        while !ready.isEmpty {
            let layer = ready.sorted { nodes[$0].name < nodes[$1].name }
            ready.removeAll(keepingCapacity: true)
            for i in layer {
                order.append(nodes[i])
                for reader in readers[i] {
                    pending[reader] -= 1
                    if pending[reader] == 0 { ready.append(reader) }
                }
            }
        }
        try require(order.count == nodes.count, "cyclic graph dependency")
        let all = try Dataflow(order, outputs: outputs)

        // Independent mutations cannot be ordered by a spelling convention.
        // For each state, every successive user must follow the previous one
        // through a data dependency. The ordered initializer still accepts
        // an explicit program order when there is no such edge.
        for (i, node) in order.enumerated() { index[node.name] = i }
        func depends(_ node: Node, on source: String) -> Bool {
            guard let lower = index[source] else { return false }
            var stack = node.inputs
            var seen = Set<String>()
            while let input = stack.popLast() {
                if input == source { return true }
                // Earlier nodes cannot depend on the target. Avoid walking
                // the entire history again at every state update.
                if seen.insert(input).inserted, let i = index[input], i > lower {
                    stack.append(contentsOf: order[i].inputs)
                }
            }
            return false
        }
        var needed = Set(outputs)
        var next = [String: Node]()
        for node in order.reversed() {
            if let state = node.state {
                if let later = next[state] {
                    try require(depends(later, on: node.name), "ambiguous access to state \(state)")
                }
                next[state] = node
                needed.insert(node.name)
            }
            if needed.contains(node.name) { needed.formUnion(node.inputs) }
        }
        if needed.count == order.count { return (all, all.shapes) }
        return (try Dataflow(order.filter { needed.contains($0.name) }, outputs: outputs), all.shapes)
    }

    /// Logical costs of a concrete invocation. Tensor storage excludes
    /// persistent weights, backend workspaces, copies and any aliasing.
    public struct Analysis: Sendable {
        public let shapes: [String: TensorShape]
        public let bytes: [String: Int]
        /// Includes the output before releasing inputs at their last use.
        public let liveBytes: [Int]
        public let peakBytes: Int
        /// Inputs have depth zero. State access also imposes ordering.
        public let depth: [String: Int]
        /// Number of distinct consumer nodes, excluding public output bindings.
        public let fanOut: [String: Int]
        public let operationCounts: [String: Int]
        /// Dense projection and attention MACs before masking or tiling.
        /// Elementwise work contributes no MACs. Opaque regions have no entry.
        public let multiplyAccumulates: [String: Int]
    }

    /// Dynamic inputs and opaque region results need concrete dimensions.
    /// Other shapes are derived by the original operator rules. Supplying
    /// an intermediate specialization adds a constraint and cannot override
    /// a conflicting shape inferred from an upstream value.
    public func analyze(specializations: [String: [Int]] = [:]) throws -> Analysis {
        try require(
            specializations.keys.allSatisfy { shapes[$0] != nil }, "specialization of unknown tensor")
        let concrete = try specializedShapes(specializations)
        var bytes = [String: Int](), liveBytes = [Int](), live = 0
        var releases = [Int: Int]()
        var depth = [String: Int](), previous = [String: Int](), fanOut = [String: Int]()
        var counts = [String: Int](), macs = [String: Int]()
        for (i, node) in nodes.enumerated() {
            let name = node.name
            guard let shape = concrete[name], let end = lastUse[name] else {
                throw AdaptiveError("unresolved graph value \(name)")
            }
            let size = try shape.bytes(at: specializations[name])
            bytes[name] = size
            try require(size <= Int.max - live, "live size overflow")
            live += size
            liveBytes.append(live)
            releases[end, default: 0] += size
            live -= releases[i, default: 0]

            var level = 0
            fanOut[name] = 0
            for input in Set(node.inputs) {
                fanOut[input, default: 0] += 1
                level = max(level, (depth[input] ?? 0) + 1)
            }
            if let state = node.state {
                if let prior = previous[state] { level = max(level, prior + 1) }
                previous[state] = level
            }
            depth[name] = level
            counts[node.operation.kind, default: 0] += 1
            switch node.operation {
            case .mixture(_, let perRow):
                macs[name] = try product(Array(shape.dimensions.dropLast()) + [perRow])
            case .linear:
                guard let width = concrete[node.inputs[0]]?.dimensions.last else {
                    throw AdaptiveError("missing projection width")
                }
                macs[name] = try product(shape.dimensions + [width])
            case .recurrent(let layer):
                guard let width = concrete[node.inputs[0]]?.dimensions.last, width <= Int.max - layer.hiddenSize
                else { throw AdaptiveError("missing recurrent input width") }
                macs[name] = try product(shape.dimensions + [width + layer.hiddenSize, layer.gates])
            case .spatial(let window):
                if case .grouped(_, let groups, _) = window.operation,
                    let width = concrete[node.inputs[0]]?.dimensions.last
                {
                    macs[name] = try product(shape.dimensions + [width / groups, window.area])
                } else { macs[name] = 0 }
            case .convolution(let conv, _):
                guard let width = concrete[node.inputs[0]]?.dimensions.last else {
                    throw AdaptiveError("missing temporal convolution width")
                }
                macs[name] = try product(shape.dimensions + [width / conv.groups, conv.taps])
            case .attention:
                guard let keys = concrete[node.inputs[1]]?.dimensions, keys.count >= 2 else {
                    throw AdaptiveError("missing key length")
                }
                // QK and PV each use one MAC per query element and key.
                macs[name] = try product(shape.dimensions + [keys[keys.count - 2], 2])
            case .region: break
            default: macs[name] = 0
            }
        }
        return Analysis(
            shapes: concrete, bytes: bytes, liveBytes: liveBytes, peakBytes: liveBytes.max() ?? 0,
            depth: depth, fanOut: fanOut, operationCounts: counts, multiplyAccumulates: macs)
    }

    private func specializedShapes(_ specializations: [String: [Int]]) throws -> [String: TensorShape] {
        if specializations.isEmpty { return shapes }
        let resolved = try nodes.map { node -> Node in
            let operation: Operation
            switch node.operation {
            case .input(let shape), .region(let shape):
                let dimensions = specializations[node.name] ?? shape.dimensions
                _ = try shape.bytes(at: dimensions)
                let concrete = try TensorShape(dimensions, shape.precision, layout: shape.layout)
                if case .input = node.operation { operation = .input(concrete) }
                else { operation = .region(concrete) }
            default: return node
            }
            return Node(
                node.name, operation, inputs: node.inputs, state: node.state, mayTransfer: node.mayTransfer)
        }
        return try Dataflow(resolved, outputs: outputs).shapes
    }
}

extension Dataflow.Operation {
    public var kind: String {
        switch self {
        case .input: "input"
        case .linear: "linear"
        case .mixture: "moe"
        case .gather: "gather"
        case .convolution: "conv1d"
        case .spatial(let window): window.name
        case .recurrent(let layer): layer.kind.rawValue
        case .activation: "activation"
        case .residual: "residual"
        case .multiply: "multiply"
        case .concatenate: "concatenate"
        case .broadcast: "broadcast"
        case .reduceChannels: "reduceChannels"
        case .slice: "slice"
        case .attention: "attention"
        case .region: "region"
        }
    }
}
