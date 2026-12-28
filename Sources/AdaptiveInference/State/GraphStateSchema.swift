import Foundation

/// A forward graph is also a streaming program only if appending rows
/// cannot change any earlier output. Slots are derived from live operators,
/// never from layer names, a presumed model family, or weight dimensions alone.
public struct GraphStateSchema: Encodable, Sendable, Equatable {
    public enum Storage: String, Encodable, Sendable { case pagedCPU, privateMetal }
    public struct Slot: Encodable, Equatable, Sendable {
        public enum Kind: String, Encodable, Sendable { case keyValue, runningSum, position, convolutionHistory, recurrent }
        public let node: String
        public let kind: Kind
        /// Width of one K or V row, accumulator, recurrent state or rotary head.
        public let channels: Int
        public let attention: Attention?
        /// Maximum visible keys, including the current position. Nil for full attention.
        public let window: Int?
        public let ports: TensorProgram.CachePorts?
        public let recurrentPorts: TensorProgram.RecurrentPorts?
        /// Number of prior inputs that can affect a future convolution.
        public let historyRows: Int

        init(
            node: String, kind: Kind, channels: Int, attention: Attention?, window: Int? = nil,
            historyRows: Int = 0, ports: TensorProgram.CachePorts? = nil,
            recurrentPorts: TensorProgram.RecurrentPorts? = nil
        ) {
            self.node = node
            self.kind = kind
            self.channels = channels
            self.attention = attention
            self.window = window
            self.ports = ports
            self.recurrentPorts = recurrentPorts
            self.historyRows = historyRows
        }
    }

    public let slots: [Slot]
    /// Independent of sliding KV capacity. Absolute positions never wrap.
    public let positionLimit: Int?
    public var cacheCount: Int { slots.filter { $0.kind == .keyValue }.count }

    static func pageSize(for capacity: Int) -> Int { min(16, capacity) }

    /// Include both K and V, all groups (not all query heads), unused page
    /// tails and non-KV accumulators. Excludes driver bookkeeping and scratch.
    public func bytes(capacity: Int, storage: Storage) throws -> Int {
        try footprint(capacity: capacity, storage: storage).total
    }

    func footprint(capacity: Int, storage: Storage) throws -> (total: Int, kv: Int, largest: Int) {
        try require(capacity > 0 && capacity <= (positionLimit ?? Int.max), "invalid state capacity")
        var total = 0, kv = 0, largest = 0
        for slot in slots {
            let bytes: Int
            switch slot.kind {
            case .keyValue:
                let span = min(slot.window ?? capacity, capacity)
                let page = storage == .pagedCPU ? Self.pageSize(for: span) : 1
                let rows = try product([(span - 1) / page + 1, page])
                bytes = try product([rows, slot.channels, 2, MemoryLayout<Float>.stride])
            case .runningSum, .recurrent: bytes = try product([slot.channels, MemoryLayout<Float>.stride])
            case .convolutionHistory:
                bytes = try product([min(slot.historyRows, capacity), slot.channels, MemoryLayout<Float>.stride])
            case .position: continue  // the session's shared token cursor
            }
            try require(bytes <= Int.max - total, "state size overflow")
            total += bytes
            if slot.kind == .keyValue { kv += bytes }
            largest = max(largest, bytes)
        }
        return (total, kv, largest)
    }

    init?(
        steps: [TensorProgram.Step], graph: Dataflow, cachePorts: [String: TensorProgram.CachePorts],
        recurrentPorts: [String: TensorProgram.RecurrentPorts], positionLimit: Int?
    ) {
        self.positionLimit = positionLimit
        var result = [Slot]()
        for step in steps {
            switch step.kernel {
            case .attention(let g, let causal, let window):
                guard causal else { return nil }
                result.append(Slot(
                    node: step.name, kind: .keyValue, channels: g.kvWidth, attention: g, window: window,
                    ports: cachePorts[step.name]))
            case .convolution(let conv, _):
                guard conv.right == 0, let width = graph.shapes[step.inputs[0]]?.dimensions.last
                else { return nil }
                if conv.left > 0 {
                    result.append(Slot(
                        node: step.name, kind: .convolutionHistory, channels: width, attention: nil,
                        historyRows: conv.left))
                }
            case .recurrent(let layer):
                result.append(Slot(
                    node: step.name, kind: .recurrent, channels: layer.stateWidth, attention: nil,
                    recurrentPorts: recurrentPorts[step.name]))
            case .cumulativeSum:
                guard let size = graph.shapes[step.name]?.dimensions.last else { return nil }
                result.append(Slot(node: step.name, kind: .runningSum, channels: size, attention: nil))
            case .rotaryTable(let table):
                result.append(Slot(node: step.name, kind: .position, channels: table.headWidth, attention: nil))
            case .rotary(let width, _):
                result.append(Slot(node: step.name, kind: .position, channels: width, attention: nil))
            case .spatial: return nil
            case .mixture, .reduce, .function, .gather, .projection, .bias, .silu, .relu, .sigmoid, .softmax, .identity, .unary, .leakyRelu,
                .add, .multiply, .binary, .channel, .concatenate, .mean, .slice, .normalize:
                // All dependencies are confined to the same row. This list
                // is exhaustive so a new operator must declare its semantics.
                continue
            }
        }
        guard !result.isEmpty else { return nil }
        slots = result
    }

    /// Mark writers only after pruning. A dead causal branch is not a
    /// reason to allocate state. Rotary nodes read the common cursor.
    func annotate(_ graph: Dataflow) throws -> Dataflow {
        let written = Set(slots.filter { $0.kind != .position }.map(\.node))
        if written.isEmpty { return graph }
        let nodes = graph.nodes.map { node in
            guard written.contains(node.name) else { return node }
            return Dataflow.Node(
                node.name, node.operation, inputs: node.inputs, state: node.name, mayTransfer: node.mayTransfer)
        }
        return try Dataflow(nodes, outputs: graph.outputs)
    }
}

extension TensorProgram.Step.Kernel {
    var requiresCursor: Bool {
        switch self {
        case .attention(_, causal: true, window: _), .cumulativeSum, .rotary, .rotaryTable, .recurrent: true
        case .convolution(let conv, _): conv.left > 0
        default: false
        }
    }
}
