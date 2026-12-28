import CoreAI
import Foundation

public extension TensorProgram {
    struct Input: Hashable, Codable, Sendable {
        public enum IndexType: String, Codable, Sendable { case int32, int64 }
        public let name: String
        public let width: Int
        /// An index port drops the trailing singleton channel in the public ABI.
        public let indexType: IndexType?

        public init(_ name: String, width: Int) {
            self.name = name
            self.width = width
            indexType = nil
        }

        public init(_ name: String, indices type: IndexType) {
            self.name = name
            width = 1
            indexType = type
        }
    }

    /// The public tensor names folded into a single, session-owned KV slot.
    struct CachePorts: Encodable, Equatable, Sendable {
        public let pastKey, pastValue, presentKey, presentValue: String
    }

    /// A proven one-to-one recurrent feedback pair. Only LSTM has cell ports.
    struct RecurrentPorts: Encodable, Equatable, Sendable {
        public let initialHidden, finalHidden: String
        public let initialCell, finalCell: String?
    }

    /// Fixed-size NCHW inputs and output. Spatial kernels require this geometry.
    init(image: ImageShape, inputs: [Input], steps: [Step], weights: [String: Matrix], output: String) throws {
        try self.init(
            ports: inputs, rows: image.pixels, batched: true, channelsFirst: true, outputChannelsFirst: true,
            steps: steps, weights: weights, output: output, cachePorts: [:], image: image)
    }

    /// The inputs must describe synchronous rows. The packed channel order
    /// follows declaration order and never depends on Dictionary iteration.
    init(
        inputs: [Input], rows: Int? = nil, batched: Bool = false,
        channelsFirst: Bool = false, outputChannelsFirst: Bool? = nil,
        steps: [Step], weights: [String: Matrix], output: String
    ) throws {
        try self.init(
            ports: inputs, rows: rows, batched: batched, channelsFirst: channelsFirst,
            outputChannelsFirst: outputChannelsFirst ?? channelsFirst, steps: steps,
            weights: weights, output: output, cachePorts: [:])
    }
}

extension TensorProgram {
    init(
        ports: [Input], rows: Int?, batched: Bool, channelsFirst: Bool, outputChannelsFirst: Bool,
        steps: [Step], weights: [String: Matrix], output: String, cachePorts: [String: CachePorts],
        recurrentPorts: [String: RecurrentPorts] = [:], image: ImageShape? = nil,
        translations: [String: IndexTranslation] = [:]
    ) throws {
        let names = Set(ports.map(\.name))
        guard let first = ports.first, names.count == ports.count, ports.count <= 32,
            !names.contains(""), !steps.isEmpty, !steps.contains(where: { names.contains($0.name) }),
            ports.allSatisfy({ (1...65536).contains($0.width) })
        else { throw AdaptiveError("invalid input port declarations") }
        let total = ports.reduce(0) { $0 + $1.width }
        try require(total <= 65536, "combined input is too wide")
        let lookup = try Self.gatherInputs(
            ports, steps: steps, weights: weights, output: output, translations: translations)
        let bounds = lookup.bounds
        try require(bounds.isEmpty || !channelsFirst, "index inputs require time-major rows")
        var lowered = lookup.steps
        if ports.count > 1 {
            var reserved = Set(steps.map(\.name)).union(names)
            reserved.formUnion(steps.flatMap(\.inputs))
            // A reference to the canonical input must not bypass the public
            // interface and gain access to all the other packed channels.
            try require(
                names.contains("input") || !steps.contains { $0.inputs.contains("input") },
                "undeclared packed input")
            var slices = [Step](), aliases = [String: String]()
            var offset = 0, serial = 0
            for port in ports {
                var id: String
                repeat {
                    id = "port_\(serial)"
                    serial += 1
                } while !reserved.insert(id).inserted
                aliases[port.name] = id
                slices.append(Step(id, .slice(start: offset, count: port.width), inputs: ["input"]))
                offset += port.width
            }
            lowered = slices + lookup.steps.map { step in
                Step(step.name, step.kernel, inputs: step.inputs.map { aliases[$0] ?? $0 })
            }
        }
        try self.init(
            input: ports.count == 1 ? first.name : "input", inputWidth: total, rows: rows, batched: batched,
            channelsFirst: channelsFirst, outputChannelsFirst: outputChannelsFirst,
            steps: lowered, weights: weights, output: output, preserveOrder: false,
            ports: ports, indexBounds: bounds, indexMappings: lookup.mappings, cachePorts: cachePorts, recurrentPorts: recurrentPorts, image: image)
    }

    func checkedRows(_ tensors: [String: NDArray], limit: Int) throws -> Int {
        try require(tensors.count == inputs.count, "unexpected graph input names")
        var count: Int?
        for port in inputs {
            guard let x = tensors[port.name] else { throw AdaptiveError("missing graph input \(port.name)") }
            let n: Int
            if let type = port.indexType {
                let shape = x.shape
                guard shape.count == (batched ? 2 : 1), !batched || shape[0] == 1,
                    x.scalarType == (type == .int32 ? .int32 : .int64), let length = shape.last,
                    length > 0, length <= limit, rows == nil || rows == length
                else { throw AdaptiveError("invalid index shape or integer type") }
                n = length
            } else {
                n = try checkedRows(x, limit: limit, width: port.width)
            }
            try require(count == nil || count == n, "graph inputs have different sequence lengths")
            count = n
        }
        guard let count else { throw AdaptiveError("empty graph input") }
        return count
    }

    func matrix(_ tensors: [String: NDArray], limit: Int) throws -> Matrix {
        let n = try checkedRows(tensors, limit: limit)
        if inputs.count == 1, inputs[0].indexType == nil {
            return try matrix(tensors.tensor(inputs[0].name), limit: limit)
        }
        let values = try inputs.map { port -> Matrix in
            let x = try tensors.tensor(port.name)
            if let type = port.indexType {
                guard let mapping = indexMappings[port.name] else { throw AdaptiveError("missing gather bound") }
                return try Matrix.indices(x, type: type, mapping: mapping)
            }
            let data = try x.values(Float.self)
            if channelsFirst { return try Matrix(rows: port.width, columns: n, data).transpose() }
            return try Matrix(rows: n, columns: port.width, data)
        }
        if values.count == 1 { return values[0] }
        return try Matrix.concatenateChannels(values)
    }
}
