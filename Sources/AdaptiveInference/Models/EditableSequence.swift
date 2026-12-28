import CoreAI
import Foundation

public extension FunctionInput {
    /// A complete streaming request. The continuation supplies one input row
    /// per decode. Outputs have prompt rows first, then one row per append.
    static func sequence(prompt: NDArray, continuation: NDArray? = nil) -> Self {
        var tensors = ["prompt": prompt]
        tensors["continuation"] = continuation
        return Self(StreamCompiler.phase, tensors)
    }

    static func sequence(prompt: [String: NDArray], continuation: [String: NDArray]? = nil) -> Self {
        var tensors = [String: NDArray]()
        for (name, value) in prompt { tensors["prompt/" + name] = value }
        for (name, value) in continuation ?? [:] { tensors["continuation/" + name] = value }
        return Self(StreamCompiler.phase, tensors)
    }
}

extension TensorProgram {
    func checkedRows(_ x: NDArray, limit: Int, width: Int? = nil) throws -> Int {
        let shape = x.shape
        if let image {
            try require(
                x.scalarType == .float32 && shape == [1, width ?? inputWidth, image.height, image.width]
                    && image.pixels <= limit, "invalid NCHW input")
            return image.pixels
        }
        guard x.scalarType == .float32, shape.count == (batched ? 3 : 2),
            !batched || shape[0] == 1, shape[channelsFirst ? 1 : shape.count - 1] == (width ?? inputWidth)
        else { throw AdaptiveError("invalid graph input shape or dtype") }
        let n = shape[channelsFirst ? 2 : shape.count - 2]
        try require(n > 0 && n <= limit && (rows == nil || rows == n), "invalid graph row count")
        return n
    }

    func matrix(_ x: NDArray, limit: Int) throws -> Matrix {
        let n = try checkedRows(x, limit: limit)
        if channelsFirst { return try Matrix(rows: inputWidth, columns: n, x.values(Float.self)).transpose() }
        return try Matrix(rows: n, columns: inputWidth, x.values(Float.self))
    }

    func array(_ x: Matrix) throws -> NDArray {
        if let image {
            try require(x.rows == image.pixels, "invalid image result size")
            return try NDArray(x.transpose().elements, [1, x.columns, image.height, image.width])
        }
        if outputChannelsFirst { return try NDArray(x.transpose().elements, [1, x.columns, x.rows]) }
        return try NDArray(x.elements, (batched ? [1] : []) + [x.rows, x.columns])
    }

    func outputMatrix(_ x: NDArray, width: Int) throws -> Matrix {
        if let image {
            let count = try checkedRows(x, limit: image.pixels, width: width)
            return try Matrix(rows: width, columns: count, x.values(Float.self)).transpose()
        }
        let shape = x.shape
        guard x.scalarType == .float32, shape.count == (batched ? 3 : 2),
            !batched || shape[0] == 1, shape[outputChannelsFirst ? 1 : shape.count - 1] == width
        else { throw AdaptiveError("invalid graph output shape or dtype") }
        let count = shape[outputChannelsFirst ? 2 : shape.count - 2]
        let values = try x.values(Float.self)
        if outputChannelsFirst { return try Matrix(rows: width, columns: count, values).transpose() }
        return try Matrix(rows: count, columns: width, values)
    }
}

extension EditableModel {
    func ports(_ input: FunctionInput) throws -> ([String: NDArray], [String: NDArray]?) {
        let count = program.inputs.count
        guard input.entry == StreamCompiler.phase, input.tensors.count == count || input.tensors.count == 2 * count
        else { throw AdaptiveError("expected prompt and optional continuation inputs") }
        let hasSteps = input.tensors.count > count
        if count == 1, let x = input.tensors["prompt"] {
            let next = try hasSteps ? [program.input: input.tensors.tensor("continuation")] : nil
            return ([program.input: x], next)
        }
        var x = [String: NDArray](), y = [String: NDArray]()
        for port in program.inputs {
            x[port.name] = try input.tensors.tensor("prompt/" + port.name)
            if hasSteps { y[port.name] = try input.tensors.tensor("continuation/" + port.name) }
        }
        return (x, hasSteps ? y : nil)
    }

    func sequenceRequest(_ input: FunctionInput) throws -> RequestClass {
        guard let streaming, let limit = summary.maxCollectedRows else {
            throw AdaptiveError("expected a streamable graph")
        }
        let (x, y) = try ports(input)
        let length = try program.checkedRows(x, limit: limit)
        let steps = try y.map { try program.checkedRows($0, limit: limit - length) } ?? 0
        let key = RequestClass(StreamCompiler.phase, shape: [length, summary.inputWidth], expectedSteps: steps)
        try require(streaming.accepts(key), "unsupported streaming request")
        return key
    }

    private func split(_ input: FunctionInput, key: RequestClass) throws -> (Matrix, Matrix?) {
        guard try sequenceRequest(input) == key else { throw AdaptiveError("wrong stream specialization") }
        let (x, y) = try ports(input)
        // Validate the entire request, including finite values, before writing state.
        let prompt = try program.matrix(x, limit: key.shape[0])
        return (prompt, try y.map { try program.matrix($0, limit: key.expectedSteps) })
    }

    private func joined(_ input: FunctionInput, key: RequestClass) throws -> Matrix {
        let (p, c) = try split(input, key: key)
        guard let c else { return p }
        return try Matrix(rows: p.rows + c.rows, columns: p.columns, p.elements + c.elements)
    }

    func bindSequence(_ key: RequestClass, route: String, resources: Resources) async throws
        -> BoundRoute<FunctionInput, [String: NDArray]>
    {
        guard let streaming, key.phase == StreamCompiler.phase, streaming.accepts(key),
            let limit = summary.maxCollectedRows, key.shape[0] + key.expectedSteps <= limit
        else {
            throw AdmissionFailure.unavailable
        }
        let capacity = key.shape[0] + key.expectedSteps
        if route == StreamCompiler.recompute {
            guard capacity <= summary.maxRows else { throw AdmissionFailure.unavailable }
            // Bind every length once, outside measurement. Run all prefixes
            // from scratch, with no mutable state and no input retention.
            var steps = [BoundRoute<Matrix, TensorGraph.Output>]()
            for n in key.shape[0]...capacity {
                let request = RequestClass("forward", shape: [n, summary.inputWidth])
                steps.append(try await graph.bind(request, route: graph.baseline, resources: resources))
            }
            let prefixes = steps
            return BoundRoute(reportingSetupMS: 0) { input in
                let full = try self.joined(input, key: key)
                var traffic = TensorResidency()
                var values = [Float]()
                for (i, bound) in prefixes.enumerated() {
                    try Task.checkCancellation()
                    let prefix = try full.taking(0..<(key.shape[0] + i))
                    let prediction = try await bound.run(prefix)
                    traffic.record(prediction.residency)
                    let y = prediction.tensor
                    values.append(contentsOf: y.elements.suffix(i == 0 ? y.elements.count : y.columns))
                }
                let output = try Matrix(rows: capacity, columns: self.summary.outputWidth, values)
                return ([self.summary.output: try self.program.array(output)], traffic)
            }
        }
        let binding = try await streaming.bind(
            key, route: route, capacity: capacity, resources: resources, interface: .closed)
        return BoundRoute(reportingSetupMS: binding.setupMS) { input in
            let (prompt, continuation) = try self.split(input, key: key)
            let result = try await binding.runReporting(prompt, continuation: continuation)
            return ([self.summary.output: try self.program.array(result.output)], result.residency)
        }
    }

    /// Compute the entire causal graph once without a paged or ring cache.
    /// The baseline and every candidate are compared against this same control
    /// during qualification and after each timing round. This is separate
    /// from timing a repeated, growing-prefix recompute candidate.
    public func bindReference(_ request: RequestClass, resources: Resources) async throws
        -> BoundRoute<FunctionInput, [String: NDArray]>
    {
        if request.phase != StreamCompiler.phase {
            return try await bind(request, route: baseline, resources: resources)
        }
        guard let streaming, streaming.accepts(request), let limit = summary.maxCollectedRows,
            request.shape[0] + request.expectedSteps <= limit
        else { throw AdmissionFailure.unavailable }
        let total = request.shape[0] + request.expectedSteps
        let full = RequestClass("forward", shape: [total, summary.inputWidth])
        // Bound the all-rows control independently of the tiled deployment.
        // If it cannot be admitted, qualification must fail closed.
        let control = try await graph.bind(full, route: graph.baseline, resources: resources)
        return BoundRoute { input in
            let x = try self.joined(input, key: request)
            let y = try await control.run(x)
            return [self.summary.output: try self.program.array(y.tensor)]
        }
    }

    /// A large correct prompt must not mask a single bad continuation.
    func equivalent(_ output: [String: NDArray], _ reference: [String: NDArray]) throws -> Bool {
        guard output.count == 1, reference.count == 1,
            let result = output[summary.output], let expected = reference[summary.output],
            result.shape == expected.shape, result.scalarType == expected.scalarType
        else { return false }
        let actual = try program.outputMatrix(result, width: summary.outputWidth)
        let truth = try program.outputMatrix(expected, width: summary.outputWidth)
        return try actual.worstRowError(to: truth) < 0.005
    }
}

extension Matrix {
    func worstRowError(to reference: Matrix) throws -> Double {
        try require(rows == reference.rows && columns == reference.columns, "inconsistent reference shape")
        var maximum = 0.0
        for row in 0..<rows {
            let first = row * columns
            var delta = 0.0, norm = 0.0
            for i in first..<(first + columns) {
                let expected = Double(reference.elements[i]), d = Double(elements[i]) - expected
                delta += d * d
                norm += expected * expected
            }
            maximum = max(maximum, sqrt(delta) / max(1e-12, sqrt(norm)))
        }
        return maximum
    }
}
