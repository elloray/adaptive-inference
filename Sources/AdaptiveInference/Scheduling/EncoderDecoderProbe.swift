import CoreAI
import Foundation

private extension TensorProgram {
    /// Reconstruct the public layout so timed probes include real input
    /// binding, integer conversion, state writes and output publication.
    func generatedFeatures(_ x: Matrix) throws -> NDArray {
        if let image {
            return try NDArray(x.transpose().elements, [1, x.columns, image.height, image.width])
        }
        let shape = batched ? [1] : []
        if channelsFirst { return try NDArray(x.transpose().elements, shape + [x.columns, x.rows]) }
        return try NDArray(x.elements, shape + [x.rows, x.columns])
    }

    func generatedPorts(rows: Int, pass: Int) throws -> [String: NDArray] {
        let x = try probe(rows: rows, pass: pass)
        var column = 0, ports = [String: NDArray]()
        for port in inputs {
            if let type = port.indexType {
                guard let mapping = indexMappings[port.name] else {
                    throw AdaptiveError("missing encoder index domain")
                }
                let domain = mapping.domain
                let indices = (0..<rows).map { row in
                    (row + pass).isMultiple(of: 2) ? domain.lower : domain.upper
                }
                let dims = batched ? [1, rows] : [rows]
                if type == .int32 {
                    let values = try indices.map { i -> Int32 in
                        guard let value = Int32(exactly: i) else { throw AdaptiveError("invalid encoder index range") }
                        return value
                    }
                    ports[port.name] = try NDArray(values, dims)
                } else {
                    ports[port.name] = try NDArray(indices, dims)
                }
                column += mapping.transforms.count
            } else {
                let slice = TensorProgram.Step.Kernel.slice(start: column, count: port.width)
                ports[port.name] = try generatedFeatures(slice.evaluate([x], weights: [:]))
                column += port.width
            }
        }
        return ports
    }
}

extension EncoderDecoder {
    func generated(_ shape: Shape, pass: Int) throws -> FunctionInput {
        let source = try encoder.program.generatedPorts(rows: shape.source, pass: pass)
        func queries(_ rows: Int, seed: Int) throws -> NDArray? {
            guard rows > 0 else { return nil }
            let x = try decoder.program.probe(rows: rows, pass: seed)
            return try decoder.program.generatedFeatures(x)
        }
        return try .encoderDecoder(
            source: source, prompt: queries(shape.prompt, seed: pass + 2),
            continuation: queries(shape.sequence.expectedSteps, seed: pass + 11))
    }
}

extension EncoderDecoderBinding {
    /// The intermediate check is deliberately outside timed runs. In
    /// particular a saturating decoder must not hide a broken encoder.
    func check(_ input: EncoderDecoder.Inputs, against truth: (features: Matrix, output: Matrix)) async throws {
        let result = try await run(input, inspecting: true)
        guard let features = result.features, try features.worstRowError(to: truth.features) < 0.005,
            try result.output.worstRowError(to: truth.output) < 0.005 else {
            throw AdaptiveError("encoder features or decoder rows disagree with host")
        }
    }
}
