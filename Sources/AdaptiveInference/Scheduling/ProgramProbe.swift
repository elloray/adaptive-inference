import CoreAI
import Foundation

/// Derive only dense floating inputs from the ABI. A public integer ID,
/// length or mask has no inferable domain. Never fill it with guesses.
/// No application tensor, output or byte string is accepted here.
struct ProgramProbe {
    private struct Port {
        let key: String
        let dimensions: [Int]
        let count: Int
        let half: Bool
    }
    private let entry: String
    private let ports: [Port]

    init(model: CoreWorkload, key: RequestClass) throws {
        let program = try model.stateOwner()
        let dimensions = key.shape
        guard dimensions.count <= 4096, key.expectedSteps <= 32 else { throw AdmissionFailure.unavailable }
        var offset = 0, remaining = 1 << 20
        var ports = [Port]()
        func append(_ name: String, _ prefix: String, _ names: [String]) throws {
            guard let d = program.descriptors[name] else { throw AdmissionFailure.unavailable }
            for input in names {
                guard case .ndArray(let port) = d.inputDescriptor(of: input),
                    port.scalarType == .float32 || port.scalarType == .float16,
                    offset < dimensions.count, dimensions[offset] == port.shape.count + 1,
                    port.shape.count < dimensions.count - offset else { throw AdmissionFailure.unavailable }
                let end = offset + 1 + port.shape.count
                let shape = Array(dimensions[(offset + 1)..<end])
                guard zip(port.shape, shape).allSatisfy({ $0 < 0 || $0 == $1 }) else {
                    throw AdmissionFailure.unavailable
                }
                let n = try product(shape)
                guard n <= remaining else { throw AdmissionFailure.insufficientMemory }
                remaining -= n
                ports.append(Port(key: prefix + input, dimensions: shape, count: n, half: port.scalarType == .float16))
                offset = end
            }
            for name in d.outputNames {
                guard case .ndArray(let port) = d.outputDescriptor(of: name),
                    !port.hasDynamicShape, port.minimumByteCount > 0 else { throw AdmissionFailure.unavailable }
                let n = try product(port.shape)
                guard n <= remaining else { throw AdmissionFailure.insufficientMemory }
                remaining -= n
            }
        }
        if key.phase == NativeSequence.phase, let c = model.sequenceContract {
            guard let first = program.descriptors[c.prefill], let next = program.descriptors[c.decode] else {
                throw AdmissionFailure.unavailable
            }
            entry = NativeSequence.prefix + String(key.expectedSteps)
            try append(c.prefill, "prefill/", first.inputNames.filter { !c.zeroed.contains($0) }.sorted())
            let owned = Set(c.links.keys).union(c.retained.keys)
            let names = next.inputNames.filter { !owned.contains($0) }.sorted()
            for step in 0..<key.expectedSteps { try append(c.decode, "decode/\(step)/", names) }
        } else {
            guard key.phase.hasPrefix("function/") else { throw AdmissionFailure.unavailable }
            let name = String(key.phase.dropFirst("function/".count))
            guard let spec = model.summary.entries.first(where: { $0.name == name }), spec.states.isEmpty else {
                throw AdmissionFailure.unavailable
            }
            entry = name
            try append(name, "", name == model.composedEntry ? spec.inputs.sorted() : spec.inputs)
        }
        guard !ports.isEmpty, offset == dimensions.count else { throw AdmissionFailure.unavailable }
        self.ports = ports
    }

    func input(pass: Int) throws -> FunctionInput {
        var seed = UInt64(pass + 1) &* 61_427
        var bindings = [String: NDArray]()
        for port in ports {
            try Task.checkCancellation()
            var data = [Float]()
            data.reserveCapacity(port.count)
            for _ in 0..<port.count {
                seed = seed &* 6_364_136_223_846_793_005 &+ 1
                let value = Float(seed >> 40) / 16_777_216
                data.append(pass.isMultiple(of: 2) ? value * 2 - 1 : (value + 0.125) * 0.25)
            }
            bindings[port.key] = try port.half
                ? NDArray(data.map { Float16($0) }, port.dimensions) : NDArray(data, port.dimensions)
        }
        return FunctionInput(entry, bindings)
    }
}
