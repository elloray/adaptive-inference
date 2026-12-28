import CoreAI

/// Resolve one logical state slot before any allocation or device work.
/// A dynamic axis must be fixed by another port or by the model's contract.
/// No output-dependent growth, implicit truncation or inferred KV order.
enum ProgramDimensions {
    static func unify(_ shapes: [[Int]], with declared: [Int]?) throws -> [Int] {
        guard let first = shapes.first, first.count <= 64 else {
            throw AdaptiveError("missing or unsupported state dimensions")
        }
        var result = declared ?? Array(repeating: -1, count: first.count)
        guard result.count == first.count, declared?.allSatisfy({ $0 > 0 }) ?? true else {
            throw AdaptiveError("invalid state shape declaration")
        }
        for shape in shapes {
            guard shape.count == result.count else { throw AdaptiveError("state rank mismatch") }
            for i in shape.indices where shape[i] >= 0 {
                guard shape[i] > 0, result[i] < 0 || result[i] == shape[i] else {
                    throw AdaptiveError("conflicting state dimensions")
                }
                result[i] = shape[i]
            }
        }
        guard result.allSatisfy({ $0 > 0 }) else {
            throw AdaptiveError("unresolved state dimensions, supply stateShapes")
        }
        _ = try product(result)
        return result
    }

    static func resolve(_ port: NDArrayDescriptor, shape: [Int]) throws -> NDArrayDescriptor {
        guard port.hasDynamicShape else {
            guard port.shape == shape else { throw AdaptiveError("incompatible state shape") }
            return port
        }
        // Validate rank, static axes and sizes before entering the nonthrowing
        // SDK resolver. Only dense scalar types have a known byte width here.
        guard port.interleaveLayout == nil, let width = port.scalarType.probeWidth,
            shape.count == port.shape.count, shape.count <= 64,
            zip(port.shape, shape).allSatisfy({ $1 > 0 && $1 <= Int(Int32.max) && ($0 < 0 || $0 == $1) })
        else { throw AdaptiveError("incompatible dynamic state descriptor") }
        let bytes = try product(shape + [width])
        guard bytes <= Int(Int32.max) else { throw AdmissionFailure.insufficientMemory }
        let resolved = port.resolvingDynamicDimensions(shape)
        guard !resolved.hasDynamicShape, resolved.shape == shape,
            resolved.scalarType == port.scalarType, resolved.minimumByteCount >= bytes
        else { throw AdaptiveError("unresolved dynamic state descriptor") }
        return resolved
    }
}

/// Keep each program's resolved ports and actual padded reservation
/// together. A different preference can require a different byte count.
struct ProgramPlacement: Sendable {
    let owner: Program
    let cost: ColdStartEstimate.StateCost
    let native, carry, zeroed: [String: NDArrayDescriptor]
    var preference: Preference { owner.preference }
    var bytes: Int { cost.stateBytes }

    init(owner: Program, contract c: SequenceSession.Contract) throws {
        guard let first = owner.descriptors[c.prefill], let next = owner.descriptors[c.decode],
            c.limit > 0, Set(first.stateNames) == c.native, Set(next.stateNames) == c.native,
            Set(c.links.values).union(c.retained.values).count == c.links.count + c.retained.count,
            c.zeroed.isSubset(of: c.links.keys), Set(c.links.keys).isDisjoint(with: c.retained.keys),
            c.native.isDisjoint(with: c.links.keys), c.native.isDisjoint(with: c.retained.keys),
            Set(c.stateShapes.keys).isSubset(of: c.native.union(c.links.keys).union(c.retained.keys))
        else { throw AdaptiveError("incompatible session contract") }

        var extent = 0
        func array(_ descriptor: InferenceValue.Descriptor?) throws -> NDArrayDescriptor {
            guard case .ndArray(let d) = descriptor else { throw AdaptiveError("expected state tensor") }
            return d
        }
        func resolve(_ key: String, _ ports: [NDArrayDescriptor]) throws -> [NDArrayDescriptor] {
            guard let first = ports.first, ports.allSatisfy({ $0.scalarType == first.scalarType }) else {
                throw AdaptiveError("incompatible state scalar type")
            }
            let shape = try ProgramDimensions.unify(ports.map(\.shape), with: c.stateShapes[key])
            let concrete = try ports.map { try ProgramDimensions.resolve($0, shape: shape) }
            guard let maximum = concrete.map(\.minimumByteCount).max(),
                concrete.allSatisfy({ $0.minimumByteCount > 0 }), maximum <= Int.max - extent else {
                throw AdaptiveError("expected bounded recurrent buffers")
            }
            extent += maximum
            return concrete
        }

        var states = [String: NDArrayDescriptor]()
        var targets = [String: NDArrayDescriptor]()
        var seed = [String: NDArrayDescriptor]()
        for key in c.native {
            let pair = try resolve(key, [
                array(first.stateDescriptor(of: key)), array(next.stateDescriptor(of: key)),
            ])
            guard pair[0] == pair[1] else { throw AdaptiveError("incompatible native state") }
            states[key] = pair[0]
        }
        let nativeBytes = extent
        for (input, output) in c.links {
            var ports = try [
                array(next.inputDescriptor(of: input)), array(first.outputDescriptor(of: output)),
                array(next.outputDescriptor(of: output)),
            ]
            if c.zeroed.contains(input) { ports.append(try array(first.inputDescriptor(of: input))) }
            let resolved = try resolve(input, ports)
            targets[input] = resolved[0]
            if c.zeroed.contains(input) { seed[input] = resolved.last }
        }
        let feedback = extent - nativeBytes
        for (input, output) in c.retained {
            let ports = try resolve(input, [
                array(next.inputDescriptor(of: input)), array(first.outputDescriptor(of: output)),
            ])
            targets[input] = ports[0]
        }
        self.owner = owner
        native = states
        carry = targets
        zeroed = seed
        cost = .init(
            owner: .coreAI(owner.preference), capacity: nil, stateBytes: extent, kvBytes: nil,
            kvReadBytes: nil, kvWriteBytes: nil, nativeBytes: nativeBytes,
            feedbackBytes: feedback, retainedBytes: extent - nativeBytes - feedback, decodeSteps: nil)
    }

    func validate(_ value: NDArray, for input: String) throws {
        guard let target = carry[input], value.shape == target.shape, value.scalarType == target.scalarType else {
            throw AdaptiveError("recurrent output does not fit its declared state slot")
        }
    }
}
