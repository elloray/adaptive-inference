import CoreAI

/// Mutable buffers and initial zeroes require a concrete binding before
/// the first call. Output-backed slots may resolve after a successful call.
enum ProgramDimensions {
    static func template(_ shapes: [[Int]], with declared: [Int]?) throws -> [Int] {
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
        return result
    }

    static func unify(_ shapes: [[Int]], with declared: [Int]?) throws -> [Int] {
        let result = try template(shapes, with: declared)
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
        guard resolved.minimumByteCount <= Int(Int32.max) else { throw AdmissionFailure.insufficientMemory }
        return resolved
    }
}

/// Keep each program's resolved ports and actual padded reservation
/// together. A different preference can require a different byte count.
struct ProgramPlacement: Sendable {
    let owner: Program
    let fixed: ColdStartEstimate.StateCost
    let binding: ProgramStateBinding
    let inputExtents: ProgramInputExtents
    let native, zeroed: [String: NDArrayDescriptor]
    let deferred: [String: ProgramCarryPort]
    private(set) var carry: [String: NDArrayDescriptor]
    private(set) var live = ProgramCarryLayout()
    var cost: ColdStartEstimate.StateCost {
        guard !deferred.isEmpty else { return fixed }
        return .init(
            owner: fixed.owner, capacity: nil, stateBytes: fixed.stateBytes + live.bytes,
            kvBytes: nil, kvReadBytes: nil, kvWriteBytes: nil, nativeBytes: fixed.nativeBytes,
            feedbackBytes: (fixed.feedbackBytes ?? 0) + live.feedback,
            retainedBytes: (fixed.retainedBytes ?? 0) + live.retained, decodeSteps: nil,
            unresolvedSlots: deferred.count - live.shapes.count)
    }
    var preference: Preference { owner.preference }
    var bytes: Int { cost.stateBytes }

    init(owner: Program, contract c: SequenceSession.Contract) throws {
        guard let first = owner.descriptors[c.prefill], let next = owner.descriptors[c.decode],
            c.limit > 0, Set(first.stateNames) == c.native, Set(next.stateNames) == c.native,
            Set(c.promptLinks.keys).isSubset(of: c.links.keys),
            Set(c.links.values).count == c.links.count,
            c.hiddenPrompt.count == c.links.count + c.retained.count,
            c.zeroed.isSubset(of: c.links.keys), Set(c.links.keys).isDisjoint(with: c.retained.keys),
            c.native.isDisjoint(with: c.links.keys), c.native.isDisjoint(with: c.retained.keys),
            Set(c.stateShapes.keys).isSubset(of: c.native.union(c.links.keys).union(c.retained.keys))
        else { throw AdaptiveError("incompatible session contract") }

        let binding = try owner.interface.map {
            try ProgramStateBinding(c, in: $0, facts: owner.facts)
        } ?? ProgramStateBinding()
        self.binding = binding
        var extent = 0
        func array(_ descriptor: InferenceValue.Descriptor?) throws -> NDArrayDescriptor {
            guard case .ndArray(let d) = descriptor else { throw AdaptiveError("expected state tensor") }
            return d
        }
        func resolve(_ key: String, _ ports: [NDArrayDescriptor]) throws -> [NDArrayDescriptor] {
            guard let first = ports.first, ports.allSatisfy({ $0.scalarType == first.scalarType }) else {
                throw AdaptiveError("incompatible state scalar type")
            }
            let shape = try ProgramDimensions.unify(
                ports.map(\.shape), with: c.stateShapes[key] ?? binding.shapes[key])
            let concrete = try ports.map { try ProgramDimensions.resolve($0, shape: shape) }
            guard let maximum = concrete.map(\.minimumByteCount).max(),
                concrete.allSatisfy({ $0.minimumByteCount > 0 }), maximum <= Int.max - extent else {
                throw AdaptiveError("expected bounded recurrent buffers")
            }
            extent += maximum
            return concrete
        }

        var delayed = [String: ProgramCarryPort]()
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
                array(next.inputDescriptor(of: input)), array(first.outputDescriptor(of: c.promptLinks[input] ?? output)),
                array(next.outputDescriptor(of: output)),
            ]
            let initial = c.zeroed.contains(input) ? try array(first.inputDescriptor(of: input)) : nil
            if c.stateShapes[input] == nil, initial?.hasDynamicShape != true,
                let port = try ProgramCarryPort(input: ports[0], prompt: ports[1], update: ports[2]) {
                if let initial {
                    guard initial.scalarType == port.input.scalarType, initial.minimumByteCount > 0 else {
                        throw AdaptiveError("invalid initial feedback input")
                    }
                    seed[input] = initial
                }
                delayed[input] = port
                continue
            }
            if let initial { ports.append(initial) }
            let resolved = try resolve(input, ports)
            targets[input] = resolved[0]
            if c.zeroed.contains(input) { seed[input] = resolved.last }
        }
        let feedback = extent - nativeBytes
        for (input, output) in c.retained {
            let target = try array(next.inputDescriptor(of: input))
            let initial = try array(first.outputDescriptor(of: output))
            if c.stateShapes[input] == nil, let port = try ProgramCarryPort(input: target, prompt: initial) {
                delayed[input] = port
                continue
            }
            let ports = try resolve(input, [target, initial])
            targets[input] = ports[0]
        }
        self.owner = owner
        native = states
        inputExtents = try ProgramInputExtents(states: states.mapValues(\.shape), facts: owner.facts)
        carry = targets
        zeroed = seed
        deferred = delayed
        fixed = .init(
            owner: .coreAI(owner.preference), capacity: nil, stateBytes: extent, kvBytes: nil,
            kvReadBytes: nil, kvWriteBytes: nil, nativeBytes: nativeBytes,
            feedbackBytes: feedback, retainedBytes: extent - nativeBytes - feedback, decodeSteps: nil)
    }

    var deferredSeedBytes: Int {
        get throws {
            var bytes = 0
            for (name, spec) in zeroed where deferred[name] != nil {
                guard spec.minimumByteCount <= Int.max - bytes else { throw AdmissionFailure.insufficientMemory }
                bytes += spec.minimumByteCount
            }
            return bytes
        }
    }

    /// Rebuild the input descriptors from the logical extents for this
    /// particular preference. Never transplant source strides or padding.
    func resolving(
        _ shapes: [String: [Int]], decoding: Bool, previous: ProgramCarryLayout? = nil,
        values: [String: NDArray]? = nil
    ) throws -> Self {
        guard shapes.count == deferred.count else { throw AdaptiveError("incomplete feedback geometry") }
        guard !deferred.isEmpty else { return self }
        var result = self
        var next = ProgramCarryLayout()
        next.decoding = decoding
        for (name, spec) in deferred {
            guard let shape = shapes[name] else { throw AdmissionFailure.unavailable }
            let d = try next.bind(
                spec, named: name, shape: shape, previous: previous, value: values?[name],
                limit: Int.max - fixed.stateBytes)
            result.carry[name] = d
        }
        result.live = next
        return result
    }

    func validate(_ value: NDArray, for input: String) throws {
        guard let target = carry[input], value.shape == target.shape, value.scalarType == target.scalarType else {
            throw AdaptiveError("recurrent output does not fit its declared state slot")
        }
    }
}
