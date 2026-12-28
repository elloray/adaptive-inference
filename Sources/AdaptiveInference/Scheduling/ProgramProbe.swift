import CoreAI
import Foundation

/// A concrete request class plus observed output extents, never caller data.
/// Closed and interactive comparisons use the same generator and bounds.
struct ProgramProbe: Sendable {
    private struct Port: Sendable {
        let key: String
        let spec: ProgramTensor
        let pattern: IntegerPattern?

        func value(pass: Int, seed: inout UInt64) throws -> NDArray {
            let shape = spec.shape
            if let pattern {
                switch spec.type {
                case .bfloat16: return try pattern.bfloatTensor(shape: shape, seed: &seed)
                case .float16: return try pattern.tensor(Float16.self, shape: shape, seed: &seed)
                case .float32: return try pattern.tensor(Float.self, shape: shape, seed: &seed)
                case .int8: return try pattern.tensor(Int8.self, shape: shape, seed: &seed)
                case .int16: return try pattern.tensor(Int16.self, shape: shape, seed: &seed)
                case .int32: return try pattern.tensor(Int32.self, shape: shape, seed: &seed)
                case .int64: return try pattern.tensor(Int64.self, shape: shape, seed: &seed)
                case .uint8: return try pattern.tensor(UInt8.self, shape: shape, seed: &seed)
                case .uint16: return try pattern.tensor(UInt16.self, shape: shape, seed: &seed)
                case .uint32: return try pattern.tensor(UInt32.self, shape: shape, seed: &seed)
                case .uint64: return try pattern.tensor(UInt64.self, shape: shape, seed: &seed)
                default: throw AdmissionFailure.unavailable
                }
            }
            let count = try product(shape)
            var data = [Float]()
            data.reserveCapacity(count)
            for i in 0..<count {
                if i.isMultiple(of: 4096) { try Task.checkCancellation() }
                seed = seed &* 6_364_136_223_846_793_005 &+ 1
                let value = Float(seed >> 40) / 16_777_216
                data.append(pass.isMultiple(of: 2) ? value * 2 - 1 : (value + 0.125) * 0.25)
            }
            switch spec.type {
            case .bfloat16: return try NDArray(data.map { ProgramBFloat16(probe: $0) }, shape)
            case .float16: return try NDArray(data.map { Float16($0) }, shape)
            case .float32: return try NDArray(data, shape)
            default: throw AdmissionFailure.unavailable
            }
        }
    }

    private let entry: String
    private let ports: [Port]
    let response: ProgramResponse
    let hasIntegerInputs: Bool
    let inferredIntegerInputs: [String: ProgramIntegerInput]
    let dynamicOutputBytes: Int
    let workingBytes: Int

    init(
        model: CoreWorkload, key: RequestClass, observed: ProgramResponse? = nil,
        sequence: SequenceSession.Contract? = nil
    ) throws {
        let entry = String(key.phase.dropFirst("function/".count))
        let inputs = model.summary.entries.first { $0.name == entry }?.inputs ?? []
        try self.init(
            program: model.stateOwner(), key: key, observed: observed, sequence: sequence ?? model.sequenceContract,
            function: entry, names: entry == model.composedEntry ? inputs.sorted() : inputs,
            probes: model.probeRules, summary: model.summary)
    }

    init(
        program: Program, key: RequestClass, observed: ProgramResponse?, sequence: SequenceSession.Contract?,
        function: String, names: [String], probes: ProgramProbes, summary: ProgramSummary
    ) throws {
        let dimensions = key.shape
        guard dimensions.count <= 4096, (0...32).contains(key.expectedSteps) else {
            throw AdmissionFailure.unavailable
        }
        // Keep the full roles even when feedback inputs or outputs are
        // omitted from individual frames. Check the asset census once.
        let signatures = program.interface.flatMap { $0.matches(summary.entries) ? $0 : nil }
        let domains = signatures?.tokenDomains(facts: program.facts, operations: summary.operations) ?? [:]
        var evidence = [String: ProgramIntegerInput]()
        var offset = 0, remaining = ProgramResponse.maximumElements
        var ports = [Port](), outputs = [String: ProgramTensor]()
        var prompt = [String: [Int]]()
        var dynamicBytes = 0, working = 0
        func charge(_ spec: ProgramTensor) throws {
            let n = try product(spec.shape)
            guard spec.shape.count <= 64, n <= remaining else { throw AdmissionFailure.insufficientMemory }
            let bytes = try spec.bytes
            guard bytes <= ProgramResponse.maximumBytes - working else { throw AdmissionFailure.insufficientMemory }
            remaining -= n
            working += bytes
        }
        func append(
            _ name: String, _ prefix: String, _ names: [String],
            hidden: Set<String> = [], step: Int? = nil
        ) throws {
            guard let d = program.descriptors[name] else { throw AdmissionFailure.unavailable }
            var inputs = [String: ProgramTensor]()
            for input in names {
                guard case .ndArray(let port) = d.inputDescriptor(of: input),
                    offset < dimensions.count, dimensions[offset] == port.shape.count + 1,
                    port.shape.count < dimensions.count - offset else { throw AdmissionFailure.unavailable }
                let end = offset + 1 + port.shape.count
                let spec = ProgramTensor(shape: Array(dimensions[(offset + 1)..<end]), type: port.scalarType)
                guard spec.matches(port) else { throw AdmissionFailure.unavailable }
                try charge(spec)
                inputs[input] = spec
                offset = end
            }
            let shapes = inputs.mapValues(\.shape)
            if step == nil { prompt = shapes }
            var visible = [String: ProgramTensor]()
            for output in d.outputNames where !hidden.contains(output) {
                guard case .ndArray(let port) = d.outputDescriptor(of: output) else {
                    throw AdmissionFailure.unavailable
                }
                let key = prefix + output
                let spec: ProgramTensor
                if port.hasDynamicShape {
                    guard let resolved = observed?.ports[key], resolved.matches(port) else {
                        throw ProbeFailure.unknownOutput
                    }
                    spec = resolved
                } else {
                    spec = ProgramTensor(shape: port.shape, type: port.scalarType)
                }
                try charge(spec)
                if port.hasDynamicShape { dynamicBytes += try spec.bytes }
                outputs[key] = spec
                visible[output] = spec
            }
            let complete = signatures?.functions.count == 1 && hidden.isEmpty && d.stateNames.isEmpty
                && Set(names) == Set(d.inputNames) && Set(visible.keys) == Set(d.outputNames)
            let inferred = try ProgramIntegerInput.infer(
                operations: summary.operations, inputs: inputs, outputs: visible, complete: complete)
            let tokens = ProgramIntegerInput.confirmedTokens(
                declared: domains[name] ?? [:], facts: program.facts, operations: summary.operations,
                inputs: inputs, outputs: visible, complete: complete)
            for input in names {
                guard let spec = inputs[input] else { throw AdmissionFailure.unavailable }
                let pattern: IntegerPattern?
                if let rule = probes.rule(entry: name, input: input, step: step) {
                    pattern = try rule.resolve(shape: spec.shape, inputs: shapes, prompt: prompt, step: step)
                } else if spec.type.isProbeFloat {
                    pattern = nil
                } else if let proof = inferred[input] ?? tokens[input] {
                    pattern = proof.pattern
                    evidence[prefix + input] = proof
                } else {
                    throw ProbeFailure.unknownIntegerDomain
                }
                ports.append(Port(key: prefix + input, spec: spec, pattern: pattern))
            }
        }
        if key.phase == NativeSequence.phase, let c = sequence {
            guard let first = program.descriptors[c.prefill], let next = program.descriptors[c.decode],
                key.expectedSteps <= c.limit else { throw AdmissionFailure.unavailable }
            entry = NativeSequence.prefix + String(key.expectedSteps)
            let updates = Set(c.links.values)
            try append(
                c.prefill, "prefill/", first.inputNames.filter { !c.zeroed.contains($0) }.sorted(),
                hidden: c.hiddenPrompt)
            let owned = Set(c.links.keys).union(c.retained.keys)
            let names = next.inputNames.filter { !owned.contains($0) }.sorted()
            for step in 0..<key.expectedSteps {
                try append(c.decode, "decode/\(step)/", names, hidden: updates, step: step)
            }
        } else {
            guard key.phase.hasPrefix("function/"), key.expectedSteps == 0 else { throw AdmissionFailure.unavailable }
            guard program.descriptors[function]?.stateNames.isEmpty == true else {
                throw AdmissionFailure.unavailable
            }
            entry = String(key.phase.dropFirst("function/".count))
            try append(function, "", names)
        }
        guard !outputs.isEmpty, outputs.count <= 512, offset == dimensions.count,
            observed == nil || observed?.ports == outputs else { throw ProbeFailure.unknownOutput }
        self.ports = ports
        inferredIntegerInputs = evidence
        self.response = ProgramResponse(ports: outputs)
        hasIntegerInputs = ports.contains { !$0.spec.type.isProbeFloat }
        dynamicOutputBytes = dynamicBytes
        workingBytes = working
    }

    func input(pass: Int) throws -> FunctionInput {
        var seed = UInt64(pass + 1) &* 61_427
        var bindings = [String: NDArray]()
        for port in ports {
            try Task.checkCancellation()
            bindings[port.key] = try port.value(pass: pass, seed: &seed)
        }
        return FunctionInput(entry, bindings)
    }
}

enum ProbeFailure: String, Error {
    case unknownIntegerDomain = "no safe probe domain for an integer input"
    case unknownOutput = "unsupported or varying output extent for this request class"
    case unavailable = "program comparisons temporarily unavailable"
}
