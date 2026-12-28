import Foundation
import CoreAI
import Synchronization

public enum Preference: String, Codable, Hashable, CaseIterable, Sendable {
    case system, cpu, gpu, ane

    var options: SpecializationOptions {
        switch self {
        case .system: .default
        case .cpu: .cpuOnly
        case .gpu: .init(preferredComputeUnitKind: .gpu)
        case .ane: .init(preferredComputeUnitKind: .neuralEngine)
        }
    }
}

public struct ProgramSummary: Codable, Sendable {
    public struct Entry: Codable, Sendable {
        public let name: String
        public let inputs, states, outputs: [String]
    }
    public let entries: [Entry]
    public let operations: [String: Int]
    public let computeTypes: [String]
    public let storage: [String: Int]

    var hasMutableSliceUpdate: Bool {
        operations["slice_update", default: 0] > 0 && entries.contains(where: { !$0.states.isEmpty })
    }

    /// The inspector exposes operation counts but not argument provenance.
    /// Keep a potentially dynamic state update off automatic ANE selection.
    /// A separately vetted importer can supply its own exact state contract.
    public func checkRecurrent(on preference: Preference) throws {
        if hasMutableSliceUpdate && (preference == .ane || preference == .system) {
            throw AdaptiveError("stateful slice update needs a separately qualified CPU or GPU route")
        }
    }

    /// Specialization can touch the whole program before it resolves a named
    /// entry point. Keep unqualified mutable scatter graphs off the automatic
    /// stateless path. Vetted stateful importers own their separate contracts.
    func checkStateless(entry: String? = nil) throws {
        try require(
            entries.contains { $0.states.isEmpty && (entry == nil || $0.name == entry) },
            "no compatible stateless function")
        if hasMutableSliceUpdate {
            throw AdaptiveError("isolate and qualify a stateful slice-update program before loading it")
        }
    }

    public init(asset: URL) throws {
        let model = try AIModelAsset(contentsOf: asset)
        guard let summary = try model.summary(includingStatistics: true) else {
            throw AdaptiveError("no summary available")
        }
        entries = summary.functions.map {
            Entry(
                name: $0.name, inputs: $0.inputs.map(\.name), states: $0.states.map(\.name),
                outputs: $0.outputs.map(\.name))
        }
        operations = Dictionary(
            summary.operationDistribution.map { ($0.operationName, $0.count) }, uniquingKeysWith: +)
        computeTypes = summary.computeTypes
        storage = Dictionary(summary.storageTypes.map { ($0.typeName, $0.count) }, uniquingKeysWith: +)
    }
}

/// A mutable tensor never escapes this handle. A failed operation poisons the whole state.
public final class ProgramState: Sendable {
    final class Cell: Sendable {
        let array: Mutex<NDArray?>
        let descriptor: NDArrayDescriptor
        init(_ d: NDArrayDescriptor) throws {
            descriptor = d
            array = Mutex(try ProgramState.zeroed(d))
        }
    }

    /// The binding and mutable state paths use exactly the same descriptor,
    /// including padding and stride requirements.
    static func zeroed(_ d: NDArrayDescriptor) throws -> NDArray {
        try require(
            !d.hasDynamicShape && d.shape.allSatisfy { $0 > 0 } && d.minimumByteCount > 0,
            "state dimensions must be specialized")
        var value = NDArray(descriptor: d)
        _ = value.mutableRawView().withUnsafeMutableBytes { base, _, _ in
            memset(base, 0, d.minimumByteCount)
        }
        return value
    }

    let cells: [String: Cell]
    private let allocation: MemoryBudget.Reservation?
    let owner: UUID
    let valid = Mutex(true)
    public var isValid: Bool { valid.withLock { $0 } }

    static func bytes(_ descriptor: InferenceFunctionDescriptor) throws -> Int {
        var total = 0
        for key in descriptor.stateNames {
            guard case .ndArray(let d) = descriptor.stateDescriptor(of: key),
                !d.hasDynamicShape, d.shape.allSatisfy({ $0 > 0 }), d.minimumByteCount > 0,
                total <= Int.max - d.minimumByteCount
            else {
                throw AdaptiveError("invalid native state extent")
            }
            total += d.minimumByteCount
        }
        return total
    }

    init(_ descriptor: InferenceFunctionDescriptor, owner: UUID, budget: MemoryBudget?) throws {
        self.owner = owner
        allocation = try budget?.reserve(Self.bytes(descriptor))
        var cells = [String: Cell]()
        for key in descriptor.stateNames {
            guard case .ndArray(let d) = descriptor.stateDescriptor(of: key) else {
                throw AdaptiveError("unsupported state type")
            }
            cells[key] = try Cell(d)
        }
        self.cells = cells
    }

    /// The enclosing ProgramFrame already reserved these resolved buffers.
    fileprivate init(bound descriptors: [String: NDArrayDescriptor], owner: UUID) throws {
        self.owner = owner
        allocation = nil
        cells = try descriptors.mapValues { try Cell($0) }
    }

    static func validate(
        _ state: NDArrayDescriptor, against expected: InferenceValue.Descriptor?
    ) throws {
        guard case .ndArray(let port) = expected else { throw AdaptiveError("unsupported state type") }
        if port == state { return }
        guard port.hasDynamicShape,
            try ProgramDimensions.resolve(port, shape: state.shape) == state else {
            throw AdaptiveError("incompatible state descriptor")
        }
    }
}

public enum ProgramFailure: Error, CustomStringConvertible {
    case entry(String)
    case lookup([String: String])

    // The Swift bridge can describe distinct native errors as just "nilError".
    // Keep the dynamic type for diagnostics and the opt-in cache repair gate.
    static func detail(_ error: Error) -> String {
        "\(String(reflecting: type(of: error))): \(error)"
    }

    public var description: String {
        switch self {
        case .entry(let reason): return "function unavailable: " + reason
        case .lookup(let details):
            return "function lookup failed: "
                + details.sorted { $0.key < $1.key }.map { $0.key + " " + $0.value }.joined(separator: ", ")
        }
    }
}

/// Loaded models are immutable. The system can execute different models in parallel.
/// Calls sharing one handle are explicitly serialized across Swift suspension points.
public actor Program {
    public nonisolated let preference: Preference
    public nonisolated let entryErrors: [String: String]
    public nonisolated let descriptors: [String: InferenceFunctionDescriptor]
    private nonisolated let identity = UUID()
    /// Present only on handles opened by a store from a verified artifact.
    nonisolated let artifactDigest: String?
    private let model: AIModel
    private let functions: [String: InferenceFunction]
    private var running = false
    private var waiting = [CheckedContinuation<Void, Never>]()

    public init(asset: URL, preference: Preference = .system, required: Set<String> = []) async throws {
        let loaded = try await AIModel(contentsOf: asset, options: preference.options)
        try self.init(loaded, preference: preference, required: required)
    }

    init(_ loaded: AIModel, preference: Preference, required: Set<String>, artifactDigest: String? = nil) throws {
        self.artifactDigest = artifactDigest
        var entries = [String: InferenceFunction]()
        var errors = [String: String]()
        for name in loaded.functionNames.sorted() {
            do {
                guard let fn = try loaded.loadFunction(named: name) else { throw ProgramFailure.entry(name) }
                entries[name] = fn
            } catch { errors[name] = ProgramFailure.detail(error) }
        }
        if entries.isEmpty && !errors.isEmpty { throw ProgramFailure.lookup(errors) }
        guard !entries.isEmpty, required.isSubset(of: entries.keys) else {
            throw ProgramFailure.entry("required \(required.sorted()), failed \(errors.keys.sorted())")
        }
        model = loaded
        functions = entries
        descriptors = entries.mapValues(\.descriptor)
        entryErrors = errors
        self.preference = preference
    }

    /// Minimum visible bytes, including any descriptor padding. Core AI may
    /// allocate additional private buffers, which are outside this contract.
    public nonisolated func stateBytes(for entry: String) throws -> Int {
        guard let d = descriptors[entry] else { throw ProgramFailure.entry(entry) }
        return try ProgramState.bytes(d)
    }

    nonisolated func owns(_ state: ProgramState) -> Bool { state.owner == identity }

    public nonisolated func makeState(for entry: String, budget: MemoryBudget? = nil) throws -> ProgramState {
        guard let d = descriptors[entry] else { throw ProgramFailure.entry(entry) }
        return try ProgramState(d, owner: identity, budget: budget)
    }

    nonisolated func makeBoundState(
        for entry: String, descriptors: [String: NDArrayDescriptor]
    ) throws -> ProgramState {
        guard let d = self.descriptors[entry], Set(d.stateNames) == Set(descriptors.keys) else {
            throw AdaptiveError("missing native state")
        }
        for (key, state) in descriptors {
            try ProgramState.validate(state, against: d.stateDescriptor(of: key))
        }
        return try ProgramState(bound: descriptors, owner: identity)
    }

    nonisolated func validateInputs(
        _ entry: String, inputs: [String: NDArray], suppliedBySession: Set<String> = []
    ) throws {
        guard let d = descriptors[entry] else { throw ProgramFailure.entry(entry) }
        let names = Set(inputs.keys)
        try require(
            names.isDisjoint(with: suppliedBySession) && names.union(suppliedBySession) == Set(d.inputNames),
            "incorrect inputs for \(entry)")
        for (name, tensor) in inputs {
            guard case .ndArray(let spec) = d.inputDescriptor(of: name),
                tensor.scalarType == spec.scalarType, tensor.shape.count == spec.shape.count,
                zip(spec.shape, tensor.shape).allSatisfy({ $0 < 0 || $0 == $1 })
            else {
                throw AdaptiveError("shape or scalar type mismatch for \(name)")
            }
        }
    }

    /// Recurrent callers can reject a malformed step without discarding a
    /// valid history. No inference or state acquisition happens here.
    nonisolated func validate(
        _ entry: String, inputs: [String: NDArray], state: ProgramState?
    ) throws {
        guard let d = descriptors[entry] else { throw ProgramFailure.entry(entry) }
        try validateInputs(entry, inputs: inputs)
        let cells = state?.cells ?? [:]
        try require(
            (state == nil || state?.owner == identity) && Set(cells.keys) == Set(d.stateNames),
            "incompatible session")
        for (key, cell) in cells {
            try ProgramState.validate(cell.descriptor, against: d.stateDescriptor(of: key))
        }
    }

    public func run(_ entry: String, inputs: [String: NDArray], state: ProgramState? = nil) async throws
        -> [String: NDArray]
    {
        guard let fn = functions[entry] else { throw ProgramFailure.entry(entry) }
        let d = fn.descriptor
        try validate(entry, inputs: inputs, state: state)
        let cells = state?.cells ?? [:]
        if running { await withCheckedContinuation { waiting.append($0) } }
        running = true
        defer {
            if waiting.isEmpty { running = false } else { waiting.removeFirst().resume() }
        }
        try Task.checkCancellation()
        try require(state?.isValid != false, "session invalidated by earlier write")
        do {
            var outputs = try await Self.call(fn, inputs, cells, 0, .init())
            // A cancellation after submission may already have changed the
            // mutable state. Invalidate it before returning to the caller.
            try Task.checkCancellation()
            var result = [String: NDArray]()
            for key in d.outputNames {
                guard let item = outputs.remove(key), let tensor = item.ndArray else {
                    throw AdaptiveError("missing tensor output \(key)")
                }
                result[key] = tensor
            }
            return result
        } catch {
            state?.valid.withLock { $0 = false }
            throw error
        }
    }

    private static func call(
        _ fn: InferenceFunction, _ inputs: [String: NDArray],
        _ cells: [String: ProgramState.Cell], _ index: Int,
        _ states: consuming InferenceFunction.MutableViews
    ) async throws -> InferenceFunction.Outputs {
        if index == fn.descriptor.stateNames.count { return try await fn.run(inputs: inputs, states: states) }
        let name = fn.descriptor.stateNames[index]
        guard let cell = cells[name], var value = cell.array.withLock({ $0.take() }) else {
            throw AdaptiveError("state in use")
        }
        defer { cell.array.withLock { $0 = value } }
        states.insert(&value, for: name)
        return try await call(fn, inputs, cells, index + 1, states)
    }
}

extension Dictionary where Key == String, Value == NDArray {
    func tensor(_ key: String) throws -> NDArray {
        guard let value = self[key] else { throw AdaptiveError("missing output \(key)") }
        return value
    }
}

protocol Scalar: BitwiseCopyable {
    static var kind: NDArray.ScalarType { get }
    static var zero: Self { get }
}
extension Float16: Scalar { static let kind = NDArray.ScalarType.float16 }
extension Float: Scalar { static let kind = NDArray.ScalarType.float32 }
extension Int32: Scalar { static let kind = NDArray.ScalarType.int32 }
extension Int64: Scalar { static let kind = NDArray.ScalarType.int64 }
extension UInt16: Scalar { static let kind = NDArray.ScalarType.uint16 }

extension NDArray {
    init<T: Scalar>(_ values: [T], _ shape: [Int]) throws {
        let n = try product(shape)
        try require(n == values.count, "tensor length mismatch")
        self.init(shape: shape, scalarType: T.kind)
        try update(values)
    }

    mutating func update<T: Scalar>(_ values: [T]) throws {
        let count = try product(shape)
        try require(
            interleaveLayout == nil && count == values.count && scalarType == T.kind, "incompatible dense array"
        )
        let layout = try DenseLayout(shape: shape, strides: strides)
        mutableRawView().withUnsafeMutableBytes { base, _, _ in
            values.withUnsafeBytes { src in
                layout.forEachBlock { logical, physical, width in
                    (base + physical * MemoryLayout<T>.stride).copyMemory(
                        from: src.baseAddress! + logical * MemoryLayout<T>.stride,
                        byteCount: width * MemoryLayout<T>.stride)
                }
            }
        }
    }

    func values<T: Scalar>(_ type: T.Type, shape expected: [Int]? = nil) throws -> [T] {
        try require(
            interleaveLayout == nil && scalarType == T.kind && (expected == nil || expected == shape),
            "tensor expected \(T.kind) \(expected ?? []) actual \(scalarType) \(shape) strides=\(strides) interleave=\(String(describing: interleaveLayout))"
        )
        let layout = try DenseLayout(shape: shape, strides: strides)
        var values = [T](repeating: T.zero, count: layout.count)
        rawView().withUnsafeBytes { base, _, _ in
            values.withUnsafeMutableBytes { dst in
                layout.forEachBlock { logical, physical, width in
                    (dst.baseAddress! + logical * MemoryLayout<T>.stride).copyMemory(
                        from: base + physical * MemoryLayout<T>.stride,
                        byteCount: width * MemoryLayout<T>.stride)
                }
            }
        }
        return values
    }
}
