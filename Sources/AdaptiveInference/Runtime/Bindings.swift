import CoreAI
import Foundation
import IOSurface
import Metal

/// A stateless one-input/one-output binding. The views are borrowed through
/// the last await. Only explicit host staging is counted. Internal driver
/// copies cannot be inferred from the storage type.
public actor BoundFunction {
    public enum Storage: String, CaseIterable, Sendable {
        case managed, bytes, metal, surface
    }
    public struct Output: Sendable {
        public let values: [Float]
        public let storage: Storage
        public let logicalBytes: Int
        public let hostStagingBytes: Int
        public let repacked: Bool
    }

    private let model: AIModel
    private let fn: InferenceFunction
    private let input, output: NDArrayDescriptor
    private let inputName, outputName: String
    private let inLayout, outLayout: DenseLayout
    private let gpu: MetalExecutor?
    private var running = false

    public init(asset: Artifact, entry: String, preference: Preference, gpu: MetalExecutor? = nil) async throws
    {
        try asset.verify()
        try asset.summary.checkStateless(entry: entry)
        let model = try await AIModel(contentsOf: asset.url, options: preference.options)
        guard let fn = try model.loadFunction(named: entry),
            fn.descriptor.inputCount == 1, fn.descriptor.outputCount == 1,
            fn.descriptor.stateNames.isEmpty, let x = fn.descriptor.inputNames.first,
            let y = fn.descriptor.outputNames.first,
            case .ndArray(let input) = fn.descriptor.inputDescriptor(of: x),
            case .ndArray(let output) = fn.descriptor.outputDescriptor(of: y)
        else {
            throw AdaptiveError("expected one stateless tensor transform")
        }
        self.model = model
        self.fn = fn
        self.input = input
        self.output = output
        self.inputName = x
        self.outputName = y
        self.gpu = gpu
        inLayout = try Self.layout(input)
        outLayout = try Self.layout(output)
    }

    private static func layout(_ spec: NDArrayDescriptor) throws -> DenseLayout {
        try require(
            spec.scalarType == .float32 && !spec.hasDynamicShape && spec.interleaveLayout == nil
                && spec.minimumByteCount > 0 && spec.minimumByteCount.isMultiple(of: 4)
                && spec.preferredStrides.allSatisfy { $0 >= 0 }, "use managed NDArray for this descriptor")
        let layout = try DenseLayout(shape: spec.shape, strides: spec.preferredStrides)
        try layout.forEachBlock { _, offset, width in
            try require(offset <= spec.minimumByteCount / 4 - width, "invalid descriptor allocation")
        }
        return layout
    }

    public func run(_ values: [Float], storage: Storage) async throws -> Output {
        guard !running else { throw AdmissionFailure.busy }
        try require(values.count == inLayout.count && values.allSatisfy(\.isFinite), "invalid bound input")
        running = true
        defer { running = false }
        let inputBytes = input.minimumByteCount, outputBytes = output.minimumByteCount
        let logical = 4 * (inLayout.count + outLayout.count)
        let pack = inLayout.rank > 0 || outLayout.rank > 0
        if storage == .managed {
            var x = NDArray(descriptor: input)
            try x.update(values)
            var y = NDArray(descriptor: output)
            var targets = InferenceFunction.MutableViews()
            targets.insert(&y, for: outputName)
            _ = try await fn.run(inputs: [inputName: x], outputViews: targets)
            return try Output(
                values: y.values(Float.self), storage: storage, logicalBytes: logical,
                hostStagingBytes: logical, repacked: pack)
        }
        var x = [Float](repeating: 0, count: inputBytes / 4)
        inLayout.forEachBlock { source, dest, width in
            x.replaceSubrange(dest..<(dest + width), with: values[source..<(source + width)])
        }
        var y = [Float](repeating: .nan, count: outputBytes / 4)
        switch storage {
        case .bytes:
            var inputs = InferenceFunction.Inputs()
            var targets = InferenceFunction.MutableViews()
            inputs.insert(
                NDArray.RawView(
                    bytes: x.span.bytes, scalarType: .float32,
                    shape: input.shape, strides: input.preferredStrides), for: inputName)
            var writable = y.mutableSpan
            targets.insert(
                NDArray.MutableRawView(
                    mutableBytes: writable.mutableBytes, scalarType: .float32,
                    shape: output.shape, strides: output.preferredStrides), for: outputName)
            _ = try await fn.run(inputs: inputs, outputViews: targets)
        case .metal:
            guard let gpu else { throw AdmissionFailure.unavailable }
            let source = try gpu.copy(x), dest = try gpu.copy(y)
            var inputs = InferenceFunction.Inputs()
            var targets = InferenceFunction.MutableViews()
            inputs.insert(
                NDArray.RawView(
                    metalBuffer: source, scalarType: .float32,
                    shape: input.shape, strides: input.preferredStrides), for: inputName)
            targets.insert(
                NDArray.MutableRawView(
                    metalBuffer: dest, scalarType: .float32,
                    shape: output.shape, strides: output.preferredStrides), for: outputName)
            _ = try await fn.run(inputs: inputs, outputViews: targets)
            _ = y.withUnsafeMutableBytes { memcpy($0.baseAddress!, dest.contents(), outputBytes) }
        case .surface:
            guard let source = IOSurface(properties: [.allocSize: inputBytes]),
                let dest = IOSurface(properties: [.allocSize: outputBytes]),
                source.allocationSize >= inputBytes, dest.allocationSize >= outputBytes
            else {
                throw AdmissionFailure.unavailable
            }
            try require(source.lock(options: [], seed: nil) == 0, "surface write lock")
            _ = x.withUnsafeBytes { memcpy(source.baseAddress, $0.baseAddress!, inputBytes) }
            try require(source.unlock(options: [], seed: nil) == 0, "surface write unlock")
            var inputs = InferenceFunction.Inputs()
            var targets = InferenceFunction.MutableViews()
            inputs.insert(
                NDArray.RawView(
                    ioSurface: source, scalarType: .float32, shape: input.shape,
                    strides: input.preferredStrides), for: inputName)
            targets.insert(
                NDArray.MutableRawView(
                    ioSurface: dest, scalarType: .float32, shape: output.shape,
                    strides: output.preferredStrides), for: outputName)
            _ = try await fn.run(inputs: inputs, outputViews: targets)
            try require(dest.lock(options: .readOnly, seed: nil) == 0, "surface read lock")
            _ = y.withUnsafeMutableBytes { memcpy($0.baseAddress!, dest.baseAddress, outputBytes) }
            try require(dest.unlock(options: .readOnly, seed: nil) == 0, "surface read unlock")
        case .managed: throw AdaptiveError("unexpected storage")
        }
        let result = try outLayout.pack(y)
        try require(result.allSatisfy(\.isFinite), "bound output incomplete or non-finite")
        let bytes = logical + (storage == .bytes ? 0 : inputBytes + outputBytes)
        return Output(
            values: result, storage: storage, logicalBytes: logical, hostStagingBytes: bytes, repacked: pack)
    }

    /// Zero-copy unified-memory invocation: binds caller-owned `MTLBuffer`s
    /// directly to Core AI without staging through host `[Float]` arrays.
    public func runZeroCopyMetal(
        inputBuffer: sending any MTLBuffer, outputBuffer: sending any MTLBuffer
    ) async throws {
        guard !running else { throw AdmissionFailure.busy }
        running = true
        defer { running = false }
        try await CoreAIZeroCopyBridge.runMetal(
            function: fn, inputName: inputName, outputName: outputName,
            inputBuffer: inputBuffer, outputBuffer: outputBuffer,
            inputDescriptor: input, outputDescriptor: output)
    }
}
