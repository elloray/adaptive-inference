import Accelerate
import Darwin
import Foundation
import Metal

/// Native tensor element storage precision supported across Apple Silicon
/// CPU (AMX), Metal 4 Neural Accelerators (MTLTensor / MPP), and Dual ANE.
public enum TensorDType: String, Codable, Hashable, CaseIterable, Sendable {
    case float32
    case float16
    case bfloat16
    case fp8E4M3
    case int8
    case uint8
    case int4
    case uint4

    /// Packed byte length for `count` elements (4-bit types pack two elements per byte).
    public func byteCount(elements count: Int) throws -> Int {
        try require(count >= 0, "negative element count")
        switch self {
        case .float32: return try product([count, 4])
        case .float16, .bfloat16: return try product([count, 2])
        case .fp8E4M3, .int8, .uint8: return count
        case .int4, .uint4: return (count + 1) / 2
        }
    }

    /// Corresponding Metal 4 `MTLTensorDataType` for direct MPP tensor binding.
    public var metalTensorDataType: MTLTensorDataType {
        switch self {
        case .float32: return .float32
        case .float16: return .float16
        case .bfloat16: return .bfloat16
        case .fp8E4M3: return MTLTensorDataType(rawValue: 142) ?? .int8
        case .int8: return .int8
        case .uint8: return .uint8
        case .int4: return .int4
        case .uint4: return .uint4
        }
    }

    init?(safetensors name: String) {
        switch name {
        case "F32": self = .float32
        case "F16": self = .float16
        case "BF16": self = .bfloat16
        case "I8": self = .int8
        case "U8": self = .uint8
        default: return nil
        }
    }
}

/// Compact FP16 host matrix. Cuts activation and weight footprint in half
/// compared to FP32 `Matrix` while preserving finite checks.
public struct HalfMatrix: Sendable, Equatable {
    public let rows: Int
    public let columns: Int
    public let elements: [Float16]

    public init(rows: Int, columns: Int, _ values: [Float16]) throws {
        let count = try product([rows, columns])
        try require(count == values.count && values.allSatisfy(\.isFinite), "invalid or non-finite half matrix")
        self.rows = rows
        self.columns = columns
        self.elements = values
    }

    public init(_ matrix: Matrix) throws {
        let converted = matrix.elements.map(Float16.init)
        try self.init(rows: matrix.rows, columns: matrix.columns, converted)
    }

    public func toFloat32() throws -> Matrix {
        try Matrix(rows: rows, columns: columns, elements.map(Float.init))
    }
}

/// Page-aligned read-only `mmap` backing with zero-copy Metal unified-memory
/// buffer aliasing (`makeBuffer(bytesNoCopy:deallocator:)`).
///
/// Lifetime safety: when a `MTLDevice` is supplied, the `MTLBuffer` itself owns
/// `munmap` via its deallocator callback, guaranteeing the mapping remains valid
/// for as long as any GPU command buffer or `MTLResidencySet` holds the buffer,
/// even if `MappedWeightBuffer` is released first.
public final class MappedWeightBuffer: @unchecked Sendable {
    public let url: URL
    public let shape: [Int]
    public let dtype: TensorDType
    /// Byte offset from `baseAddress` (page-aligned) to the first tensor byte.
    public let byteOffset: Int
    /// Logical byte length of the tensor payload.
    public let byteCount: Int
    /// Page-aligned mapping length passed to `mmap` and `makeBuffer(bytesNoCopy:)`.
    public let mappedLength: Int

    private let baseAddress: UnsafeMutableRawPointer
    private let ownsMappingDirectly: Bool
    public let metalBuffer: (any MTLBuffer)?

    public init(
        file url: URL, fileOffset: Int, byteCount: Int, shape: [Int], dtype: TensorDType,
        device: (any MTLDevice)? = nil
    ) throws {
        try require(fileOffset >= 0 && byteCount > 0, "invalid mapped weight slice")
        let canonical = url.standardizedFileURL.resolvingSymlinksInPath()
        let fd = open(canonical.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { throw AdaptiveError("unable to open weight file for mmap") }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0 else { throw AdaptiveError("unable to stat weight file") }
        let fileSize = Int(st.st_size)
        try require(fileOffset <= fileSize && byteCount <= fileSize - fileOffset, "weight slice exceeds file")

        let pageSize = Int(getpagesize())
        let alignedOffset = (fileOffset / pageSize) * pageSize
        let intraPageOffset = fileOffset - alignedOffset
        let rawSpan = intraPageOffset + byteCount
        let alignedLength = ((rawSpan + pageSize - 1) / pageSize) * pageSize

        let mapped = mmap(
            nil, alignedLength, PROT_READ, MAP_PRIVATE | MAP_FILE, fd, off_t(alignedOffset))
        guard mapped != MAP_FAILED, let pointer = mapped else {
            throw AdmissionFailure.insufficientMemory
        }
        // Advise kernel for sequential streaming reads while preserving lazy
        // demand-paging so mapping large shards does not spike RSS on 12GB iOS.
        _ = madvise(pointer, alignedLength, MADV_SEQUENTIAL)

        self.url = canonical
        self.shape = shape
        self.dtype = dtype
        self.byteOffset = intraPageOffset
        self.byteCount = byteCount
        self.mappedLength = alignedLength
        self.baseAddress = pointer

        if let device, alignedLength <= device.maxBufferLength {
            // Transfer munmap ownership to MTLBuffer's deallocator so the virtual
            // pages stay valid as long as any GPU resource retains `metalBuffer`.
            guard let buffer = device.makeBuffer(
                bytesNoCopy: pointer, length: alignedLength,
                options: .storageModeShared,
                deallocator: { ptr, len in
                    _ = munmap(ptr, len)
                })
            else {
                _ = munmap(pointer, alignedLength)
                throw AdmissionFailure.insufficientMemory
            }
            self.metalBuffer = buffer
            self.ownsMappingDirectly = false
        } else {
            self.metalBuffer = nil
            self.ownsMappingDirectly = true
        }
    }

    deinit {
        if ownsMappingDirectly {
            _ = munmap(baseAddress, mappedLength)
        }
    }

    public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
        let slice = UnsafeRawBufferPointer(start: baseAddress.advanced(by: byteOffset), count: byteCount)
        return try withExtendedLifetime(metalBuffer) {
            try body(slice)
        }
    }

    /// Reads the mapped slice as FP32 only when explicitly requested (e.g., CPU fallback).
    public func materializeFloats() throws -> [Float] {
        let count = try product(shape)
        return try withUnsafeBytes { raw in
            switch dtype {
            case .float32:
                return (0..<count).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
            case .float16:
                return (0..<count).map { Float(raw.loadUnaligned(fromByteOffset: $0 * 2, as: Float16.self)) }
            case .bfloat16:
                return (0..<count).map {
                    let bits = raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self)
                    return Float(bitPattern: UInt32(bits) << 16)
                }
            case .int8:
                return (0..<count).map { Float(raw.load(fromByteOffset: $0, as: Int8.self)) }
            case .uint8:
                return (0..<count).map { Float(raw.load(fromByteOffset: $0, as: UInt8.self)) }
            case .int4:
                return (0..<count).map { i in
                    let byte = raw.load(fromByteOffset: i / 2, as: UInt8.self)
                    let nibble = Int((byte >> (4 * (i & 1))) & 0xF)
                    return Float(nibble > 7 ? nibble - 16 : nibble)
                }
            case .uint4:
                return (0..<count).map { i in
                    let byte = raw.load(fromByteOffset: i / 2, as: UInt8.self)
                    return Float((byte >> (4 * (i & 1))) & 0xF)
                }
            case .fp8E4M3:
                throw AdaptiveError("fp8E4M3 requires Metal 4 GPU dequantization")
            }
        }
    }
}

extension TensorFile {
    /// Maps a Safetensors tensor directly from disk via page-aligned `mmap` +
    /// zero-copy `MTLBuffer` without inflating FP16/BF16/INT8 weights to FP32.
    func mapWeight(named name: String, from url: URL, device: (any MTLDevice)? = nil) throws -> MappedWeightBuffer {
        guard let field = fields[name], let dtype = TensorDType(safetensors: field.dtype) else {
            throw AdaptiveError("missing or unsupported safetensors weight \(name)")
        }
        let fileOffset = start + field.data_offsets[0]
        let byteCount = field.data_offsets[1] - field.data_offsets[0]
        return try MappedWeightBuffer(
            file: url, fileOffset: fileOffset, byteCount: byteCount,
            shape: field.shape, dtype: dtype, device: device)
    }
}
