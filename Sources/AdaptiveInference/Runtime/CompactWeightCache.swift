import Darwin
import Foundation
import Metal
import Synchronization

/// Zero-copy `mmap`-backed on-disk cache (`.aqpack`) for pre-quantized Q4/Q8
/// `CompactDenseDecoder` weights. Eliminates repeated quantization on app launch
/// (10x–50x faster cold load) and maps all layers directly into a single
/// page-aligned unified-memory `MTLBuffer(bytesNoCopy:)` with zero heap copying.
public final class CompactWeightCache: Sendable {
    public static let shared = CompactWeightCache()

    private static let magic = Data("AQPK0001".utf8)

    struct TensorDescriptor: Sendable {
        let name: String
        let rows: Int
        let columns: Int
        let bits: Int
        let groupSize: Int

        var bytesLength: Int {
            let total = rows * columns
            return bits == 8 ? total : (total + 1) / 2
        }

        var scalesLength: Int {
            let groupsPerRow = (columns - 1) / groupSize + 1
            return rows * groupsPerRow * MemoryLayout<Float>.stride
        }
    }

    struct Entry: Codable, Sendable {
        let name: String
        let rows: Int
        let columns: Int
        let bits: Int
        let groupSize: Int
        let bytesOffset: Int
        let bytesLength: Int
        let scalesOffset: Int
        let scalesLength: Int
    }

    private struct Manifest: Codable, Sendable {
        let version: Int
        let modelIdentity: String
        let modeKey: String
        let entries: [Entry]
    }

    public let directory: URL
    private let digestLock = Mutex<[String: String]?>(nil)

    public init(directory: URL? = nil) {
        #if os(iOS)
        let base = URL.applicationSupportDirectory
        #else
        let base = URL.cachesDirectory
        #endif
        var root = directory ?? base.appending(path: "AdaptiveInference/weight-cache", directoryHint: .isDirectory)
        self.directory = root
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? root.setResourceValues(values)
    }

    public func cacheURL(identity: String, modeKey: String) -> URL {
        let digest = Evidence.digest(Data("\(identity)\t\(modeKey)\tv1".utf8))
        return directory.appending(path: digest + ".aqpack")
    }

    private var digestIndexURL: URL {
        directory.appending(path: "file-digests-v1.json")
    }

    /// Returns the exact SHA-256 digest of `file`, using a `(path, inode, size, mtime)`
    /// sidecar index to avoid re-hashing multi-GB Safetensors shards on warm app launches.
    /// Callers enforcing an explicit `trustedDigest` bypass this and hash raw bytes directly.
    func cachedFileDigest(for file: URL) throws -> String {
        let canonical = file.standardizedFileURL.resolvingSymlinksInPath()
        var st = stat()
        guard stat(canonical.path, &st) == 0 else {
            return try Evidence.digest(file: canonical)
        }
        let statKey = "\(canonical.path)\t\(st.st_ino)\t\(st.st_size)\t\(st.st_mtimespec.tv_sec)\t\(st.st_mtimespec.tv_nsec)"
        let hit: String? = digestLock.withLock { slot in
            if slot == nil {
                if let data = try? Data(contentsOf: digestIndexURL),
                    let decoded = try? JSONDecoder().decode([String: String].self, from: data)
                {
                    slot = decoded
                } else {
                    slot = [:]
                }
            }
            return slot?[statKey]
        }
        if let hit { return hit }
        let computed = try Evidence.digest(file: canonical)
        let snapshot: [String: String] = digestLock.withLock { slot in
            var map = slot ?? [:]
            if map.count > 256 { map.removeAll(keepingCapacity: true) }
            map[statKey] = computed
            slot = map
            return map
        }
        if let encoded = try? JSONEncoder().encode(snapshot) {
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let tmp = directory.appending(path: ".tmp-\(UUID().uuidString).json")
            if (try? encoded.write(to: tmp)) != nil {
                if rename(tmp.path, digestIndexURL.path) != 0 {
                    try? FileManager.default.removeItem(at: tmp)
                }
            }
        }
        return computed
    }

    /// Writes a collection of pre-packed Q4/Q8 tensors into one 16-byte-aligned
    /// `.aqpack` archive atomically via temp-file + `rename`.
    func save(
        identity: String,
        modeKey: String,
        tensors: [(name: String, packed: PackedWeights)]
    ) throws {
        var entries = [Entry]()
        entries.reserveCapacity(tensors.count)
        var cursor = 0
        func align16(_ x: Int) -> Int { (x + 15) & ~15 }
        for (name, packed) in tensors {
            let bOff = align16(cursor)
            let bLen = packed.bytes.count
            let sOff = align16(bOff + bLen)
            let sLen = packed.scales.count * MemoryLayout<Float>.stride
            entries.append(Entry(
                name: name, rows: packed.rows, columns: packed.columns,
                bits: packed.bits, groupSize: packed.groupSize,
                bytesOffset: bOff, bytesLength: bLen,
                scalesOffset: sOff, scalesLength: sLen))
            cursor = sOff + sLen
        }
        let manifest = Manifest(version: 1, modelIdentity: identity, modeKey: modeKey, entries: entries)
        var headerJSON = try JSONEncoder().encode(manifest)
        // Align payload start to 16 bytes so every bytes/scales slice inside the single
        // page-aligned mmap MTLBuffer satisfies 16-byte GPU SIMD vector alignment.
        let prefixSize = Self.magic.count + 8
        let payloadOffset = align16(prefixSize + headerJSON.count)
        if payloadOffset > prefixSize + headerJSON.count {
            headerJSON.append(Data(repeating: 0x20, count: payloadOffset - prefixSize - headerJSON.count))
        }

        // Pad total file length to a whole page multiple so `MTLDevice.makeBuffer(bytesNoCopy:)`
        // maps the entire file cleanly with zero copy.
        let pageSize = Int(getpagesize())
        let rawTotal = payloadOffset + cursor
        let alignedTotal = ((rawTotal + pageSize - 1) / pageSize) * pageSize

        let dest = cacheURL(identity: identity, modeKey: modeKey)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let tmp = directory.appending(path: ".tmp-\(UUID().uuidString).aqpack")
        FileManager.default.createFile(atPath: tmp.path, contents: nil)
        let handle = try FileHandle(forWritingTo: tmp)
        var completed = false
        defer {
            try? handle.close()
            if !completed { try? FileManager.default.removeItem(at: tmp) }
        }

        try handle.write(contentsOf: Self.magic)
        var headerLen = UInt64(headerJSON.count).littleEndian
        try handle.write(contentsOf: Data(bytes: &headerLen, count: 8))
        try handle.write(contentsOf: headerJSON)

        var written = payloadOffset
        for (entry, item) in zip(entries, tensors) {
            let absB = payloadOffset + entry.bytesOffset
            if absB > written {
                try handle.write(contentsOf: Data(repeating: 0, count: absB - written))
                written = absB
            }
            try item.packed.bytes.withUnsafeBytes { ptr in
                if let base = ptr.baseAddress, ptr.count > 0 {
                    try handle.write(contentsOf: Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: base), count: ptr.count, deallocator: .none))
                }
            }
            written += entry.bytesLength

            let absS = payloadOffset + entry.scalesOffset
            if absS > written {
                try handle.write(contentsOf: Data(repeating: 0, count: absS - written))
                written = absS
            }
            try item.packed.scales.withUnsafeBytes { ptr in
                if let base = ptr.baseAddress, ptr.count > 0 {
                    try handle.write(contentsOf: Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: base), count: ptr.count, deallocator: .none))
                }
            }
            written += entry.scalesLength
        }
        if alignedTotal > written {
            try handle.write(contentsOf: Data(repeating: 0, count: alignedTotal - written))
        }
        try handle.synchronize()
        try handle.close()

        if rename(tmp.path, dest.path) != 0 {
            throw AdaptiveError("failed to publish .aqpack cache")
        }
        completed = true
        var urlCopy = dest
        var res = URLResourceValues()
        res.isExcludedFromBackup = true
        try? urlCopy.setResourceValues(res)
    }

    /// Streams quantized tensors one at a time directly to disk inside
    /// `autoreleasepool` so first-time quantization of 3B–8B models never holds
    /// more than a single fused projection in CPU RAM.
    func saveStreaming(
        identity: String,
        modeKey: String,
        descriptors: [TensorDescriptor],
        produce: (TensorDescriptor) throws -> PackedWeights
    ) throws {
        var entries = [Entry]()
        entries.reserveCapacity(descriptors.count)
        var cursor = 0
        func align16(_ x: Int) -> Int { (x + 15) & ~15 }
        for desc in descriptors {
            let bOff = align16(cursor)
            let bLen = desc.bytesLength
            let sOff = align16(bOff + bLen)
            let sLen = desc.scalesLength
            entries.append(Entry(
                name: desc.name, rows: desc.rows, columns: desc.columns,
                bits: desc.bits, groupSize: desc.groupSize,
                bytesOffset: bOff, bytesLength: bLen,
                scalesOffset: sOff, scalesLength: sLen))
            cursor = sOff + sLen
        }
        let manifest = Manifest(version: 1, modelIdentity: identity, modeKey: modeKey, entries: entries)
        var headerJSON = try JSONEncoder().encode(manifest)
        let prefixSize = Self.magic.count + 8
        let payloadOffset = align16(prefixSize + headerJSON.count)
        if payloadOffset > prefixSize + headerJSON.count {
            headerJSON.append(Data(repeating: 0x20, count: payloadOffset - prefixSize - headerJSON.count))
        }

        let pageSize = Int(getpagesize())
        let rawTotal = payloadOffset + cursor
        let alignedTotal = ((rawTotal + pageSize - 1) / pageSize) * pageSize

        let dest = cacheURL(identity: identity, modeKey: modeKey)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let tmp = directory.appending(path: ".tmp-\(UUID().uuidString).aqpack")
        FileManager.default.createFile(atPath: tmp.path, contents: nil)
        let handle = try FileHandle(forWritingTo: tmp)
        var completed = false
        defer {
            try? handle.close()
            if !completed { try? FileManager.default.removeItem(at: tmp) }
        }

        try handle.write(contentsOf: Self.magic)
        var headerLen = UInt64(headerJSON.count).littleEndian
        try handle.write(contentsOf: Data(bytes: &headerLen, count: 8))
        try handle.write(contentsOf: headerJSON)

        var written = payloadOffset
        for (entry, desc) in zip(entries, descriptors) {
            try autoreleasepool {
                let packed = try produce(desc)
                try require(
                    packed.rows == entry.rows && packed.columns == entry.columns
                        && packed.bits == entry.bits && packed.groupSize == entry.groupSize
                        && packed.bytes.count == entry.bytesLength
                        && packed.scales.count * MemoryLayout<Float>.stride == entry.scalesLength,
                    "streaming .aqpack descriptor mismatch for \(entry.name)")
                let absB = payloadOffset + entry.bytesOffset
                if absB > written {
                    try handle.write(contentsOf: Data(repeating: 0, count: absB - written))
                    written = absB
                }
                try packed.bytes.withUnsafeBytes { ptr in
                    if let base = ptr.baseAddress, ptr.count > 0 {
                        try handle.write(contentsOf: Data(
                            bytesNoCopy: UnsafeMutableRawPointer(mutating: base),
                            count: ptr.count, deallocator: .none))
                    }
                }
                written += entry.bytesLength

                let absS = payloadOffset + entry.scalesOffset
                if absS > written {
                    try handle.write(contentsOf: Data(repeating: 0, count: absS - written))
                    written = absS
                }
                try packed.scales.withUnsafeBytes { ptr in
                    if let base = ptr.baseAddress, ptr.count > 0 {
                        try handle.write(contentsOf: Data(
                            bytesNoCopy: UnsafeMutableRawPointer(mutating: base),
                            count: ptr.count, deallocator: .none))
                    }
                }
                written += entry.scalesLength
            }
        }
        if alignedTotal > written {
            try handle.write(contentsOf: Data(repeating: 0, count: alignedTotal - written))
        }
        try handle.synchronize()
        try handle.close()

        if rename(tmp.path, dest.path) != 0 {
            throw AdaptiveError("failed to publish streaming .aqpack cache")
        }
        completed = true
        var urlCopy = dest
        var res = URLResourceValues()
        res.isExcludedFromBackup = true
        try? urlCopy.setResourceValues(res)
    }

    /// Attempts a zero-copy `mmap -> MTLBuffer` load of a cached `.aqpack` archive.
    /// Returns a map from tensor name to GPU-resident `ResidentPackedWeights` sharing
    /// ONE `MTLBuffer` lease with zero heap copying, or `nil` on cache miss/mismatch.
    func loadZeroCopy(
        identity: String,
        modeKey: String,
        on executor: MetalExecutor
    ) -> [String: ResidentPackedWeights]? {
        let url = cacheURL(identity: identity, modeKey: modeKey)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { return nil }
        var st = stat()
        guard fstat(fd, &st) == 0 else { close(fd); return nil }
        let fileSize = Int(st.st_size)
        let pageSize = Int(getpagesize())
        guard fileSize >= pageSize, fileSize.isMultiple(of: pageSize),
            fileSize <= executor.device.maxBufferLength
        else { close(fd); return nil }

        let mapped = mmap(nil, fileSize, PROT_READ, MAP_PRIVATE, fd, 0)
        close(fd)
        guard let mapped, mapped != MAP_FAILED else { return nil }
        madvise(mapped, fileSize, MADV_WILLNEED)

        // Parse magic + manifest before transferring munmap ownership to MTLBuffer.
        let magicBytes = Data(bytes: mapped, count: Self.magic.count)
        guard magicBytes == Self.magic else {
            munmap(mapped, fileSize)
            return nil
        }
        let headerLen = Int(UInt64(littleEndian: mapped.advanced(by: Self.magic.count).loadUnaligned(as: UInt64.self)))
        let payloadOffset = Self.magic.count + 8 + headerLen
        guard headerLen > 0 && payloadOffset <= fileSize else {
            munmap(mapped, fileSize)
            return nil
        }
        let headerData = Data(bytes: mapped.advanced(by: Self.magic.count + 8), count: headerLen)
        guard let manifest = try? JSONDecoder().decode(Manifest.self, from: headerData),
            manifest.version == 1,
            manifest.modelIdentity == identity,
            manifest.modeKey == modeKey
        else {
            munmap(mapped, fileSize)
            return nil
        }
        for e in manifest.entries {
            let bEnd = payloadOffset + e.bytesOffset + e.bytesLength
            let sEnd = payloadOffset + e.scalesOffset + e.scalesLength
            guard e.bytesOffset >= 0 && e.scalesOffset >= 0 && bEnd <= fileSize && sEnd <= fileSize
                && (payloadOffset + e.bytesOffset).isMultiple(of: 16)
                && (payloadOffset + e.scalesOffset).isMultiple(of: 4)
            else {
                munmap(mapped, fileSize)
                return nil
            }
        }

        guard let mtlBuffer = executor.device.makeBuffer(
            bytesNoCopy: mapped, length: fileSize, options: .storageModeShared,
            deallocator: { ptr, len in munmap(ptr, len) }
        ) else {
            munmap(mapped, fileSize)
            return nil
        }
        let sharedLease = executor.leaseResident(mtlBuffer)
        var out = [String: ResidentPackedWeights]()
        out.reserveCapacity(manifest.entries.count)
        for e in manifest.entries {
            out[e.name] = ResidentPackedWeights(
                rows: e.rows, columns: e.columns, bits: e.bits, groupSize: e.groupSize,
                bytesLease: sharedLease, bytesOffset: payloadOffset + e.bytesOffset, bytesLength: e.bytesLength,
                scalesLease: sharedLease, scalesOffset: payloadOffset + e.scalesOffset, scalesLength: e.scalesLength,
                zeroCopyMapped: true, executor: executor)
        }
        return out
    }
}
