import Foundation
import Metal
import Synchronization

/// RAII handle to a pooled `MTLBuffer`.
///
/// GPU-safety contract (safe for BOTH input/scratch AND CPU-read output buffers):
/// - Call `markInFlight(on: commandBuffer)` before committing GPU work.
/// - Recycling happens ONLY once BOTH:
///   (1) the Swift owner has finished reading and dropped this handle (`deinit`), AND
///   (2) the GPU `commandBuffer` has fired its completion handler.
/// - Therefore early task cancellation cannot return an in-flight buffer to the
///   freelist, and normal output readback cannot race with GPU completion.
final class PooledMetalBuffer: @unchecked Sendable {
    let buffer: any MTLBuffer
    let bucketBytes: Int

    private final class Coordinator: @unchecked Sendable {
        struct Flags: Sendable {
            var ownerDone = false
            var pendingCommands = 0
            var discarded = false
            var recycled = false
        }
        let buffer: any MTLBuffer
        let bucketBytes: Int
        weak var pool: MetalBufferPool?
        let flags = Mutex<Flags>(.init())

        init(buffer: any MTLBuffer, bucketBytes: Int, pool: MetalBufferPool) {
            self.buffer = buffer
            self.bucketBytes = bucketBytes
            self.pool = pool
        }

        func attach(to commandBuffer: any MTLCommandBuffer) {
            flags.withLock { $0.pendingCommands += 1 }
            commandBuffer.addCompletedHandler { [self] _ in
                let shouldRecycle = self.flags.withLock { f -> Bool in
                    f.pendingCommands = max(0, f.pendingCommands - 1)
                    guard f.ownerDone && f.pendingCommands == 0 && !f.discarded && !f.recycled else {
                        return false
                    }
                    f.recycled = true
                    return true
                }
                if shouldRecycle {
                    self.pool?.release(self.buffer, bucketBytes: self.bucketBytes)
                }
            }
        }

        func ownerFinished() {
            let shouldRecycle = flags.withLock { f -> Bool in
                f.ownerDone = true
                guard f.pendingCommands == 0 && !f.discarded && !f.recycled else { return false }
                f.recycled = true
                return true
            }
            if shouldRecycle {
                pool?.release(buffer, bucketBytes: bucketBytes)
            }
        }

        func discard() {
            flags.withLock { $0.discarded = true }
        }
    }

    private let coordinator: Coordinator

    init(buffer: any MTLBuffer, bucketBytes: Int, pool: MetalBufferPool) {
        self.buffer = buffer
        self.bucketBytes = bucketBytes
        self.coordinator = Coordinator(buffer: buffer, bucketBytes: bucketBytes, pool: pool)
    }

    func markInFlight(on commandBuffer: any MTLCommandBuffer) {
        coordinator.attach(to: commandBuffer)
    }

    func discard() {
        coordinator.discard()
    }

    deinit {
        coordinator.ownerFinished()
    }
}

/// Power-of-two size-bucketed `MTLHeap` + freelist pool for transient Metal
/// activations and scratch tensors. Automatically purges idle buffers when
/// iOS delivers a memory warning via `ExecutionLifecycle`.
final class MetalBufferPool: @unchecked Sendable {
    struct Stats: Equatable, Sendable {
        let hits: Int
        let misses: Int
        let pooledBytes: Int
        let cachedBuffers: Int
    }

    private struct State: Sendable {
        var buckets: [Int: [MetalAllocation]] = [:]
        var pooledBytes: Int = 0
        var hits: Int = 0
        var misses: Int = 0
    }

    private let device: any MTLDevice
    private let storageMode: MTLStorageMode
    private let maxPooledBytes: Int
    private let maxSingleBufferBytes: Int
    private let heap: (any MTLHeap)?
    private let state = Mutex<State>(.init())
    private var warningToken: UUID?

    init(
        device: any MTLDevice,
        storageMode: MTLStorageMode = .shared,
        heapBytes: Int = 32 << 20,
        maxPooledBytes: Int = 64 << 20
    ) {
        self.device = device
        self.storageMode = storageMode
        self.maxPooledBytes = max(4 << 20, maxPooledBytes)
        self.maxSingleBufferBytes = max(1 << 20, maxPooledBytes / 2)

        let descriptor = MTLHeapDescriptor()
        descriptor.size = max(4 << 20, heapBytes)
        descriptor.storageMode = storageMode
        descriptor.type = .automatic
        descriptor.hazardTrackingMode = .tracked
        self.heap = device.makeHeap(descriptor: descriptor)

        warningToken = ExecutionLifecycle.shared.registerMemoryWarningHandler { [weak self] in
            self?.purge()
        }
    }

    deinit {
        if let token = warningToken {
            ExecutionLifecycle.shared.unregisterMemoryWarningHandler(token)
        }
    }

    static func bucketSize(for bytes: Int) -> Int {
        let minimum = 256
        guard bytes > minimum else { return minimum }
        let shifted = UInt(bytes - 1)
        let bit = UInt.bitWidth - shifted.leadingZeroBitCount
        guard bit < Int.bitWidth - 1 else { return bytes }
        return 1 << bit
    }

    func acquire(bytes: Int) throws -> PooledMetalBuffer {
        try require(bytes > 0 && bytes <= device.maxBufferLength, "Metal pooled allocation out of range")
        let rawBucket = Self.bucketSize(for: bytes)
        let bucket = rawBucket <= device.maxBufferLength ? rawBucket : bytes
        let recycled: MetalAllocation? = state.withLock { s in
            guard var list = s.buckets[bucket], let item = list.popLast() else {
                s.misses += 1
                return nil
            }
            s.buckets[bucket] = list
            s.pooledBytes = max(0, s.pooledBytes - bucket)
            s.hits += 1
            return item
        }
        if let recycled {
            return PooledMetalBuffer(buffer: recycled.buffer, bucketBytes: bucket, pool: self)
        }
        let options: MTLResourceOptions = storageMode == .private ? .storageModePrivate : .storageModeShared
        let allocated: (any MTLBuffer)?
        if let heap, bucket <= heap.maxAvailableSize(alignment: 256) {
            allocated = heap.makeBuffer(length: bucket, options: options)
                ?? device.makeBuffer(length: bucket, options: options)
        } else {
            allocated = device.makeBuffer(length: bucket, options: options)
        }
        guard let buffer = allocated else { throw AdmissionFailure.insufficientMemory }
        return PooledMetalBuffer(buffer: buffer, bucketBytes: bucket, pool: self)
    }

    fileprivate func release(_ buffer: any MTLBuffer, bucketBytes: Int) {
        guard bucketBytes <= maxSingleBufferBytes else { return }
        let wrapped = MetalAllocation(buffer)
        state.withLock { s in
            guard s.pooledBytes + bucketBytes <= maxPooledBytes else { return }
            s.buckets[bucketBytes, default: []].append(wrapped)
            s.pooledBytes += bucketBytes
        }
    }

    func purge() {
        state.withLock { s in
            s.buckets.removeAll(keepingCapacity: false)
            s.pooledBytes = 0
        }
    }

    var stats: Stats {
        state.withLock { s in
            let count = s.buckets.values.reduce(0) { $0 + $1.count }
            return Stats(hits: s.hits, misses: s.misses, pooledBytes: s.pooledBytes, cachedBuffers: count)
        }
    }
}

/// RAII lease tying a persistent `MTLBuffer` to a `ResidencyManager`.
/// Automatically removes the allocation from the `MTLResidencySet` on `deinit`
/// so unloading models never leaks pinned GPU memory.
final class ResidentBufferLease: @unchecked Sendable {
    let buffer: any MTLBuffer
    private weak var manager: ResidencyManager?

    init(buffer: any MTLBuffer, manager: ResidencyManager) {
        self.buffer = buffer
        self.manager = manager
        manager.add(buffer)
    }

    deinit {
        manager?.remove(buffer)
    }
}

/// Manages a Metal `MTLResidencySet` attached to the command queue so persistent
/// weight buffers, heaps, and KV allocations are made resident in bulk rather
/// than tracked per-dispatch by the driver. Uses per-allocation reference
/// counting so overlapping leases on the same buffer never evict it early.
final class ResidencyManager: @unchecked Sendable {
    private let residencySet: (any MTLResidencySet)?
    private let refCounts = Mutex<[ObjectIdentifier: Int]>([:])

    init(device: any MTLDevice, queue: any MTLCommandQueue, label: String = "AdaptiveInference.Residency") {
        let descriptor = MTLResidencySetDescriptor()
        descriptor.label = label
        descriptor.initialCapacity = 64
        if let set = try? device.makeResidencySet(descriptor: descriptor) {
            queue.addResidencySet(set)
            set.requestResidency()
            residencySet = set
        } else {
            residencySet = nil
        }
    }

    deinit {
        residencySet?.endResidency()
    }

    func lease(_ buffer: any MTLBuffer) -> ResidentBufferLease {
        ResidentBufferLease(buffer: buffer, manager: self)
    }

    func add(_ allocation: any MTLAllocation) {
        guard let residencySet else { return }
        let key = ObjectIdentifier(allocation)
        refCounts.withLock { counts in
            let next = (counts[key] ?? 0) + 1
            counts[key] = next
            if next == 1 {
                residencySet.addAllocation(allocation)
                residencySet.commit()
            }
        }
    }

    func add(_ allocations: [any MTLAllocation]) {
        guard let residencySet, !allocations.isEmpty else { return }
        refCounts.withLock { counts in
            var newlyAdded = [any MTLAllocation]()
            for allocation in allocations {
                let key = ObjectIdentifier(allocation)
                let next = (counts[key] ?? 0) + 1
                counts[key] = next
                if next == 1 { newlyAdded.append(allocation) }
            }
            if !newlyAdded.isEmpty {
                residencySet.addAllocations(newlyAdded)
                residencySet.commit()
            }
        }
    }

    func remove(_ allocation: any MTLAllocation) {
        guard let residencySet else { return }
        let key = ObjectIdentifier(allocation)
        refCounts.withLock { counts in
            guard let current = counts[key], current > 0 else { return }
            if current == 1 {
                counts.removeValue(forKey: key)
                residencySet.removeAllocation(allocation)
                residencySet.commit()
            } else {
                counts[key] = current - 1
            }
        }
    }

    var allocationCount: Int { refCounts.withLock { $0.count } }
    var allocatedSize: UInt64 { residencySet?.allocatedSize ?? 0 }
}
