import CoreAI
import Foundation
import Synchronization

/// Reserve the resumed output before copying a live session. Settle its
/// actual padded extent without releasing and reacquiring the whole grant.
/// A published frame never resizes an earlier frame's grant.
final class ProgramUpdateLease: Sendable {
    let budget: MemoryBudget
    private let held = Mutex(0)

    init(_ bytes: Int, in budget: MemoryBudget) throws {
        self.budget = budget
        try settle(bytes)
    }

    fileprivate func settle(_ bytes: Int) throws {
        guard bytes >= 0 else { throw AdmissionFailure.insufficientMemory }
        try held.withLock { prior in
            if bytes > prior { try budget.acquire(bytes - prior) }
            if bytes < prior { budget.release(prior - bytes) }
            prior = bytes
        }
    }

    deinit { budget.release(held.withLock { $0 }) }
}

/// Only immutable snapshots within a single session can share a lease.
/// Retained outputs live across steps. A feedback input survives until the
/// next output is installed. No native cell or pending write is shared.
fileprivate struct SnapshotCharges: Sendable {
    var fixedPrompt, dynamicPrompt: MemoryBudget.Reservation?
    var feedback: ProgramUpdateLease?
}

/// One session's private bindings. A live frame and its tentative replacement
/// keep independent writers until the session publishes the new owner.
struct ProgramFrame: Sendable {
    private(set) var placement: ProgramPlacement
    var owner: Program { placement.owner }
    let native: ProgramState?
    fileprivate(set) var carry = [String: NDArray]()
    private let lease: MemoryBudget.Reservation?
    fileprivate let budget: MemoryBudget?
    fileprivate let fixedPrompt: MemoryBudget.Reservation?
    fileprivate var retained: MemoryBudget.Reservation?
    fileprivate var feedback: ProgramUpdateLease?
    private var upcoming: ProgramUpdateLease?

    init(
        _ placement: ProgramPlacement, first: String, budget: MemoryBudget?, reservingNext: Int = 0
    ) throws {
        try self.init(placement, first: first, budget: budget, reservingNext: reservingNext, sharing: .init())
    }

    fileprivate init(
        _ placement: ProgramPlacement, first: String, budget: MemoryBudget?, reservingNext: Int,
        sharing: SnapshotCharges
    ) throws {
        guard let descriptor = placement.owner.descriptors[first],
            placement.cost.owner == .coreAI(placement.preference) else { throw AdmissionFailure.unavailable }
        self.placement = placement
        self.budget = budget
        let promptBytes = placement.fixed.retainedBytes ?? 0
        // Fixed feedback still needs a successor slot on the destination.
        lease = try budget?.reserve(placement.fixed.stateBytes - promptBytes)
        if let shared = sharing.fixedPrompt { fixedPrompt = shared }
        else { fixedPrompt = promptBytes > 0 ? try budget?.reserve(promptBytes) : nil }
        native = descriptor.stateNames.isEmpty
            ? nil : try placement.owner.makeBoundState(for: first, placement: placement)
        if let budget {
            retained = sharing.dynamicPrompt
            feedback = sharing.feedback
            if retained == nil && placement.live.retained > 0 {
                retained = try budget.reserve(placement.live.retained)
            }
            if feedback == nil && placement.live.feedback > 0 {
                feedback = try ProgramUpdateLease(placement.live.feedback, in: budget)
            }
            if reservingNext > 0 { upcoming = try ProgramUpdateLease(reservingNext, in: budget) }
        }
    }

    /// The new explicit output coexists with the old input. Acquire at
    /// least its known logical lower bound before submitting a decode.
    func prepareUpdate() throws -> ProgramUpdateLease? {
        if let upcoming { return upcoming }
        guard let budget, placement.live.updateBytes > 0 else { return nil }
        return try ProgramUpdateLease(placement.live.updateBytes, in: budget)
    }

    /// Validate every edge before committing any of them. A retained
    /// tensor is charged once. Output-dependent padding and growth are
    /// charged as soon as the runtime exposes them.
    mutating func install(
        _ values: [String: NDArray], decoding: Bool, provision: ProgramUpdateLease? = nil
    ) throws {
        let old = placement.live
        var shapes = [String: [Int]]()
        for name in placement.deferred.keys {
            guard let tensor = values[name] else { throw AdaptiveError("missing dynamic feedback") }
            shapes[name] = tensor.shape
        }
        let next = try placement.resolving(
            shapes, decoding: decoding, previous: decoding ? old : nil, values: values)
        guard values.count == next.carry.count else { throw AdaptiveError("incomplete recurrent output") }
        for (name, value) in values { try next.validate(value, for: name) }
        if let budget, !next.deferred.isEmpty {
            guard !decoding || next.live.retained == old.retained else {
                throw AdaptiveError("inconsistent retained allocation")
            }
            let hold = !decoding && next.live.retained > 0 ? try budget.reserve(next.live.retained) : retained
            if let provision {
                guard provision.budget === budget, provision !== feedback else { throw AdmissionFailure.unavailable }
                try provision.settle(next.live.feedback)
                feedback = provision
            } else if next.live.feedback > 0 {
                feedback = try ProgramUpdateLease(next.live.feedback, in: budget)
            }
            retained = hold
            upcoming = nil
        }
        carry = values
        placement = next
    }

    /// Used only by generated comparisons. Live session state is never
    /// submitted to a second inference for verification.
    func agrees(with other: ProgramFrame) throws -> Bool {
        guard try ProgramResponse.matches(carry, other.carry) else { return false }
        switch (native, other.native) {
        case (nil, nil): return true
        case (.some(let a), .some(let b)):
            guard a.isValid, b.isValid, a.cells.keys == b.cells.keys else { return false }
            for (name, cell) in a.cells {
                guard let peer = b.cells[name],
                    let x = cell.array.withLock({ $0 }), let y = peer.array.withLock({ $0 }),
                    try ProgramResponse.matches([name: x], [name: y]) else { return false }
            }
            return true
        default: return false
        }
    }
}

/// A numerical/shape comparison authorizes only the transport actually used.
/// This description can enter a plan. The arrays and reservations cannot.
struct ProgramTransport: Equatable, Sendable {
    let logical, forwarded, additional: Int
    let shared: Set<String>
    var copied: Int { logical - forwarded }

    func matches(_ live: Self) -> Bool {
        shared == live.shared && (copied == 0) == (live.copied == 0)
    }
}

/// A pair is constructed from specializations of the same verified artifact.
/// Physical addresses, device-private formats and hidden compiler allocations
/// are never used as a serialization format.
struct ProgramTransfer: Sendable {
    let original, alternate: ProgramPlacement
    var reference: Program { original.owner }
    var candidate: Program { alternate.owner }
    let contract: SequenceSession.Contract
    let logicalBytes: Int
    let budget: MemoryBudget

    static func canCopy(_ a: NDArrayDescriptor, _ b: NDArrayDescriptor) -> Bool {
        !a.hasDynamicShape && !b.hasDynamicShape && a.shape == b.shape && a.scalarType == b.scalarType
            && a.interleaveLayout == nil && b.interleaveLayout == nil && a.scalarType.probeWidth != nil
    }

    init(
        reference: Program, candidate: Program, contract: SequenceSession.Contract, budget: MemoryBudget
    ) throws {
        guard reference !== candidate, reference.preference != candidate.preference,
            let digest = reference.artifactDigest, candidate.artifactDigest == digest
        else { throw AdmissionFailure.unavailable }
        let from = try ProgramPlacement(owner: reference, contract: contract)
        let to = try ProgramPlacement(owner: candidate, contract: contract)
        var bytes = 0
        func charge(_ spec: NDArrayDescriptor, _ target: NDArrayDescriptor) throws {
            guard Self.canCopy(spec, target), let width = spec.scalarType.probeWidth else {
                throw AdmissionFailure.unavailable
            }
            let n = try product(spec.shape + [width])
            guard n <= min(spec.minimumByteCount, target.minimumByteCount),
                n <= min(from.bytes, to.bytes) - bytes else {
                throw AdmissionFailure.insufficientMemory
            }
            bytes += n
        }
        for (name, port) in from.native {
            guard let target = to.native[name] else { throw AdmissionFailure.unavailable }
            try charge(port, target)
        }
        for (name, port) in from.carry {
            guard let target = to.carry[name] else { throw AdmissionFailure.unavailable }
            try charge(port, target)
        }
        guard from.deferred.keys == to.deferred.keys, bytes > 0 || !from.deferred.isEmpty else {
            throw AdmissionFailure.unavailable
        }
        for (name, spec) in from.deferred {
            guard let other = to.deferred[name], spec.compatible(with: other) else {
                throw AdmissionFailure.unavailable
            }
        }
        original = from
        alternate = to
        self.contract = contract
        logicalBytes = bytes
        self.budget = budget
    }

    /// The fixed contribution can be zero for an all-dynamic cache.
    /// No move is priced from an unresolved descriptor.
    func liveBytes(_ placement: ProgramPlacement) throws -> Int {
        guard placement.owner === reference || placement.owner === candidate,
            placement.live.shapes.count == original.deferred.count,
            placement.live.logical <= Int.max - logicalBytes,
            logicalBytes + placement.live.logical > 0 else { throw AdmissionFailure.unavailable }
        return logicalBytes + placement.live.logical
    }

    /// A forecast is arithmetic on checked shapes only. It never asks
    /// Core AI to resolve or allocate a speculative future tensor.
    func projectedBytes(_ shapes: [String: [Int]]) throws -> Int {
        guard shapes.count == original.deferred.count else { throw AdmissionFailure.unavailable }
        var result = logicalBytes
        for (name, shape) in shapes {
            guard let port = original.deferred[name] else { throw AdmissionFailure.unavailable }
            let spec = ProgramTensor(shape: shape, type: port.input.scalarType)
            guard spec.matches(port.input), spec.matches(port.update ?? port.prompt) else {
                throw AdmissionFailure.unavailable
            }
            let bytes = try spec.bytes
            guard bytes <= min(Int(Int32.max), Int.max - result) else { throw AdmissionFailure.insufficientMemory }
            result += bytes
        }
        return result
    }

    /// Inspect the runtime array as well as both port ABIs. Shape alone
    /// does not tell us whether the destination wants a different packing.
    static func canForward(_ value: NDArray, from source: NDArrayDescriptor, to target: NDArrayDescriptor) -> Bool {
        canCopy(source, target) && source == target && value.interleaveLayout == nil
            && value.scalarType == target.scalarType && value.shape == target.shape
            && value.strides == target.preferredStrides
    }

    /// Short-lived, request-local snapshot. The price and commit must use the
    /// same tensors. Never store this in ProgramHistory or a global cache.
    struct Prepared: Sendable {
        fileprivate let source: ProgramFrame
        fileprivate let target: ProgramPlacement
        fileprivate let charges: SnapshotCharges
        fileprivate let first: String
        fileprivate let budget: MemoryBudget
        let traffic: ProgramTransport

        func move(resources: Resources, nextUpdateBytes: Int? = nil) throws -> ProgramFrame {
            let room = min(budget.remaining, resources.available / 2)
            let upcoming = nextUpdateBytes.map { max($0, target.live.feedback) } ?? 0
            guard traffic.additional <= room,
                max(upcoming, target.live.updateBytes) <= room - traffic.additional
            else { throw AdmissionFailure.insufficientMemory }
            try Task.checkCancellation()
            var next = try ProgramFrame(
                target, first: first, budget: budget, reservingNext: upcoming, sharing: charges)
            if let native = source.native {
                guard native.isValid, source.owner.owns(native), let other = next.native,
                    native.cells.keys == other.cells.keys else { throw AdmissionFailure.unavailable }
                for (name, cell) in native.cells {
                    try Task.checkCancellation()
                    guard let destination = other.cells[name],
                        ProgramTransfer.canCopy(cell.descriptor, destination.descriptor),
                        let x = cell.array.withLock({ $0 }) else { throw AdmissionFailure.unavailable }
                    try destination.array.withLock { storage in
                        guard var y = storage.take() else { throw AdmissionFailure.unavailable }
                        try ProgramBlocks.copy(x, into: &y)
                        storage = y
                    }
                }
            } else if next.native != nil { throw AdmissionFailure.unavailable }
            for (name, value) in source.carry {
                try Task.checkCancellation()
                if traffic.shared.contains(name) {
                    // Forward the finished NDArray as an ordinary input.
                    // Core AI may still stage it internally.
                    next.carry[name] = value
                } else {
                    guard let d = target.carry[name] else { throw AdmissionFailure.unavailable }
                    var output = try ProgramState.zeroed(d)
                    try ProgramBlocks.copy(value, into: &output)
                    next.carry[name] = output
                }
            }
            try Task.checkCancellation()
            return next
        }
    }

    func prepare(_ source: ProgramFrame) throws -> Prepared {
        let base: ProgramPlacement
        if source.owner === reference { base = alternate }
        else if source.owner === candidate { base = original }
        else { throw AdmissionFailure.unavailable }
        let state = source.placement.live
        let target = try base.resolving(state.shapes, decoding: state.decoding, previous: state)
        let logical = try liveBytes(source.placement)
        guard source.carry.count == target.carry.count,
            try logical == liveBytes(target) else { throw AdmissionFailure.unavailable }
        var shared = Set<String>(), forwarded = 0
        for (name, value) in source.carry {
            guard let d = target.carry[name], let src = source.placement.carry[name], Self.canCopy(src, d) else {
                throw AdmissionFailure.unavailable
            }
            try target.validate(value, for: name)
            if Self.canForward(value, from: src, to: d) {
                let bytes = try ProgramTensor(shape: d.shape, type: d.scalarType).bytes
                guard bytes <= logical - forwarded else { throw AdmissionFailure.insufficientMemory }
                shared.insert(name)
                forwarded += bytes
            }
        }
        // Per-group charging: a partial match can avoid copies of individual
        // arrays, but releases no admission headroom for the entire group.
        var charges = SnapshotCharges()
        var additional = target.bytes
        if source.budget === budget {
            let prompt = Set(contract.retained.keys)
            let dynamic = Set(target.deferred.keys)
            if let hold = source.fixedPrompt, hold.bytes == target.fixed.retainedBytes,
                prompt.subtracting(dynamic).isSubset(of: shared) {
                charges.fixedPrompt = hold
                additional -= hold.bytes
            }
            if let hold = source.retained, hold.bytes == target.live.retained,
                prompt.intersection(dynamic).isSubset(of: shared) {
                charges.dynamicPrompt = hold
                additional -= hold.bytes
            }
            if let hold = source.feedback, state.feedback == target.live.feedback,
                dynamic.subtracting(prompt).isSubset(of: shared) {
                charges.feedback = hold
                additional -= state.feedback
            }
        }
        guard additional >= 0 else { throw AdmissionFailure.insufficientMemory }
        return Prepared(
            source: source, target: target, charges: charges, first: contract.prefill, budget: budget,
            traffic: ProgramTransport(
                logical: logical, forwarded: forwarded, additional: additional, shared: shared))
    }

    func move(
        _ source: ProgramFrame, resources: Resources, nextUpdateBytes: Int? = nil
    ) throws -> ProgramFrame {
        try prepare(source).move(resources: resources, nextUpdateBytes: nextUpdateBytes)
    }
}

/// Preserve the synchronous preference API while an actor owns the mutable
/// bindings. Publish only after a complete prefill or decode has succeeded.
final class PublishedProgram: Sendable {
    private let value: Mutex<ProgramPlacement>
    init(_ initial: ProgramPlacement) { value = Mutex(initial) }
    var current: ProgramPlacement { value.withLock { $0 } }
    func publish(_ placement: ProgramPlacement) { value.withLock { $0 = placement } }
}
