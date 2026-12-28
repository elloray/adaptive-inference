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

/// One session's private bindings. A live frame and its tentative replacement
/// hold separate leases until the session publishes the new owner.
struct ProgramFrame: Sendable {
    private(set) var placement: ProgramPlacement
    var owner: Program { placement.owner }
    let native: ProgramState?
    var carry = [String: NDArray]()
    private let lease: MemoryBudget.Reservation?
    private let budget: MemoryBudget?
    private var retained: MemoryBudget.Reservation?
    private var feedback, upcoming: ProgramUpdateLease?

    init(
        _ placement: ProgramPlacement, first: String, budget: MemoryBudget?, reservingNext: Int = 0
    ) throws {
        guard let descriptor = placement.owner.descriptors[first],
            placement.cost.owner == .coreAI(placement.preference) else { throw AdmissionFailure.unavailable }
        self.placement = placement
        self.budget = budget
        lease = try budget?.reserve(placement.fixed.stateBytes)
        native = descriptor.stateNames.isEmpty
            ? nil : try placement.owner.makeBoundState(for: first, descriptors: placement.native)
        if let budget {
            if placement.live.retained > 0 { retained = try budget.reserve(placement.live.retained) }
            if placement.live.feedback > 0 {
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

    func move(
        _ source: ProgramFrame, resources: Resources, nextUpdateBytes: Int? = nil
    ) throws -> ProgramFrame {
        let base: ProgramPlacement
        if source.owner === reference { base = alternate }
        else if source.owner === candidate { base = original }
        else { throw AdmissionFailure.unavailable }
        let state = source.placement.live
        let target = try base.resolving(state.shapes, decoding: state.decoding, previous: state)
        guard source.carry.count == target.carry.count,
            try liveBytes(source.placement) == liveBytes(target) else { throw AdmissionFailure.unavailable }
        // The source is still leased. Admit the destination and a resumed
        // update together. A lost race is retried only before submission.
        let room = min(budget.remaining, resources.available / 2)
        let upcoming = nextUpdateBytes.map { max($0, target.live.feedback) } ?? 0
        guard target.bytes <= room, max(upcoming, target.live.updateBytes) <= room - target.bytes
        else { throw AdmissionFailure.insufficientMemory }
        try Task.checkCancellation()
        var next = try ProgramFrame(
            target, first: contract.prefill, budget: budget, reservingNext: upcoming)
        if let native = source.native {
            guard native.isValid, source.owner.owns(native), let other = next.native,
                native.cells.keys == other.cells.keys else { throw AdmissionFailure.unavailable }
            for (name, cell) in native.cells {
                try Task.checkCancellation()
                guard let destination = other.cells[name], Self.canCopy(cell.descriptor, destination.descriptor),
                    let x = cell.array.withLock({ $0 }) else { throw AdmissionFailure.unavailable }
                try destination.array.withLock { storage in
                    guard var y = storage.take() else { throw AdmissionFailure.unavailable }
                    try ProgramBlocks.copy(x, into: &y)
                    storage = y
                }
            }
        } else if next.native != nil { throw AdmissionFailure.unavailable }

        for (name, value) in source.carry {
            guard let d = target.carry[name], let src = source.placement.carry[name], Self.canCopy(src, d) else {
                throw AdmissionFailure.unavailable
            }
            var output = try ProgramState.zeroed(d)
            try ProgramBlocks.copy(value, into: &output)
            next.carry[name] = output
        }
        try Task.checkCancellation()
        return next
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
