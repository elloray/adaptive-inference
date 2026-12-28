import CoreAI
import Foundation
import Synchronization

/// One session's private bindings. A live frame and its tentative replacement
/// hold separate leases until the session publishes the new owner.
struct ProgramFrame: Sendable {
    let placement: ProgramPlacement
    var owner: Program { placement.owner }
    let native: ProgramState?
    var carry = [String: NDArray]()
    private let lease: MemoryBudget.Reservation?

    init(_ placement: ProgramPlacement, first: String, budget: MemoryBudget?) throws {
        guard let descriptor = placement.owner.descriptors[first],
            placement.cost.owner == .coreAI(placement.preference) else { throw AdmissionFailure.unavailable }
        self.placement = placement
        lease = try budget?.reserve(placement.bytes)
        native = descriptor.stateNames.isEmpty
            ? nil : try placement.owner.makeBoundState(for: first, descriptors: placement.native)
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
        guard bytes > 0 else { throw AdmissionFailure.unavailable }
        original = from
        alternate = to
        self.contract = contract
        logicalBytes = bytes
        self.budget = budget
    }

    func move(_ source: ProgramFrame, resources: Resources) throws -> ProgramFrame {
        let target: ProgramPlacement
        if source.owner === reference { target = alternate }
        else if source.owner === candidate { target = original }
        else { throw AdmissionFailure.unavailable }

        guard Set(source.carry.keys) == Set(target.carry.keys)
        else { throw AdmissionFailure.unavailable }
        guard target.bytes <= budget.remaining, target.bytes <= resources.available / 2
        else { throw AdmissionFailure.insufficientMemory }
        try Task.checkCancellation()
        var next = try ProgramFrame(target, first: contract.prefill, budget: budget)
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
            guard let d = target.carry[name] else {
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
