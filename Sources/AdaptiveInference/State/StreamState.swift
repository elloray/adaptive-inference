import Foundation
import Metal

/// Created anew for every request. It is never stored alongside a prepared
/// graph. A failed submitted chunk invalidates all its layers together.
struct StreamState: Sendable {
    let binding: StreamBinding
    private var leases: [MemoryBudget.Reservation]
    private(set) var capacity, reservedBytes: Int
    private(set) var growths = 0
    private(set) var stateCopyBytes = 0
    private var pages = [String: PagedKV]()
    private var vectors = [String: [Float]]()
    private var histories = [String: Matrix]()
    private var buffers = [String: MetalAllocation]()
    private(set) var position = 0
    private(set) var traffic = TensorResidency()
    private(set) var entrance: StageEntrance?
    private(set) var valid = true

    init(_ binding: StreamBinding) throws {
        self.binding = binding
        capacity = binding.capacity
        reservedBytes = binding.bytes
        leases = [try binding.budget.reserve(binding.bytes)]
        // Every append is bounded by the current parent reservation. The
        // private pool tracks physical page growth without charging it twice.
        let growing = binding.growthLimit > binding.capacity
        let pool = try MemoryBudget(bytes: growing ? binding.budget.limit : binding.bytes)
        for slot in binding.schema.slots {
            if let kernels = binding.kernels {
                buffers[slot.node] = try kernels.allocate(slot, capacity: binding.capacity).map(MetalAllocation.init)
                continue
            }
            switch slot.kind {
            case .keyValue:
                guard let geometry = slot.attention else { throw AdaptiveError("missing attention geometry") }
                let span = min(slot.window ?? binding.capacity, binding.capacity)
                // Tiny initial reservations may have fewer than 16 rows.
                // A fixed single-row page then fits every future allowance.
                // PagedKV sees the logical horizon so a growable prefix never
                // wraps before the true attention window has filled.
                let canExtend = span < min(slot.window ?? binding.growthLimit, binding.growthLimit)
                let size = canExtend && span < 16 ? 1 : GraphStateSchema.pageSize(for: span)
                pages[slot.node] = try PagedKV(
                    attention: geometry, pageSize: size, limit: binding.growthLimit,
                    budget: pool, window: slot.window)
            case .runningSum, .recurrent: vectors[slot.node] = [Float](repeating: 0, count: slot.channels)
            case .position, .convolutionHistory: break
            }
        }
    }

    /// Return the overlap reservation to the session. It must remain alive
    /// until the session publishes the replacement buffers over its old copy.
    mutating func grow(resources: Resources) throws -> MemoryBudget.Reservation? {
        try Task.checkCancellation()
        try require(valid && position == capacity, "state growth requires a full, valid prefix")
        guard resources.available >= binding.stepBytes else { throw AdmissionFailure.insufficientMemory }
        let plan = try StreamExpansion(
            schema: binding.schema, storage: binding.placement.storage, current: capacity,
            limit: binding.growthLimit, reserved: reservedBytes,
            available: min(resources.available - binding.stepBytes, binding.budget.remaining))
        let extra = try binding.budget.reserve(plan.bytes - reservedBytes)
        let temporary = plan.temporaryBytes == 0 ? nil : try binding.budget.reserve(plan.temporaryBytes)
        if let kernels = binding.kernels, !plan.moves.isEmpty {
            buffers = try plan.resized(buffers, using: kernels)
            traffic.sequenceSubmissions += 1
        }
        leases.append(extra)
        capacity = plan.capacity
        reservedBytes = plan.bytes
        growths += 1
        stateCopyBytes += plan.temporaryBytes
        return temporary
    }

    mutating func append(_ input: Matrix) async throws -> Matrix {
        try require(input.columns == binding.program.inputWidth, "invalid streaming input channels")
        return try await consume(rows: input.rows, lastOnly: false, allowMultiRowDecode: false) { range in
            .host(try range.count == input.rows ? input : input.taking(range))
        }
    }

    /// Multi-row speculative verification append on an already-prefilled stream.
    /// Allows `1 ... (capacity - position)` rows in one pass when all layers
    /// support dynamic batch shapes (e.g., sparse-only `MetalExperts` + causal KV).
    mutating func appendBatch(_ input: Matrix) async throws -> Matrix {
        try require(
            position > 0 && input.rows >= 1 && input.rows <= capacity - position
                && input.columns == binding.program.inputWidth,
            "invalid streaming batch append")
        return try await consume(rows: input.rows, lastOnly: false, allowMultiRowDecode: true) { range in
            .host(try range.count == input.rows ? input : input.taking(range))
        }
    }

    /// Returns true if this stream can roll back to `newPosition` in `O(1)`
    /// without losing overwritten sliding-window or non-KV recurrent history.
    func canRollback(to newPosition: Int) -> Bool {
        guard valid && newPosition >= 0 && newPosition <= position else { return false }
        guard binding.schema.slots.allSatisfy({ $0.kind == .keyValue || $0.kind == .position }) else {
            return false
        }
        if binding.kernels == nil {
            return pages.values.allSatisfy { $0.canRollback(to: newPosition) }
        }
        for slot in binding.schema.slots where slot.kind == .keyValue {
            if let window = slot.window, position > min(window, capacity) {
                return false
            }
        }
        return true
    }

    /// Rewinds the committed stream cursor to `newPosition` in `O(1)` for
    /// speculative decoding rejection recovery.
    mutating func rollback(to newPosition: Int) throws {
        try require(canRollback(to: newPosition), "stream state cannot roll back to \(newPosition)")
        if newPosition == position { return }
        if binding.kernels == nil {
            for kv in pages.values {
                try kv.rollback(to: newPosition)
            }
        }
        position = newPosition
    }

    /// A single completed tile can enter the decoder on its existing
    /// backing. The caller handles splitting a larger prefix explicitly.
    mutating func append(activation input: StageActivation) async throws -> Matrix {
        if input.rows > binding.chunkRows, case .host(let x) = input { return try await append(x) }
        try require(input.rows <= binding.chunkRows, "resident activation exceeds decoder tile")
        return try await consume(rows: input.rows, lastOnly: false, observe: position == 0) { _ in input }
    }

    /// The caller can supply a large prompt a tile at a time. Only the final
    /// row leaves the last device. No application inputs enter a cache.
    mutating func prefillLast(_ read: @Sendable (Range<Int>) throws -> Matrix) async throws -> Matrix {
        try require(position == 0, "prefill requires an empty stream")
        return try await consume(rows: binding.promptRows, lastOnly: true) { .host(try read($0)) }
    }

    private mutating func consume(
        rows: Int, lastOnly: Bool, observe: Bool = false, allowMultiRowDecode: Bool = false,
        read: @Sendable (Range<Int>) throws -> StageActivation
    ) async throws -> Matrix {
        let program = binding.program
        let validRows = position == 0 ? (rows == binding.promptRows) : (allowMultiRowDecode ? (rows >= 1) : (rows == 1))
        guard valid, validRows, rows <= capacity - position,
            let width = program.graph.shapes[program.output]?.dimensions.last
        else { throw AdaptiveError("invalid streaming append") }
        try Task.checkCancellation()
        var output = [Float]()
        if !lastOnly && rows > binding.chunkRows { output.reserveCapacity(try product([rows, width])) }
        do {
            for start in stride(from: 0, to: rows, by: binding.chunkRows) {
                try Task.checkCancellation()
                let end = min(start + binding.chunkRows, rows)
                let input = try read(start..<end)
                // A one-row prompt tail still belongs to prefill. The cursor,
                // never the tile shape, selects the continuation schedule.
                let local = binding.placement.promptOnlyRegions && position >= binding.promptRows
                let path = local ? GeneratedPath.empty : binding.placement.path
                let prepared: [RegionExecutable]? = (local || path.blocks.isEmpty) ? [] : binding.prepared[input.rows]
                guard input.rows == end - start, input.columns == program.inputWidth, let blocks = prepared
                else { throw AdaptiveError("invalid chunk or missing specialization") }
                // Each layer sees this chunk and its own committed prefix.
                // Discarding an intermediate tile still observes its fence.
                var values = ActivationStore(activation: input, observingInput: observe)
                let experts: [String: ExpertExecution]
                if let phases = binding.placement.experts {
                    let mode = position < binding.promptRows ? phases.prompt.mode : phases.decode.mode
                    let direct = binding.experts[.init(rows: input.rows, mode: mode)]
                    let fallback = (mode == .gpu) ? binding.experts[.init(rows: 1, mode: .gpu)] : nil
                    if let items = direct {
                        experts = items
                    } else if let items = fallback, items.values.allSatisfy({ $0.shared == nil }) {
                        experts = items
                    } else {
                        throw AdaptiveError("missing expert phase")
                    }
                } else { experts = [:] }
                try await execute(&values, path: path, blocks: blocks, experts: experts)
                if observe { entrance = values.entrance }
                try Task.checkCancellation()
                position += input.rows
                if lastOnly && end < rows {
                    traffic.record(values.traffic)
                    continue
                }
                let y = try lastOnly ? values.lastRow(program.output) : values.host(program.output)
                try require(
                    y.rows == (lastOnly ? 1 : input.rows) && y.columns == width, "unexpected streaming output shape")
                traffic.record(values.traffic)
                if lastOnly || input.rows == rows { return y }
                output.append(contentsOf: y.elements)
            }
            return try Matrix(rows: rows, columns: width, output)
        } catch {
            valid = false
            for cache in pages.values { cache.invalidate() }
            throw error
        }
    }

    /// Consecutive Metal encoders share a command buffer, including in
    /// mixed placements. Fence before a different executor can observe any
    /// output, on budget pressure, and before returning to the caller.
    private mutating func execute(
        _ values: inout ActivationStore, path: GeneratedPath, blocks: [RegionExecutable],
        experts: [String: ExpertExecution]
    ) async throws {
        let program = binding.program
        let resident = binding.placement.residentRows
        let useLayout = !path.blocks.isEmpty || binding.placement.experts != nil
        let layout = useLayout ? binding.placement.layout : SequenceLayout.rows
        guard !resident || binding.kernels?.residentRows != nil else {
            throw AdaptiveError("resident sequence not prepared")
        }
        var pending = SequenceCommands(limit: binding.commandBudget)
        for (index, step) in program.steps.enumerated() {
            try Task.checkCancellation()
            let consumed: [String]
            if let layer = experts[step.name] {
                try pending.finish(&values)
                guard let metal = binding.metal else { throw AdaptiveError("missing Metal expert executor") }
                try await values.dispatch(
                    layer, input: step.inputs[0], output: step.name, metal: metal,
                    checking: binding.checkingExperts ? program.weights : nil)
                consumed = step.inputs
            } else if let slot = path.owner[step.name] {
                let region = path.blocks[slot].region
                if step.name != region.output { continue }
                try pending.finish(&values)
                try await values.dispatch(blocks[slot], region: region, metal: binding.metal)
                consumed = [region.input]
            } else if let kernels = binding.kernels, resident || MetalSequence.handles(step.kernel) {
                let args = try step.inputs.map {
                    try values.device($0, layout.input($0, to: step.kernel), metal: kernels.metal, consumer: .metal)
                }
                let batch = try pending.next(kernels.metal)
                let y = try kernels.apply(
                    step.kernel, inputs: args, state: buffers[step.name]?.buffer,
                    start: position, capacity: capacity, batch: batch, outputOrder: layout.output(step.name))
                values.store(step.name, y, producer: .metal)
                try pending.encoded(bytes: y.bytes, store: &values)
                consumed = step.inputs
            } else {
                try pending.finish(&values)
                let args = try step.inputs.map { try values.host($0) }
                let result: Matrix
                switch step.kernel {
                case .attention(_, causal: true, window: _):
                    guard let kv = pages[step.name], kv.length == position else {
                        throw AdaptiveError("KV position diverged")
                    }
                    if position == 0 {
                        result = try kv.prefill(query: args[0], key: args[1], value: args[2])
                    } else {
                        result = try kv.decode(query: args[0], key: args[1], value: args[2])
                    }
                case .convolution(let conv, let name):
                    guard let filter = program.weights[name], conv.right == 0,
                        (histories[step.name]?.rows ?? 0) == min(position, conv.left)
                    else { throw AdaptiveError("inconsistent convolution state") }
                    let x = args[0]
                    result = try conv.evaluate(x, filter: filter, history: histories[step.name])
                    histories[step.name] = try conv.suffix(x, after: histories[step.name])
                case .recurrent(let layer):
                    guard var state = vectors[step.name] else { throw AdaptiveError("missing recurrent state") }
                    result = try layer.evaluate(args[0], weights: program.weights, state: &state)
                    vectors[step.name] = state
                case .cumulativeSum(let exclusive):
                    guard var sum = vectors[step.name] else { throw AdaptiveError("missing accumulator") }
                    result = try args[0].cumulativeSum(exclusive: exclusive, state: &sum)
                    vectors[step.name] = sum
                default:
                    result = try step.kernel.evaluate(args, weights: program.weights, position: position)
                }
                values.store(step.name, result)
                consumed = step.inputs
            }
            for name in consumed where (program.graph.lastUse[name] ?? Int.max) <= index + 1 {
                values.release(name)
            }
        }
        try pending.finish(&values)
    }
}

extension StreamBinding {
    /// Closed requests and interactive decoding share the exact same code,
    /// including first-call allocation and final tensor materialization.
    func run(_ prompt: Matrix, continuation: Matrix?) async throws -> Matrix {
        try await runReporting(prompt, continuation: continuation).output
    }

    func runReporting(_ prompt: Matrix, continuation: Matrix?) async throws
        -> (output: Matrix, residency: TensorResidency)
    {
        var state = try makeState()
        let first = try await state.append(prompt)
        guard let continuation else { return (first, state.traffic) }
        let count = first.rows + continuation.rows
        var elements = first.elements
        elements.reserveCapacity(try product([count, first.columns]))
        for row in 0..<continuation.rows {
            let token = try continuation.taking(row..<(row + 1))
            let y = try await state.append(token)
            elements.append(contentsOf: y.elements)
        }
        return (try Matrix(rows: count, columns: first.columns, elements), state.traffic)
    }
}

extension StreamState {
    /// The source remains authoritative until the caller publishes the
    /// return value. A failed transfer never mutates the source.
    func transferred(_ layout: KVTransfer, to target: StreamBinding) throws -> StreamState {
        let upload = target.placement.storage == .privateMetal
        guard valid, let metal = binding.metal, target.owner == binding.owner, target.capacity >= capacity,
            position < target.capacity, target.capacity <= target.growthLimit, layout.position == position,
            layout.metalCapacity == (upload ? target.capacity : capacity), target.budget === binding.budget,
            target.growthLimit == binding.growthLimit, target.schema == binding.schema,
            target.interface == binding.interface, target.outputScratch == binding.outputScratch,
            binding.placement.storage != target.placement.storage else { throw AdmissionFailure.unavailable }
        var result = try target.makeState()
        let device = upload ? result.buffers : buffers
        let staging = try metal.buffer(layout.bytes)
        let copies = try layout.segments.map { span -> (KVTransfer.Segment, any MTLBuffer) in
            guard let memory = device[span.name]?.buffer, memory.device === metal.device,
                span.device <= memory.length - span.bytes, span.shared <= staging.length - span.bytes
            else { throw AdmissionFailure.unavailable }
            return (span, memory)
        }
        if upload { try pack(layout, into: staging) }
        try Task.checkCancellation()
        let command = try metal.commandBuffer()
        guard let blit = command.makeBlitCommandEncoder() else { throw AdmissionFailure.unavailable }
        for (span, memory) in copies {
            blit.copy(
                from: upload ? staging : memory, sourceOffset: upload ? span.shared : span.device,
                to: upload ? memory : staging, destinationOffset: upload ? span.device : span.shared, size: span.bytes)
        }
        blit.endEncoding()
        try metal.finish(command)
        try Task.checkCancellation()
        if !upload { try result.restore(layout, from: staging, at: position) }
        result.position = position
        result.growths = growths + (target.capacity > capacity ? 1 : 0)
        result.stateCopyBytes = stateCopyBytes
        result.traffic = traffic
        result.traffic.sequenceSubmissions += 1
        return result
    }

    private func pack(_ layout: KVTransfer, into staging: any MTLBuffer) throws {
        for part in layout.parts {
            try Task.checkCancellation()
            let data: [Float]?
            switch part.content {
            case .kv:
                guard let page = pages[part.name] else { throw AdmissionFailure.unavailable }
                try page.pack(into: staging, offset: part.offset, position: position)
                continue
            case .vector: data = vectors[part.name]
            case .history(let rows, let columns):
                guard let history = histories[part.name], history.rows == rows, history.columns == columns else {
                    throw AdmissionFailure.unavailable
                }
                data = history.elements
            }
            guard let data, data.count == part.bytes / MemoryLayout<Float>.stride else {
                throw AdmissionFailure.unavailable
            }
            _ = data.withUnsafeBytes {
                memcpy(staging.contents().advanced(by: part.offset), $0.baseAddress!, part.bytes)
            }
        }
    }

    private mutating func restore(_ layout: KVTransfer, from staging: any MTLBuffer, at cursor: Int) throws {
        for part in layout.parts {
            try Task.checkCancellation()
            let count = part.bytes / MemoryLayout<Float>.stride
            let pointer = staging.contents().advanced(by: part.offset).assumingMemoryBound(to: Float.self)
            switch part.content {
            case .kv:
                guard let page = pages[part.name] else { throw AdmissionFailure.unavailable }
                try page.unpack(from: staging, offset: part.offset, position: cursor)
            case .vector:
                guard vectors[part.name]?.count == count else { throw AdmissionFailure.unavailable }
                _ = vectors[part.name]?.withUnsafeMutableBytes { memcpy($0.baseAddress!, pointer, part.bytes) }
            case .history(let rows, let columns):
                histories[part.name] = try Matrix(
                    rows: rows, columns: columns, Array(UnsafeBufferPointer(start: pointer, count: count)))
            }
        }
    }
}
