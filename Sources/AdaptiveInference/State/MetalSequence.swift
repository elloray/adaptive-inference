import Foundation
import Metal

/// Device-private state never doubles as an activation or a cross-device
/// interchange buffer. The owning GraphSession admits a single writer.
struct MetalSequence: Sendable {
    private enum Kernel: String, CaseIterable {
        case attention = "adaptive_prefix_attention"
        case attentionSplitK = "adaptive_prefix_attention_splitk"
        case attentionMerge = "adaptive_prefix_attention_merge"
        case append = "adaptive_append_kv"
        case sum = "adaptive_running_sum"
        case recurrent = "adaptive_recurrence"
        case rotary = "adaptive_rotary"
        case table = "adaptive_rotary_table"
        case binary = "adaptive_binary"
        case convolution = "adaptive_causal_conv"
        case retainHistory = "adaptive_retain_history"
    }
    /// Threshold of visible KV tokens above which single-row decode switches
    /// to parallel Split-K FlashDecoding across Apple GPU cores.
    static let splitKThreshold = 512
    static let splitKChunk = 128
    let metal: MetalExecutor
    private let functions: [Kernel: any MTLComputePipelineState]
    let residentRows: MetalRows?

    private let parameters: [String: MetalRows.Weight]
    private let residencyLeases: [ResidentBufferLease]

    static func filterNames(_ program: TensorProgram) -> Set<String> {
        Set(program.steps.filter { handles($0.kernel) }.flatMap { $0.kernel.parameters })
    }

    init(_ metal: MetalExecutor, program: TensorProgram, resident: Bool = false) throws {
        self.metal = metal
        // A tensor can be referenced by both a stateful layer and a row
        // operator. Materialize exactly one buffer per parameter identity.
        let nonMoENames = Set(program.steps.filter {
            if case .mixture = $0.kernel { return false }
            return true
        }.flatMap { $0.kernel.parameters })
        let names = resident ? nonMoENames : Self.filterNames(program)
        var weights = [String: MetalRows.Weight]()
        var leases = [ResidentBufferLease]()
        for name in names {
            try Task.checkCancellation()
            guard let m = program.weights[name], m.elements.count <= Int(UInt32.max),
                m.elements.count <= metal.device.maxBufferLength / 4
            else { throw AdmissionFailure.insufficientMemory }
            let buf = try metal.copy(m.elements)
            leases.append(metal.leaseResident(buf))
            weights[name] = MetalRows.Weight(
                storage: MetalAllocation(buf), rows: m.rows, columns: m.columns)
        }
        parameters = weights
        residencyLeases = leases
        residentRows = resident ? try MetalRows(metal, weights: weights) : nil
        let layers = program.steps.compactMap { step -> RecurrentLayer? in
            if case .recurrent(let layer) = step.kernel { return layer }
            return nil
        }
        let operations = Kernel.allCases.filter { $0 != .recurrent || !layers.isEmpty }
        let source = layers.isEmpty ? Self.source : Self.source + "\n" + Self.recurrentSource
        functions = try metal.sequencePipelines(operations, source: source)
        if let widest = layers.map(\.hiddenSize).max() {
            guard let op = functions[.recurrent], widest <= min(256, op.maxTotalThreadsPerThreadgroup)
            else { throw AdmissionFailure.unavailable }
        }
        // One 32-lane SIMD group cooperates on one row and one query head.
        guard let fn = functions[.attention], fn.threadExecutionWidth == 32,
            fn.maxTotalThreadsPerThreadgroup >= 32
        else { throw AdmissionFailure.unavailable }
    }

    static func handles(_ op: TensorProgram.Step.Kernel) -> Bool {
        switch op {
        case .recurrent(let layer): layer.hiddenSize <= 256
        case .convolution(let conv, _): conv.right == 0
        case .attention(_, causal: true, window: _), .cumulativeSum, .rotary, .rotaryTable, .add, .multiply, .binary, .channel: true
        default: false
        }
    }

    func allocate(_ slot: GraphStateSchema.Slot, capacity: Int) throws -> (any MTLBuffer)? {
        let bytes: Int
        switch slot.kind {
        case .keyValue:
            let span = min(slot.window ?? capacity, capacity)
            guard let g = slot.attention, g.width <= 256, g.kvWidth <= Int(UInt32.max) / 2 / span else {
                throw AdmissionFailure.unavailable
            }
            bytes = try product([2, slot.channels, span, 4])
        case .convolutionHistory: bytes = try product([min(slot.historyRows, capacity), slot.channels, 4])
        case .runningSum, .recurrent: bytes = try product([slot.channels, 4])
        case .position: return nil
        }
        guard bytes <= metal.device.maxBufferLength, bytes / 4 <= Int(UInt32.max),
            let buffer = metal.device.makeBuffer(length: bytes, options: .storageModePrivate)
        else { throw AdmissionFailure.insufficientMemory }
        return buffer
    }

    func apply(
        _ kernel: TensorProgram.Step.Kernel, inputs: [ResidentTensor], state: (any MTLBuffer)?,
        start: Int, capacity: Int, batch work: SequenceBatch, outputOrder: ResidentTensor.Order = .rows
    ) throws -> ResidentTensor {
        guard let x = inputs.first, start >= 0, start <= capacity, x.rows <= capacity - start,
            capacity <= Int(UInt32.max),
            inputs.allSatisfy({
                $0.rows == x.rows && $0.buffer.device === metal.device
                    && $0.bytes / 4 <= Int(UInt32.max)
            })
        else { throw AdaptiveError("invalid Metal sequence inputs") }
        // Bits 0...2 describe each activation input. Bit 3 describes the
        // new output. Histories and immutable parameters are never strided.
        var orders: UInt32 = outputOrder == .channels ? 8 : 0
        for (i, input) in inputs.enumerated() where input.order == .channels {
            guard i < 3 else { throw AdaptiveError("unsupported activation layout") }
            orders |= UInt32(1) << i
        }
        guard orders == 0 || SequenceLayout.supports(kernel) else {
            throw AdaptiveError("unsupported Metal kernel layout")
        }
        if x.rows == 1 { orders = 0 }
        return try autoreleasepool {
            let command = work.command, invalid = work.invalid
            func dispatch(
                _ op: Kernel, count: Int, buffers: [any MTLBuffer], shape: [UInt32]
            ) throws {
                guard let fn = functions[op], let encoder = command.makeComputeCommandEncoder() else {
                    throw AdaptiveError("missing Metal sequence encoder")
                }
                encoder.setComputePipelineState(fn)
                for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i) }
                encoder.setBuffer(invalid, offset: 0, index: 6)
                shape.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 7) }
                if op == .recurrent {
                    encoder.dispatchThreadgroups(
                        .init(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: .init(width: count, height: 1, depth: 1))
                } else if op == .attention || op == .attentionSplitK || op == .attentionMerge {
                    encoder.dispatchThreadgroups(
                        .init(width: count, height: 1, depth: 1),
                        threadsPerThreadgroup: .init(width: 32, height: 1, depth: 1))
                } else {
                    encoder.dispatchThreads(
                        .init(width: count, height: 1, depth: 1),
                        threadsPerThreadgroup: .init(
                            width: min(128, fn.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
                }
                encoder.endEncoding()
            }
            let y: ResidentTensor
            switch kernel {
            case .attention(let g, causal: true, let window):
                let span = min(window ?? capacity, capacity)
                guard let state, inputs.count == 3, x.columns == g.queryWidth, g.width <= 256,
                    inputs[1].columns == g.kvWidth, inputs[2].columns == g.kvWidth,
                    state.length / 8 / span >= g.kvWidth, g.kvWidth <= Int(UInt32.max) / 2 / span
                else { throw AdaptiveError("invalid Metal KV layout") }
                y = try ResidentTensor(rows: x.rows, columns: x.columns, order: outputOrder, metal: metal)
                let shape = [g.heads, g.kvHeads, g.width, span, start, x.rows].map { UInt32($0) } + [orders]
                let k = inputs[1].buffer, v = inputs[2].buffer
                let visibleHistory = min(start + 1, span)
                if x.rows == 1 && visibleHistory >= Self.splitKThreshold {
                    // Split-K FlashDecoding: partition long KV history across parallel
                    // threadgroups per head and combine via exact online softmax merge.
                    let splits = min(visibleHistory, min(32, max(2, (visibleHistory + Self.splitKChunk - 1) / Self.splitKChunk)))
                    let partialOut = try metal.acquirePooledBuffer(bytes: try product([g.heads, splits, g.width, 4]))
                    let partialStats = try metal.acquirePooledBuffer(bytes: try product([g.heads, splits, 2, 4]))
                    partialOut.markInFlight(on: command)
                    partialStats.markInFlight(on: command)
                    let splitShape = shape + [UInt32(splits)]
                    try dispatch(
                        .attentionSplitK, count: g.heads * splits,
                        buffers: [x.buffer, k, v, state, partialOut.buffer, partialStats.buffer], shape: splitShape)
                    try dispatch(
                        .attentionMerge, count: g.heads,
                        buffers: [partialOut.buffer, partialStats.buffer, y.buffer], shape: splitShape)
                } else {
                    try dispatch(
                        .attention, count: x.rows * g.heads, buffers: [x.buffer, k, v, state, y.buffer], shape: shape)
                }
                // No query can observe a partially published chunk. The next
                // encoder writes at most once to each slot even if the
                // prompt spans multiple revolutions of a local cache.
                try dispatch(.append, count: min(x.rows, span) * g.kvWidth, buffers: [k, v, state], shape: shape)
            case .convolution(let conv, let name):
                let span = min(conv.left, capacity)
                // A grouped one-tap filter has no history. The kernel
                // only reads the prior binding for a strictly positive lag.
                guard let filter = parameters[name], conv.right == 0,
                    span == 0 || (state?.length ?? 0) / 4 / span >= x.columns,
                    filter.rows <= Int(UInt32.max) / x.rows
                else { throw AdaptiveError("invalid Metal convolution state") }
                y = try ResidentTensor(rows: x.rows, columns: filter.rows, order: outputOrder, metal: metal)
                let shape = [
                    x.rows, x.columns, filter.rows, conv.groups, conv.taps, conv.dilation, max(1, span), start, Int(orders),
                ].map { UInt32($0) }
                try dispatch(
                    .convolution, count: x.rows * filter.rows,
                    buffers: [x.buffer, filter.buffer, state ?? x.buffer, y.buffer], shape: shape)
                if span > 0, let state {
                    try dispatch(
                        .retainHistory, count: min(x.rows, span) * x.columns, buffers: [x.buffer, state], shape: shape)
                }
            case .recurrent(let layer):
                guard let state, let w = parameters[layer.inputWeight], let r = parameters[layer.recurrentWeight],
                    state.length >= layer.stateWidth * 4, layer.hiddenSize <= 256
                else { throw AdaptiveError("invalid recurrent device state") }
                let bias = layer.bias.flatMap { parameters[$0]?.buffer }
                try require(layer.bias == nil || bias != nil, "missing recurrent bias")
                y = try ResidentTensor(rows: x.rows, columns: layer.hiddenSize, order: outputOrder, metal: metal)
                let shape = [
                    x.rows, x.columns, layer.hiddenSize, layer.gates, start, bias == nil ? 0 : 1,
                    layer.linearBeforeReset ? 1 : 0,
                ].map { UInt32($0) }
                try dispatch(
                    .recurrent, count: layer.hiddenSize,
                    buffers: [x.buffer, w.buffer, r.buffer, bias ?? w.buffer, state, y.buffer], shape: shape)
            case .cumulativeSum(let exclusive):
                guard let state, state.length >= x.columns * 4 else { throw AdaptiveError("missing running sum") }
                y = try ResidentTensor(rows: x.rows, columns: x.columns, order: outputOrder, metal: metal)
                try dispatch(
                    .sum, count: x.columns, buffers: [x.buffer, state, y.buffer],
                    shape: [UInt32(x.rows), UInt32(x.columns), UInt32(start), exclusive ? 1 : 0, orders])
            case .rotaryTable(let t):
                guard let c = parameters[t.cosine], let s = parameters[t.sine],
                    start <= c.rows - x.rows, c.rows == s.rows, c.columns == s.columns,
                    c.columns == t.rotatedWidth / 2, x.columns.isMultiple(of: t.headWidth)
                else { throw AdaptiveError("invalid device rotary table") }
                y = try ResidentTensor(rows: x.rows, columns: x.columns, order: outputOrder, metal: metal)
                let shape: [UInt32] = [
                    UInt32(x.columns), UInt32(t.headWidth), UInt32(start),
                    UInt32(t.rotatedWidth), t.interleaved ? 1 : 0, UInt32(x.rows), orders,
                ]
                try dispatch(
                    .table, count: x.rows * x.columns / 2, buffers: [x.buffer, c.buffer, s.buffer, y.buffer], shape: shape)
            case .rotary(let width, let theta):
                try require(width > 0 && width.isMultiple(of: 2) && x.columns.isMultiple(of: width), "bad rotary shape")
                y = try ResidentTensor(rows: x.rows, columns: x.columns, order: outputOrder, metal: metal)
                try dispatch(
                    .rotary, count: x.rows * x.columns / 2, buffers: [x.buffer, y.buffer],
                    shape: [UInt32(x.columns), UInt32(width), UInt32(start), theta.bitPattern, UInt32(x.rows), orders])
            case .add, .multiply, .binary, .channel:
                let rhs: any MTLBuffer
                let rhsWidth: Int
                let mode: UInt32
                let operation: TensorProgram.Binary
                if case .channel(let op, let name, let left) = kernel {
                    guard let constant = parameters[name], constant.rows == 1 else {
                        throw AdaptiveError("missing Metal channel parameter")
                    }
                    operation = op
                    rhs = constant.buffer
                    rhsWidth = constant.columns
                    mode = left ? 2 : 1
                } else {
                    guard inputs.count == 2 else { throw AdaptiveError("expected two Metal tensors") }
                    switch kernel {
                    case .add: operation = .add
                    case .multiply: operation = .multiply
                    case .binary(let op): operation = op
                    default: throw AdaptiveError("invalid binary kernel")
                    }
                    rhs = inputs[1].buffer
                    rhsWidth = inputs[1].columns
                    mode = 0
                }
                let width = max(x.columns, rhsWidth)
                try require(
                    (x.columns == width || x.columns == 1) && (rhsWidth == width || rhsWidth == 1),
                    "invalid Metal tensor broadcast")
                let op: UInt32
                switch operation {
                case .add: op = 0
                case .subtract: op = 1
                case .multiply: op = 2
                case .divide: op = 3
                case .power: op = 4
                case .minimum: op = 5
                case .maximum: op = 6
                }
                y = try ResidentTensor(rows: x.rows, columns: width, order: outputOrder, metal: metal)
                try dispatch(
                    .binary, count: x.rows * width, buffers: [x.buffer, rhs, y.buffer],
                    shape: [UInt32(width), UInt32(x.columns), UInt32(rhsWidth), op, mode, UInt32(x.rows), orders])
            default:
                guard let residentRows else { throw AdaptiveError("invalid Metal sequence operation") }
                y = try residentRows.encode(work, kernel: kernel, inputs: inputs)
            }
            return y
        }
    }

    // Only the completion flag crosses the host boundary. SIMD lanes share
    // the online softmax normalizer and own disjoint channels of the value.
    private static let source = """
        #include <metal_stdlib>
        using namespace metal;

        inline void check_value(float x, device atomic_uint *invalid) {
            if (!isfinite(x)) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        }

        inline uint activation_index(uint flat, uint rows, uint channels, uint columnMajor) {
            return columnMajor ? (flat % channels) * rows + flat / channels : flat;
        }

        kernel void adaptive_prefix_attention(
            device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
            device const float *v [[buffer(2)]], device const float *history [[buffer(3)]],
            device float *y [[buffer(4)]], device atomic_uint *invalid [[buffer(6)]],
            constant uint *p [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint heads=p[0], kvHeads=p[1], d=p[2], n=kvHeads*d, plane=p[3]*n, start=p[4];
            uint head=group%heads, row=group/heads, kv=(head/(heads/kvHeads))*d, base=group*d;
            uint rows=p[5], orders=p[6], width=heads*d;
            uint q0=(orders&1)?head*d*rows+row:base, qs=(orders&1)?rows:1;
            uint ks=(orders&2)?rows:1, vs=(orders&4)?rows:1;
            float acc[8]={0.0f};
            float high=-INFINITY, sum=0.0f, scale=rsqrt(float(d));
            uint end=start+row+1, first=end>p[3]?end-p[3]:0;
            for (uint t=first; t<end; ++t) {
                bool old=t<start;
                uint localRow=old ? t%p[3] : t-start;
                uint offset=localRow*n+kv;
                uint k0=(orders&2)?kv*rows+localRow:offset;
                uint v0=(orders&4)?kv*rows+localRow:offset;
                float partial=0.0f;
                for(uint c=lane; c<d; c+=32) {
                    float key=old?history[offset+c]:k[k0+c*ks];
                    partial+=(q[q0+c*qs]*scale)*key;
                }
                float dot=simd_sum(partial);
                if (lane==0) check_value(dot,invalid);
                float next=max(high,dot), a=exp(high-next), b=exp(dot-next);
                for(uint c=lane; c<d; c+=32) {
                    float value=old?history[plane+offset+c]:v[v0+c*vs];
                    acc[c/32]=acc[c/32]*a+value*b;
                }
                sum=sum*a+b;
                high=next;
            }
            for(uint c=lane; c<d; c+=32) {
                float value=acc[c/32]/sum;
                check_value(value,invalid);
                y[activation_index(base+c,rows,width,orders&8)]=value;
            }
        }

        // Split-K FlashDecoding stage 1: each threadgroup computes one KV slice
        // for one query head and writes unnormalized weighted values + (max, sum).
        kernel void adaptive_prefix_attention_splitk(
            device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
            device const float *v [[buffer(2)]], device const float *history [[buffer(3)]],
            device float *partialOut [[buffer(4)]], device float *partialStats [[buffer(5)]],
            device atomic_uint *invalid [[buffer(6)]], constant uint *p [[buffer(7)]],
            uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
            uint heads=p[0], kvHeads=p[1], d=p[2], span=p[3], start=p[4], splits=p[7];
            uint n=kvHeads*d, plane=span*n;
            uint head=group/splits, split=group%splits;
            uint kv=(head/(heads/kvHeads))*d, qBase=head*d;
            uint end=start+1, first=end>span?end-span:0;
            uint total=end-first;
            uint chunk=(total+splits-1)/splits;
            uint tBegin=first+split*chunk;
            uint tEnd=min(end, tBegin+chunk);
            float acc[8]={0.0f};
            float high=-INFINITY, sum=0.0f, scale=rsqrt(float(d));
            for (uint t=tBegin; t<tEnd; ++t) {
                bool old=t<start;
                uint localRow=old ? t%span : 0;
                uint offset=localRow*n+kv;
                float partial=0.0f;
                for (uint c=lane; c<d; c+=32) {
                    float key=old ? history[offset+c] : k[kv+c];
                    partial+=(q[qBase+c]*scale)*key;
                }
                float dot=simd_sum(partial);
                if (lane==0) check_value(dot,invalid);
                float next=max(high,dot), a=exp(high-next), b=exp(dot-next);
                for (uint c=lane; c<d; c+=32) {
                    float value=old ? history[plane+offset+c] : v[kv+c];
                    acc[c/32]=acc[c/32]*a+value*b;
                }
                sum=sum*a+b;
                high=next;
            }
            uint outBase=group*d;
            for (uint c=lane; c<d; c+=32) partialOut[outBase+c]=acc[c/32];
            if (lane==0) {
                partialStats[group*2]=high;
                partialStats[group*2+1]=sum;
            }
        }

        // Split-K FlashDecoding stage 2: online softmax reduction across splits.
        kernel void adaptive_prefix_attention_merge(
            device const float *partialOut [[buffer(0)]], device const float *partialStats [[buffer(1)]],
            device float *y [[buffer(2)]], device atomic_uint *invalid [[buffer(6)]],
            constant uint *p [[buffer(7)]], uint head [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
            uint d=p[2], splits=p[7];
            float acc[8]={0.0f};
            float high=-INFINITY, sum=0.0f;
            for (uint s=0; s<splits; ++s) {
                uint idx=head*splits+s;
                float sSum=partialStats[idx*2+1];
                if (sSum<=0.0f) continue;
                float sMax=partialStats[idx*2];
                float next=max(high,sMax);
                float a=sum>0.0f ? exp(high-next) : 0.0f;
                float b=exp(sMax-next);
                uint base=idx*d;
                for (uint c=lane; c<d; c+=32) {
                    acc[c/32]=acc[c/32]*a+partialOut[base+c]*b;
                }
                sum=sum*a+sSum*b;
                high=next;
            }
            uint yBase=head*d;
            for (uint c=lane; c<d; c+=32) {
                float value=acc[c/32]/sum;
                check_value(value,invalid);
                y[yBase+c]=value;
            }
        }

        kernel void adaptive_append_kv(
            device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
            device float *history [[buffer(2)]], device atomic_uint *invalid [[buffer(6)]],
            constant uint *p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
            uint n=p[1]*p[2], skip=p[5]>p[3]?p[5]-p[3]:0;
            uint src=skip*n+i, dest=((p[4]+src/n)%p[3])*n+src%n;
            float key=k[activation_index(src,p[5],n,p[6]&2)];
            float value=v[activation_index(src,p[5],n,p[6]&4)];
            check_value(key,invalid);
            check_value(value,invalid);
            history[dest]=key;
            history[p[3]*n+dest]=value;
        }

        kernel void adaptive_running_sum(
            device const float *x [[buffer(0)]], device float *state [[buffer(1)]],
            device float *y [[buffer(2)]], device atomic_uint *invalid [[buffer(6)]],
            constant uint *p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
            float sum=p[2]==0?0.0f:state[i];
            for(uint t=0; t<p[0]; ++t) {
                uint index=t*p[1]+i;
                float before=sum;
                sum+=x[(p[4]&1)?i*p[0]+t:index];
                check_value(sum,invalid);
                y[(p[4]&8)?i*p[0]+t:index]=p[3]?before:sum;
            }
            state[i]=sum;
        }

        kernel void adaptive_rotary_table(
            device const float *x [[buffer(0)]], device const float *cs [[buffer(1)]],
            device const float *sn [[buffer(2)]], device float *y [[buffer(3)]],
            device atomic_uint *invalid [[buffer(6)]], constant uint *p [[buffer(7)]],
            uint i [[thread_position_in_grid]]) {
            uint head=p[1], pair=i%(head/2), base=(i/(head/2))*head, n=p[3]/2;
            uint rows=p[5], orders=p[6], width=p[0];
            if (pair>=n) {
                uint tail=base+2*pair;
                y[activation_index(tail,rows,width,orders&8)]=x[activation_index(tail,rows,width,orders&1)];
                y[activation_index(tail+1,rows,width,orders&8)]=x[activation_index(tail+1,rows,width,orders&1)];
                return;
            }
            uint idx=(p[2]+base/p[0])*n+pair;
            uint a=base+(p[4]?2*pair:pair), b=a+(p[4]?1:n);
            float u=x[activation_index(a,rows,width,orders&1)], v=x[activation_index(b,rows,width,orders&1)];
            float real=u*cs[idx]-v*sn[idx], imaginary=v*cs[idx]+u*sn[idx];
            check_value(real,invalid);
            check_value(imaginary,invalid);
            y[activation_index(a,rows,width,orders&8)]=real;
            y[activation_index(b,rows,width,orders&8)]=imaginary;
        }

        kernel void adaptive_rotary(
            device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
            device atomic_uint *invalid [[buffer(6)]], constant uint *p [[buffer(7)]],
            uint i [[thread_position_in_grid]]) {
            uint stride=p[1]/2, c=i%stride, j=(i/stride)*p[1]+c;
            float angle=float(p[2]+j/p[0])/pow(as_type<float>(p[3]),float(c)/float(stride));
            uint rows=p[4], orders=p[5], width=p[0];
            float a=x[activation_index(j,rows,width,orders&1)];
            float b=x[activation_index(j+stride,rows,width,orders&1)], cs=cos(angle), sn=sin(angle);
            float first=a*cs-b*sn, second=b*cs+a*sn;
            check_value(first,invalid);
            check_value(second,invalid);
            y[activation_index(j,rows,width,orders&8)]=first;
            y[activation_index(j+stride,rows,width,orders&8)]=second;
        }

        kernel void adaptive_causal_conv(
            device const float *x [[buffer(0)]], device const float *filter [[buffer(1)]],
            device const float *prior [[buffer(2)]], device float *y [[buffer(3)]],
            device atomic_uint *invalid [[buffer(6)]], constant uint *p [[buffer(7)]],
            uint i [[thread_position_in_grid]]) {
            uint inWidth=p[1], outWidth=p[2], n=inWidth/p[3], taps=p[4], start=p[7];
            uint row=i/outWidth, outChannel=i%outWidth, first=(outChannel/(outWidth/p[3]))*n;
            float total=0.0f;
            for (uint c=0; c<n; ++c) {
                for (uint t=0; t<taps; ++t) {
                    uint lag=(taps-t-1)*p[5];
                    if (lag>row+start) continue;
                    uint position=row+start-lag;
                    float a=position<start?prior[(position%p[6])*inWidth+first+c]
                                          :x[activation_index((position-start)*inWidth+first+c,p[0],inWidth,p[8]&1)];
                    total+=a*filter[(outChannel*n+c)*taps+t];
                }
            }
            check_value(total,invalid);
            y[activation_index(i,p[0],outWidth,p[8]&8)]=total;
        }

        kernel void adaptive_retain_history(
            device const float *x [[buffer(0)]], device float *prior [[buffer(1)]],
            device atomic_uint *invalid [[buffer(6)]], constant uint *p [[buffer(7)]],
            uint i [[thread_position_in_grid]]) {
            uint row=p[0]-min(p[0],p[6])+i/p[1], channel=i%p[1];
            float value=x[(p[8]&1)?channel*p[0]+row:row*p[1]+channel];
            check_value(value,invalid);
            prior[((p[7]+row)%p[6])*p[1]+channel]=value;
        }

        kernel void adaptive_binary(
            device const float *x [[buffer(0)]], device const float *z [[buffer(1)]],
            device float *y [[buffer(2)]], device atomic_uint *invalid [[buffer(6)]],
            constant uint *p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
            uint r=i/p[0], rows=p[5], orders=p[6];
            float left=x[p[1]==1?r:activation_index(i,rows,p[1],orders&1)];
            float right=z[p[4]==0?(p[2]==1?r:activation_index(i,rows,p[2],orders&2)):i%p[2]];
            float a=p[4]==2?right:left, b=p[4]==2?left:right;
            float value;
            switch(p[3]) {
                case 0: value=a+b; break;
                case 1: value=a-b; break;
                case 2: value=a*b; break;
                case 3: value=a/b; break;
                case 4:
                    if (a<0.0f && b==trunc(b)) {
                        float magnitude=pow(-a,b);
                        value=fmod(fabs(b),2.0f)==1.0f?-magnitude:magnitude;
                    } else {
                        value=b==0.0f?1.0f:pow(a,b);
                    }
                    break;
                case 5: value=min(a,b); break;
                default: value=max(a,b); break;
            }
            check_value(value,invalid);
            y[activation_index(i,rows,p[0],orders&8)]=value;
        }
        """
}
