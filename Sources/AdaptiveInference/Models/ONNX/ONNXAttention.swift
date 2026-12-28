import Foundation

extension ONNX {
    /// Recover a row-wise attention operator from a closed head-layout
    /// region. Zero in a shape template denotes the common sequence axis.
    struct HeadRegion {
        let root: Node
        let context: String
        let kernel: TensorProgram.Step.Kernel
        let geometry: Attention
        let views: [String: [Int]]
        let fixed: Set<Int>

        func validate(_ hint: Port, rows: Int?) throws {
            guard let template = views[hint.name], hint.rank == template.count,
                hint.dtype == (template == [4] ? 7 : 1)
            else { throw AdaptiveError("inconsistent ONNX attention view") }
            for (dim, axis) in zip(hint.dimensions, template) {
                try require(dim == nil || dim == (axis == 0 ? rows : axis), "invalid attention view dimensions")
            }
        }
    }

    struct FoldedAttention {
        var nodes: [Node]
        var caches: [String: ManagedCache]
        var regions = [String: HeadRegion]()
        var views = [String: String]()

        func validate(rows: Int?) throws {
            for region in regions.values {
                try require(
                    region.fixed.isEmpty || (region.fixed.count == 1 && region.fixed.first == rows),
                    "fixed ONNX attention view conflicts with sequence length")
            }
        }
    }

    /// The caller first validates all source names, including dead branches.
    /// No intermediate may escape into another consumer or a public output.
    static func foldAttention(
        _ nodes: [Node], weights: [String: Weight], output: String, rank: Int,
        opset: Int, caches: [String: ManagedCache]
    ) throws -> FoldedAttention {
        var result = FoldedAttention(nodes: nodes, caches: caches)
        guard rank == 3 && nodes.contains(where: { $0.op == "Reshape" }) else { return result }
        let definitions = Dictionary(uniqueKeysWithValues: nodes.map { ($0.output, $0) })
        let matcher = HeadMatcher(nodes: definitions, weights: weights, opset: opset)
        for node in nodes where node.op == "Reshape" {
            guard let region = try matcher.region(node) else { continue }
            let hidden = Set(region.views.keys)
            try require(
                !hidden.contains(output) && hidden.isDisjoint(with: result.views.keys)
                    && hidden.isDisjoint(with: region.root.inputs)
                    && region.root.inputs.allSatisfy { weights[$0] == nil }
                    && !hidden.contains(region.root.output), "shared or cyclic ONNX attention views")
            for other in nodes where other.output != node.output && !hidden.contains(other.output) {
                try require(hidden.isDisjoint(with: other.inputs), "observable ONNX attention intermediate")
            }
            if let cache = result.caches.removeValue(forKey: region.context) {
                result.caches[node.output] = cache
            }
            for name in hidden { result.views[name] = node.output }
            result.regions[node.output] = region
        }
        result.nodes = nodes.compactMap { node in
            if result.views[node.output] != nil { return nil }
            return result.regions[node.output]?.root ?? node
        }
        return result
    }

    private struct HeadMatcher {
        let nodes: [String: Node]
        let weights: [String: Weight]
        let opset: Int

        private func shape(_ node: Node, rank: Int) throws -> [Int] {
            guard node.op == "Reshape", node.inputs.count == 2,
                node.attributes.isEmpty || (opset >= 14 && node.attributes == ["allowzero": .integer(0)]),
                let w = weights[node.inputs[1]], w.dtype == 7, w.rank == 1,
                let dims = w.indices, dims.count == rank, dims[0] == 0 || dims[0] == 1,
                (-1...2048).contains(dims[1]), dims.filter({ $0 == -1 }).count <= 1
            else { throw AdaptiveError("unsupported ONNX attention reshape") }
            return dims
        }

        private func permutation(_ node: Node, _ axes: [Int]) -> Bool {
            node.op == "Transpose" && node.inputs.count == 1 && node.attributes == ["perm": .integers(axes)]
        }

        private func productNode(_ node: Node) -> Bool {
            node.op == "MatMul" && node.inputs.count == 2 && node.attributes.isEmpty
        }

        /// Only fold scaling mathematically identical to the IR's default.
        /// Multiplying and dividing have different constant representations.
        private func unscale(_ name: String, width: Int) throws -> String? {
            guard let node = nodes[name], ["Mul", "Div"].contains(node.op) else { return nil }
            guard node.inputs.count == 2, node.attributes.isEmpty else { throw AdaptiveError("invalid score scale") }
            let divisor = node.op == "Div", scale = sqrtf(Float(width))
            let index = !divisor && weights[node.inputs[0]] != nil ? 0 : 1
            guard let m = weights[node.inputs[index]]?.matrix, m.elements.count == 1,
                m.elements[0] == (divisor ? scale : 1 / scale)
            else { throw AdaptiveError("expected attention scale 1/sqrt(headWidth)") }
            return node.inputs[1 - index]
        }

        /// The mask must be zero on and below the diagonal and negative
        /// infinity above it. A large finite penalty, a suggestive tensor
        /// name or the presence of a triangle alone cannot prove causality.
        private func causalMask(_ logits: String) throws -> (
            scores: String, source: String, shape: String, tensors: [String]
        )? {
            guard let add = nodes[logits], add.op == "Add" else { return nil }
            guard opset >= 14, add.inputs.count == 2, add.attributes.isEmpty,
                let side = add.inputs.firstIndex(where: { nodes[$0]?.op == "Trilu" }),
                let triangle = nodes[add.inputs[side]], triangle.inputs.count == 2,
                triangle.attributes.isEmpty || triangle.attributes == ["upper": .integer(1)],
                let diagonal = weights[triangle.inputs[1]], diagonal.dtype == 7, diagonal.rank == 0,
                diagonal.indices == [1],
                let fill = nodes[triangle.inputs[0]], fill.op == "ConstantOfShape", fill.inputs.count == 1,
                fill.attributes.count == 1, case .tensor(let data)? = fill.attributes["value"],
                let shape = nodes[fill.inputs[0]], shape.op == "Shape", shape.inputs.count == 1,
                shape.attributes.isEmpty
            else { throw AdaptiveError("unproven ONNX attention mask") }
            var wire = ONNXProto(data), dims = [Int](), type = 0, values = [Float]()
            while let field = try wire.next() {
                switch field {
                case 1: try wire.dimensions(into: &dims)
                case 2: type = try wire.integer()
                case 4, 9: try wire.floats(into: &values, limit: 1, raw: field == 9)
                case 8, 12: _ = try wire.bytes()
                default: throw AdaptiveError("unsupported mask constant")
                }
            }
            try require(dims == [1] && type == 1 && values == [-Float.infinity], "expected exact causal mask")
            return (add.inputs[1 - side], shape.inputs[0], shape.output, [fill.output, triangle.output])
        }

        func region(_ merge: Node) throws -> HeadRegion? {
            let swap = [0, 2, 1, 3]
            guard let first = merge.inputs.first, let restored = nodes[first], permutation(restored, swap),
                let context = nodes[restored.inputs[0]], context.op == "Attention" || productNode(context)
            else { return nil }
            var views = [String: [Int]](), fixed = Set<Int>()
            func mark(_ name: String, _ dimensions: [Int]) throws {
                try require(views[name] == nil || views[name] == dimensions, "ambiguous ONNX head view")
                views[name] = dimensions
            }
            func unpack(_ name: String, transposed: Bool = false) throws -> (value: String, heads: Int, width: Int) {
                guard let permuted = nodes[name] else { throw AdaptiveError("missing ONNX head transpose") }
                let split: Node?
                if transposed && permutation(permuted, [0, 1, 3, 2]) {
                    guard let view = nodes[permuted.inputs[0]], permutation(view, swap) else {
                        throw AdaptiveError("expected transposed attention keys")
                    }
                    split = nodes[view.inputs[0]]
                } else {
                    try require(permutation(permuted, transposed ? [0, 2, 3, 1] : swap), "unexpected attention axes")
                    split = nodes[permuted.inputs[0]]
                }
                guard let split else { throw AdaptiveError("missing ONNX head reshape") }
                let dims = try shape(split, rank: 4)
                let h = dims[2], d = dims[3]
                try require((1...65536).contains(h) && (1...(65536 / h)).contains(d), "invalid attention heads")
                if dims[1] > 0 { fixed.insert(dims[1]) }
                try mark(split.output, [1, 0, h, d])
                if transposed && permutation(permuted, [0, 1, 3, 2]) {
                    try mark(permuted.inputs[0], [1, h, 0, d])
                }
                try mark(name, transposed ? [1, h, d, 0] : [1, h, 0, d])
                return (split.inputs[0], h, d)
            }

            try require(context.inputs.count == (context.op == "Attention" ? 3 : 2), "unsupported attention interface")
            let v = try unpack(context.inputs[context.inputs.count - 1])
            let q, k: (value: String, heads: Int, width: Int)
            let native = context.op == "Attention"
            var masked = false
            if native {
                try require(opset >= 23, "rank-four Attention requires opset 23 or later")
                q = try unpack(context.inputs[0])
                k = try unpack(context.inputs[1])
            } else {
                guard let softmax = nodes[context.inputs[0]], softmax.op == "Softmax", softmax.inputs.count == 1,
                    softmax.attributes.keys.allSatisfy({ $0 == "axis" }),
                    [Attribute.integer(-1), .integer(3)].contains(softmax.attributes["axis"] ?? .integer(-1))
                else { throw AdaptiveError("expected attention softmax on the key axis") }
                let logits = softmax.inputs[0]
                let mask = try causalMask(logits)
                masked = mask != nil
                let scaled = mask?.scores ?? logits
                let unscaled = try unscale(scaled, width: v.width)
                guard let scores = nodes[unscaled ?? scaled], productNode(scores) else {
                    throw AdaptiveError("expected Q times transposed K")
                }
                let rawQuery = scores.inputs[0]
                let query = try unscaled == nil ? unscale(rawQuery, width: v.width) : nil
                try require(unscaled != nil || query != nil || v.width == 1, "missing ONNX query scale")
                q = try unpack(query ?? rawQuery)
                k = try unpack(scores.inputs[1], transposed: true)
                try require(q.heads == k.heads || k.heads == 1, "invalid ONNX MatMul head broadcast")
                let scoreShape = [1, q.heads, 0, 0]
                if query != nil { try mark(rawQuery, [1, q.heads, 0, q.width]) }
                for name in [scores.output, scaled, logits, softmax.output] { try mark(name, scoreShape) }
                if let mask {
                    try require(mask.source == scaled || mask.source == scores.output, "unrelated attention mask shape")
                    try mark(mask.shape, [4])
                    for name in mask.tensors { try mark(name, scoreShape) }
                }
            }
            let geometry = try Attention(heads: q.heads, kvHeads: k.heads, width: q.width)
            let dims = try shape(merge, rank: 3)
            try require(
                q.width == k.width && q.width == v.width && k.heads == v.heads
                    && (dims[2] == -1 || dims[2] == geometry.queryWidth), "invalid attention result geometry")
            if dims[1] > 0 { fixed.insert(dims[1]) }
            try mark(context.output, [1, q.heads, 0, q.width])
            try mark(restored.output, [1, 0, q.heads, q.width])
            let kernel: TensorProgram.Step.Kernel
            if native {
                var attrs = context.attributes
                for (key, n) in [("q_num_heads", q.heads), ("kv_num_heads", k.heads)] {
                    try require(attrs[key] == nil || attrs[key] == .integer(n), "conflicting ONNX head declaration")
                    attrs[key] = .integer(n)
                }
                kernel = try ONNX.attentionKernel(attrs, channels: geometry.queryWidth, opset: opset)
            } else {
                kernel = .attention(geometry, causal: masked)
            }
            let node = Node(attention: [q.value, k.value, v.value], output: merge.output)
            return HeadRegion(root: node, context: context.output, kernel: kernel, geometry: geometry, views: views, fixed: fixed)
        }
    }
}
