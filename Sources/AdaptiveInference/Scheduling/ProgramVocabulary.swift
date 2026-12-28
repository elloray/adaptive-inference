import CoreAI

extension ProgramIntegerInput {
    /// A declaration of a vocabulary alone cannot identify an operand.
    /// Require a token interface and a compatible public result, or the
    /// exact signature of a lookup in a declared token embedding matrix.
    static func tokens(
        facts: ProgramFacts, operations: [String: Int], inputs: [String: ProgramTensor],
        outputs: [String: ProgramTensor], complete: Bool
    ) -> [String: Self] {
        guard !facts.vocabularyConflict, let count = facts.vocabulary, count > 0 else { return [:] }
        let roleNames: Set<String> = ["input_ids", "token_ids", "tokens", "input_tokens", "decoder_input_ids"]
        let roles = inputs.filter { roleNames.contains(ProgramFacts.key($0.key)) }
        guard operations.values.allSatisfy({ $0 > 0 }) else { return [:] }
        let lookup = operations.keys.contains { ["gather", "gather_nd", "embedding"].contains($0) }
        let directND = complete && operations.filter { $0.key != "const" } == ["gather_nd": 1]
        let singleLookup = directND && inputs.count == 1 && outputs.count == 1 && operations["const"] == 1
        let anonymous = roles.isEmpty && singleLookup && facts.embeddingWidth != nil
        guard roles.count == 1 || anonymous, let (name, spec) = (anonymous ? inputs : roles).first,
            let maximum = spec.type.probeIntegerMax, !spec.shape.isEmpty, spec.shape.count <= 4,
            spec.shape.allSatisfy({ $0 != 0 && $0 <= Int(Int32.max) }) else { return [:] }
        // Never reinterpret a different control such as position_ids.
        if anonymous && !["indices", "ids", "index"].contains(ProgramFacts.key(name)) { return [:] }

        func compatible(_ a: [Int], _ b: [Int]) -> Bool {
            a.count == b.count && zip(a, b).allSatisfy { $0 < 0 || $1 < 0 || $0 == $1 }
        }
        // Never replace a visible table's bounds with metadata. Depth-two
        // indices index multiple dimensions, even when named input_ids.
        if directND {
            guard singleLookup, spec.shape.last == 1, let out = outputs.values.first,
                compatible(Array(out.shape.dropLast()), Array(spec.shape.dropLast())),
                let width = out.shape.last, facts.embeddingWidth.map({ $0 == width }) ?? true
            else { return [:] }
        }
        var supported = false
        for (port, output) in outputs where output.type.isProbeFloat {
            guard let width = output.shape.last, width > 0 else { continue }
            let prefix = Array(output.shape.dropLast())
            let label = ProgramFacts.key(port)
            if ["logits", "token_logits", "lm_logits", "next_token_logits"].contains(label) {
                guard width == count else { return [:] }
                // A last-token decoder can drop the time axis or keep a
                // singleton. The width is corroboration, never the source.
                let batch = Array(spec.shape.dropLast())
                if !anonymous && lookup && (compatible(prefix, spec.shape)
                    || compatible(prefix, batch) || compatible(prefix, batch + [1])) {
                    supported = true
                }
                continue
            }
            if let declared = facts.embeddingWidth, width != declared { continue }
            if singleLookup, spec.shape.last == 1, compatible(prefix, Array(spec.shape.dropLast())) {
                supported = true
            } else if !anonymous, compatible(prefix, spec.shape),
                (facts.embeddingComponent && inputs.count == 1 && outputs.count == 1)
                    || (lookup && ["embeddings", "inputs_embeds", "token_embeddings", "embed"].contains(label)) {
                supported = true
            }
        }
        guard supported, let range = try? IntegerDomain(0, min(Int64(count - 1), maximum)) else { return [:] }
        return [name: Self(basis: .vocabulary, ranges: [range])]
    }
}

extension ProgramInterface {
    /// Resolve roles before hiding any prompt, carried or retained ports.
    /// Callers first check the complete loaded interface against the asset.
    func tokenDomains(
        facts: ProgramFacts, operations: [String: Int]
    ) -> [String: [String: ProgramIntegerInput]] {
        guard facts.vocabulary != nil, !facts.vocabularyConflict else { return [:] }
        var result = [String: [String: ProgramIntegerInput]]()
        for (name, fn) in functions {
            let proof = ProgramIntegerInput.tokens(
                facts: facts, operations: operations, inputs: fn.inputs, outputs: fn.outputs,
                complete: functions.count == 1 && fn.states.isEmpty)
            if !proof.isEmpty { result[name] = proof }
        }
        return result
    }
}

extension ProgramIntegerInput {
    /// A concrete frame may disqualify an inferred token range. Removing a
    /// second role or a conflicting output must never create a new range.
    static func confirmedTokens(
        declared: [String: Self], facts: ProgramFacts, operations: [String: Int],
        inputs: [String: ProgramTensor], outputs: [String: ProgramTensor], complete: Bool
    ) -> [String: Self] {
        guard !declared.isEmpty else { return [:] }
        let visible = tokens(
            facts: facts, operations: operations, inputs: inputs, outputs: outputs, complete: complete)
        return declared.filter { visible[$0.key] == $0.value }
    }
}
