import CoreAI
import Foundation
import Testing
@testable import AdaptiveInference

private func tokenDomains(
    _ facts: ProgramFacts, port: String = "input_ids", width: Int = 97, type: NDArray.ScalarType = .int32
) -> [String: ProgramIntegerInput] {
    ProgramIntegerInput.tokens(
        facts: facts, operations: ["gather_nd": 2, "batch_matmul": 4],
        inputs: [port: .init(shape: [1, 8], type: type), "position_ids": .init(shape: [1, 8], type: .int32)],
        outputs: ["logits": .init(shape: [1, 1, width], type: .float16)], complete: false)
}

@Test func vocabularySourcesMustAgreeAndNeverGrantOtherControls() throws {
    let facts = ProgramFacts([
        "config": .string(#"{"text_config":{"vocab_size":97}}"#),
        "token_embedding_shape": .array([.integer(97), .integer(8)]),
    ], language: ["vocabSize": .integer(97)])
    let domains = tokenDomains(facts)
    #expect(domains.count == 1 && domains["position_ids"] == nil)
    let proof = try #require(domains["input_ids"])
    #expect(proof.basis == .vocabulary && proof.ranges.map(\.upper) == [96])
    var seed: UInt64 = 74
    let values = try proof.pattern.tensor(Int32.self, shape: [1, 32], seed: &seed).values(Int32.self)
    #expect(values.allSatisfy { $0 >= 0 && $0 < 97 })
    #expect(tokenDomains(facts, port: "length").isEmpty)
    #expect(tokenDomains(facts, width: 96).isEmpty)
    #expect(tokenDomains(ProgramFacts()).isEmpty)
    let large = ProgramFacts(["vocab_size": .integer(512)])
    let small = tokenDomains(large, width: 512, type: .int8)
    #expect(small["input_ids"]?.ranges.first?.upper == 127)
}

@Test func conflictingOrUnusableTokenMetadataProvidesNoProbe() {
    for facts in [
        ProgramFacts(["vocab_size": .integer(0)]),
        ProgramFacts(["vocab_size": .integer(Int.max)]),
        ProgramFacts(["config": .string(#"{"vocab_size":true}"#)]),
        ProgramFacts(["vocabSize": .integer(97)], language: ["vocab_size": .integer(98)]),
        ProgramFacts(["vocab_size": .integer(97), "word_embedding_shape": .array([.integer(98), .integer(8)])]),
        ProgramFacts(["config": .string("invalid"), "vocab_size": .integer(97)]),
    ] {
        #expect(facts.vocabularyConflict)
        #expect(tokenDomains(facts).isEmpty)
    }
}

@Test func hiddenGatherRequiresTheCorrectMatrixAndIndexDepth() {
    let table = ProgramFacts(["token_embedding_shape": .array([.integer(31), .integer(6)])])
    func gather(
        _ name: String, depth: Int = 1, width: Int = 6, complete: Bool = true, facts: ProgramFacts
    ) -> [String: ProgramIntegerInput] {
        ProgramIntegerInput.tokens(
            facts: facts, operations: ["gather_nd": 1, "const": 1],
            inputs: [name: .init(shape: [5, depth], type: .int32)],
            outputs: ["y": .init(shape: [5, width], type: .float16)], complete: complete)
    }
    #expect(gather("indices", facts: table)["indices"]?.ranges.first?.upper == 30)
    #expect(gather("position_ids", facts: table).isEmpty)
    #expect(gather("indices", width: 8, facts: table).isEmpty)
    #expect(gather("indices", depth: 2, facts: table).isEmpty)
    let matrix = ProgramIntegerInput.tokens(
        facts: table, operations: ["gather_nd": 1, "const": 1],
        inputs: ["input_ids": .init(shape: [5, 2], type: .int32)],
        outputs: ["logits": .init(shape: [5, 31], type: .float32)], complete: true)
    #expect(matrix.isEmpty)
    #expect(gather("indices", complete: false, facts: table).isEmpty)
    #expect(gather("indices", facts: .init(["vocab_size": .integer(31)])).isEmpty)
}

private func bundleMetadata(_ size: Int) -> Data {
    Data("""
        {"metadata_version":"0.2","kind":"vlm","assets":{"main":"model.aimodel","embedding":"embed.aimodel"},
         "language":{"vocab_size":\(size),"max_context_length":128,"function_map":{"main":["main"]}}}
        """.utf8)
}

@Test func exportedEmbeddingHasItsOwnRoleAndAConstrainedPath() throws {
    let info = try ProgramBundle.parse(bundleMetadata(53), component: .embedding)
    #expect(info.member == "embed.aimodel")
    func bounds(_ component: CoreAIComponent) -> [String: ProgramIntegerInput] {
        ProgramIntegerInput.tokens(
            facts: ProgramFacts(language: info.language, component: component), operations: [:],
            inputs: ["input_ids": .init(shape: [1, -1], type: .int32)],
            outputs: ["y": .init(shape: [1, -1, 8], type: .float16)], complete: true)
    }
    #expect(bounds(.embedding)["input_ids"]?.ranges.first?.upper == 52)
    #expect(bounds(.main).isEmpty)
    let json = String(decoding: bundleMetadata(53), as: UTF8.self)
    for path in ["../other.aimodel", "/other.aimodel", "./other.aimodel", "model.aimodel", "a//b.aimodel"] {
        let bytes = Data(json.replacingOccurrences(of: "embed.aimodel", with: path).utf8)
        #expect(throws: AdaptiveError.self) { try ProgramBundle.parse(bytes, component: .embedding) }
    }
}

@Test(.enabled(if: hasFixtures)) func componentManifestAndStandaloneModelHaveSeparatePlans() async throws {
    let root = try folder()
    defer { try? FileManager.default.removeItem(at: root) }
    let file = root.appending(path: "model.aimodel")
    try FileManager.default.copyItem(at: fixtures.appending(path: "classifier.aimodel"), to: file)
    let manifest = root.appending(path: "metadata.json")
    try bundleMetadata(97).write(to: manifest)
    let standalone = try Artifact.open(file)
    let packaged = try Artifact.open(root)
    #expect(standalone.digest == packaged.physicalDigest && standalone.digest != packaged.digest)
    #expect(standalone.facts.vocabulary == nil && packaged.facts.vocabulary == 97)
    let handle = try await Adaptive.load(
        model: root, options: .init(digest: packaged.digest, preference: .cpu, learning: .disabled))
    #expect(handle.programInference?.tokenInputs.isEmpty == true)
    #expect(handle.programInference?.issues.contains(.unboundVocabulary) == true)
    let x = try NDArray(Array(repeating: Float(3), count: 56), [1, 8, 7])
    let output = try await handle.call(FunctionInput("residual", ["x": x]))
    #expect(try output.output.tensor("twice").values(Float.self) == Array(repeating: Float(6), count: 56))
    try bundleMetadata(98).write(to: manifest)
    #expect(throws: AdaptiveError.self) { try packaged.verify() }
    #expect(throws: AdaptiveError.self) { try Artifact.open(root, expectedDigest: packaged.digest) }
    let next = try Artifact.open(root)
    #expect(next.digest != packaged.digest && next.physicalDigest == packaged.physicalDigest)
    try standalone.verify()
}

@Test func describedTokenMatricesNeedSpecificRolesAndConsistentGeometry() {
    let table = ProgramFacts(["config": .string("""
        {"text_config":{"token_embedding":{"num_embeddings":97,"embedding_dim":8,"weight_shape":[97,8]}}}
        """)])
    #expect(table.vocabulary == 97 && table.embeddingWidth == 8)
    #expect(tokenDomains(table)["input_ids"]?.ranges.first?.upper == 96)
    let generic = ProgramFacts(["config": .string(#"{"embedding":{"num_embeddings":97,"embedding_dim":8}}"#)])
    #expect(tokenDomains(generic).isEmpty)
    let conflict = ProgramFacts([
        "word_embeddings": .dictionary(["weight_shape": .array([.integer(99), .integer(8)])]),
        "vocab_size": .integer(97),
    ])
    #expect(conflict.vocabularyConflict && tokenDomains(conflict).isEmpty)
}

@Test func hidingCarriedPortsCannotCreateNewTokenEvidence() throws {
    let facts = ProgramFacts(["vocab_size": .integer(97)])
    let ops = ["gather_nd": 2, "batch_matmul": 4]
    let ids = ProgramTensor(shape: [1, 1], type: .int32)
    let logits = ProgramTensor(shape: [1, 1, 97], type: .float16)
    let wrong = ProgramTensor(shape: [1, 1, 96], type: .float16)
    func confirm(
        _ inputs: ProgramInterface.Ports, _ outputs: ProgramInterface.Ports,
        observed: ProgramTensor
    ) -> [String: ProgramIntegerInput] {
        let model = ProgramInterface(functions: ["decode": .init(inputs: inputs, outputs: outputs)])
        let proof = model.tokenDomains(facts: facts, operations: ops)["decode"] ?? [:]
        return ProgramIntegerInput.confirmedTokens(
            declared: proof, facts: facts, operations: ops, inputs: ["input_ids": ids],
            outputs: ["logits": observed], complete: false)
    }
    #expect(confirm(["input_ids": ids], ["logits": logits], observed: logits)["input_ids"] != nil)
    #expect(confirm(["input_ids": ids], ["logits": logits], observed: wrong).isEmpty)
    #expect(confirm(["input_ids": ids, "tokens": ids], ["logits": logits], observed: logits).isEmpty)
    #expect(confirm(["input_ids": ids], ["logits": logits, "lm_logits": wrong], observed: logits).isEmpty)
}
