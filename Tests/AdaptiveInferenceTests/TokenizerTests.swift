import Foundation
import Testing
@testable import AdaptiveInference

@Test(.enabled(if: configuration["ADAPTIVE_BPE_CASES"] != nil))
func independentTokenizer() throws {
    struct Reference: Decodable {
        struct Item: Decodable {
            let text, decoded, omitted: String
            let ids: [Int]
        }
        let digest: String
        let cases: [Item]
    }
    let file = URL(fileURLWithPath: try #require(configuration["ADAPTIVE_BPE_TOKENIZER"]))
    let path = URL(fileURLWithPath: try #require(configuration["ADAPTIVE_BPE_CASES"]))
    let ref = try Evidence.read(Reference.self, at: path)
    try #require(try Evidence.digest(file: file) == ref.digest)
    let vocabulary = try Vocabulary(file, prepareEncoding: true)
    var total = 0
    for (i, sample) in ref.cases.enumerated() {
        let ids = try vocabulary.encodeWords(sample.text)
        let full = try vocabulary.decode(ids)
        let omitted = try vocabulary.decode(ids, skipSpecial: true)
        if ids != sample.ids || !full.utf8.elementsEqual(sample.decoded.utf8)
            || !omitted.utf8.elementsEqual(sample.omitted.utf8)
        {
            throw AdaptiveError("Byte-level vocabulary disagreement at generated case \(i)")
        }
        total += ids.count
    }
    #expect(ref.cases.count > 200 && total > 1000)
    print("BPE cases", ref.cases.count, "tokens", total)
}
