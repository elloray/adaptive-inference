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

@Test func legacyBPEUsesMetaspaceAndByteFallback() throws {
    let dir = try folder()
    defer { try? FileManager.default.removeItem(at: dir) }
    var vocab = ["▁": 256, "a": 257, "▁a": 258, "▁a▁a": 259]
    for i in 0...255 { vocab[String(format: "<0x%02X>", i)] = i }
    let raw = String(decoding: try Evidence.data(vocab), as: UTF8.self)
    let json = """
        {"model":{"type":"BPE","vocab":\(raw),"merges":[["▁","a"],["▁a","▁a"]],"byte_fallback":true},
        "normalizer":{"type":"Sequence","normalizers":[
          {"type":"Prepend","prepend":"▁"},{"type":"Replace","pattern":{"String":" "},"content":"▁"}]},
        "decoder":{"type":"Sequence","decoders":[
          {"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},
          {"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]},
        "added_tokens":[]}
        """
    let url = dir.appending(path: "tokenizer.json")
    try Data(json.utf8).write(to: url)
    let vocabulary = try Vocabulary(url, prepareEncoding: true)
    #expect(try vocabulary.encodeWords("a a a") == [259, 258])
    let text = " a  你好"
    let ids = try vocabulary.encodeWords(text)
    #expect(try vocabulary.decode(ids) == text)
    #expect(try vocabulary.decode([229, 143]) == "\u{fffd}\u{fffd}")
}
