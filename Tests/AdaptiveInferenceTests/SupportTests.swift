import Foundation
import Testing
@testable import AdaptiveInference

@Test func invalidWaveform() {
    #expect(throws: AdaptiveError.self) { try Waveform(samples: [.nan]) }
    #expect(throws: AdaptiveError.self) { try Waveform(samples: []) }
}

@Test func modelMembershipAndShapeBounds() throws {
    let dir = try folder()
    let manager = FileManager.default
    defer { try? manager.removeItem(at: dir) }
    let payload = Data([1, 2, 3])
    let files = ["file.aimodel", "bundle.aimodel/part"]
    let checksum = Evidence.digest(payload)
    try manager.createDirectory(at: dir.appending(path: "bundle.aimodel"), withIntermediateDirectories: true)
    for name in files { try payload.write(to: dir.appending(path: name)) }
    let seal = Evidence.digest(Data(files.map { "\($0)\t3\t\(checksum)\n" }.joined().utf8))
    let entries = files.map { ["path": $0, "sha256": checksum, "bytes": 3] as [String: Any] }
    let manifest = ["modelID": "fixture", "version": 1, "sha256": seal, "files": entries] as [String: Any]
    try JSONSerialization.data(withJSONObject: manifest).write(to: dir.appending(path: "inventory.json"))
    func verify(_ pin: String) throws -> AssetInventory {
        try AssetInventory.verify(
            at: dir, manifest: "inventory.json", trustedDigest: pin,
            programs: ["bundle.aimodel", "file.aimodel"])
    }
    #expect(try verify(seal).files.count == 2)
    #expect(throws: AdaptiveError.self) { try verify("stale") }
    try payload.write(to: dir.appending(path: "bundle.aimodel/unlisted"))
    #expect(throws: AdaptiveError.self) { try verify(seal) }
    try manager.createSymbolicLink(
        at: dir.appending(path: "alias"), withDestinationURL: dir.appending(path: files[0]))
    for name in ["..", "alias", "/outside", "./f", "\0", "a\tb"] {
        #expect(throws: AdaptiveError.self) { try AssetInventory.checkedURL(dir, name) }
    }
    #expect(throws: AdaptiveError.self) { try product([Int.max, 2]) }
}
