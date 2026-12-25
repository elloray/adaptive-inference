import CoreAI
import Foundation

// Run in the Python host so the cache has the same app identity as AIModel.load.
// The caller supplies the verified model URL, never a cache directory.
@_cdecl("adaptive_apple_delete_ane_specialization")
public func deleteANESpecialization(_ path: UnsafePointer<CChar>) -> Int32 {
    let source = URL(fileURLWithPath: String(cString: path))
    do {
        try AIModelCache.default.deleteEntry(
            for: source, options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
        return 0
    } catch {
        let detail = error as NSError
        return Int32(clamping: detail.code == 0 ? -1 : detail.code)
    }
}
