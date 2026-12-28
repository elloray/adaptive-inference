import Foundation

/// Expert placement is independent of KV ownership. Prompt and decode
/// can use different dense lowerings without transferring any state.
struct StreamExperts: Sendable {
    let prompt, decode: ExpertPlan
    let hardware: HardwareProfile
    var changes: Bool { prompt.mode != decode.mode }
    var id: String { "sequence/" + (changes ? "prefill-" : "") + prompt.mode.rawValue }
    var control: String? { prompt.mode == .parallel ? "sequence/" + ExpertPlan.Mode.gpu.rawValue : nil }

    struct Key: Hashable, Sendable {
        let rows: Int
        let mode: ExpertPlan.Mode
    }

    struct Item: Sendable {
        let key: Key
        let plan: ExpertPlan
        var regionKey: String { StreamCompiler.specialization(plan.shared.id, rows: key.rows) }
        var denseBytes: Int { plan.parameterBytes - plan.bankBytes }
    }

    /// If the final prompt tile and decode both have one row, their
    /// specializations may still differ. Only identical keys can alias.
    func items(promptRows: Int, chunk: Int, decoding: Bool) -> [Item] {
        let rows = min(promptRows, chunk)
        var items = [Item]()
        func append(_ plan: ExpertPlan, rows: Int) {
            let key = Key(rows: rows, mode: plan.mode)
            if !items.contains(where: { $0.key == key }) { items.append(Item(key: key, plan: plan)) }
        }
        append(prompt, rows: rows)
        let tail = promptRows % rows
        if tail != 0 { append(prompt, rows: tail) }
        if decoding { append(decode, rows: 1) }
        return items
    }

    func stage(_ name: String, decoding: Bool) -> Route.Stage? {
        let plan = decoding ? decode : prompt
        guard let layer = plan.layers.first(where: { $0.name == name }) else { return nil }
        return layer.stage
    }
}
