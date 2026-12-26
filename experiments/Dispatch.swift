// Public, synthetic inputs only. Run this harness through check_dispatch.py.
// Link with either revision to preserve the same client across comparisons.
import AdaptiveInference
import CoreAI
import Foundation

private struct Series: Encodable {
    let name: String
    var started: Double = 0
    var ended: Double = 0
    var ms: Double = 0
    var warmups = 0
    var warmMS: Double = 0
    var count = 0
    var switches = 0
    var engineMS = 0.0
    var schedulingMS = 0.0
    var feedbackMS = 0.0
    var estimatesMS = 0.0
    var routes = [String: Int]()
    var reasons = [String: Int]()
    var first = [Receipt]()

    mutating func record(_ item: Receipt) {
        count += 1
        switches += item.decision.switched ? 1 : 0
        engineMS += item.elapsedMS
        schedulingMS += item.schedulerMS
        feedbackMS += item.feedbackMS ?? 0
        estimatesMS += item.decision.estimatedMS ?? 0
        routes[item.decision.route, default: 0] += 1
        reasons[item.decision.reason, default: 0] += 1
        if first.count < 12 { first.append(item) }
    }
}

private func exercise<Output: Sendable>(
    _ name: String, timed: Bool, invoke: () async throws -> Inference<Output>,
    verify: (Output) throws -> Bool
) async throws -> Series {
    var row = Series(name: name)
    let before = ContinuousClock.now
    if timed {
        repeat {
            let item = try await invoke()
            if row.warmups == 0, try !verify(item.output) { throw AdaptiveError("warmup differs") }
            row.warmups += 1
        } while row.warmups < 12 || milliseconds(.now - before) < 450
    }
    row.warmMS = milliseconds(.now - before)
    row.started = Date().timeIntervalSince1970
    let start = ContinuousClock.now
    var last: Inference<Output>
    repeat {
        last = try await invoke()
        row.record(last.receipt)
        if !timed, try !verify(last.output) { throw AdaptiveError("incorrect trace output") }
    } while timed ? milliseconds(.now - start) < 2_000 : row.count < 512
    row.ms = milliseconds(.now - start)
    row.ended = Date().timeIntervalSince1970
    guard try verify(last.output) else { throw AdaptiveError("incorrect final output") }
    return row
}

private func trace(_ args: [String]) async throws {
    guard args.count == 6 else { throw AdaptiveError("MODEL PLANS REQUEST DEST MODE") }
    let root = URL(fileURLWithPath: args[1])
    let plans = PlanDirectory(URL(fileURLWithPath: args[2]))
    let destination = URL(fileURLWithPath: args[4])
    let kind = args[5]
    let timed = kind != "audit"
    let arms = timed ? [kind] : ["frozen", "dynamic"]
    var series = [Series]()
    for arm in arms {
        let options = LoadOptions(plans: plans, mode: arm == "frozen" ? .frozen : .dynamic)
        let handle = try await Adaptive.load(model: root, goal: .performance, options: options)
        let row: Series
        switch handle {
        case .text(let engine):
            let x = Prompt([2, 5, 1, 4, 3, 6, 7, 8], maximum: 3)
            let truth = try await engine.model.execute(x, route: engine.model.baseline)
            row = try await exercise(
                arm, timed: timed, invoke: { try await handle.generate(x) },
                verify: { $0.tokens == truth.tokens })
        case .graph(let engine):
            let x = try Evidence.read(FunctionCall.self, at: URL(fileURLWithPath: args[3])).materialize()
            let truth = try await engine.model.execute(x, route: engine.model.baseline)
            row = try await exercise(
                arm, timed: timed, invoke: { try await handle.call(x) },
                verify: { try TensorValues.equivalent($0, truth) })
        default: throw AdaptiveError("use the generated function or tiny language fixture")
        }
        guard row.first.allSatisfy({ $0.decision.calibrated && $0.planSource == .cached }) else {
            throw AdaptiveError("missing installed plan")
        }
        print(
            arm, row.count, row.switches, row.routes, row.ms / Double(row.count),
            row.schedulingMS / Double(row.count))
        series.append(row)
    }
    try Evidence.save(series, at: destination)
}

@main
struct DispatchProbe {
    static func main() async {
        do { try await trace(CommandLine.arguments) } catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8))
            exit(1)
        }
    }
}
