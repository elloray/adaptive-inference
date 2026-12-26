import AdaptiveInference
import Testing

private struct EchoChoice: Workload {
    let identity: PlanIdentity
    let baseline = "a"
    let resident: Set<String> = ["a", "b"]
    func classify(_ input: Int) throws -> RequestClass { forward }
    func execute(_ input: Int, route: String) async throws -> String {
        await Task.yield()
        return route
    }
}

@Test func requestObjectivesAreIndependentOnOneModel() async throws {
    let a = records("a", [10, 10, 10], [4, 4, 4])
    let b = records("b", [7, 7, 7], [8, 8, 8])
    let plan = try table(a, b)
    let model = EchoChoice(identity: plan.identity)
    let engine = try Adaptive.load(model: model, goal: .performance, calibration: plan)
    async let fast = engine.run(0)
    async let efficient = engine.run(1, goal: .energy)
    let (x, y) = try await (fast, efficient)
    #expect(x.output == "b" && y.output == "a")
    #expect(x.receipt.decision.requested == .performance && y.receipt.decision.requested == .energy)
    #expect(engine.goal == .performance)
    let again = try await engine.run(2)
    #expect(again.output == "b" && !again.receipt.decision.switched)
    let forced = try Adaptive.load(model: model, mode: .fixed("b"), calibration: plan)
    let locked = try await forced.run(3, goal: .energy)
    #expect(locked.output == "b" && !locked.receipt.decision.calibrated)
}
