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

private struct SlowAdmission: Workload {
    let identity: PlanIdentity
    let baseline = "a"
    let resident: Set<String> = ["a", "b"]
    func classify(_ input: Int) -> RequestClass { forward }
    func admit(_ request: RequestClass, route: String, resources: Resources) async throws {
        try await Task.sleep(for: .milliseconds(16))
    }
    func execute(_ input: Int, route: String) async -> Int { input }
}

@Test func admissionTimeCannotMakeHealthyExecutionLookSlow() async throws {
    let plan = try table(records("a", [10, 10, 10]), records("b", [7, 7, 7]))
    let model = SlowAdmission(identity: plan.identity)
    let engine = try Adaptive.load(model: model, calibration: plan)
    for n in 0..<7 {
        let response = try await engine.run(n)
        let r = response.receipt
        #expect(response.output == n)
        #expect(r.decision.route == "b" && !r.decision.switched)
        #expect(r.schedulerMS >= 15 && r.elapsedMS >= r.schedulerMS)
        #expect(r.executionMS != nil && r.executionMS == r.feedbackMS)
        #expect((r.feedbackMS ?? r.elapsedMS) < r.elapsedMS - 10)
    }
}
