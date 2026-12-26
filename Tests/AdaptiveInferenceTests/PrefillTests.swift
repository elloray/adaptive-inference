import Testing
@testable import AdaptiveInference

@Test func causalProducerBoundariesAreRespected() throws {
    let ready = [9, 113, 149]
    let widths = [8, 64, 16]
    let serial = try Prefill.padded.schedule(ready: ready, widths: widths, capacity: 256)
    #expect(serial.map(\.after) == [2, 2, 2])
    let simple = try Prefill.overlap.schedule(ready: ready, widths: widths, capacity: 256)
    #expect(simple.map(\.after) == [1, 2, 2])
    #expect(simple.map(\.offset) == serial.map(\.offset))
    #expect(simple.map(\.width) == serial.map(\.width))
    #expect(simple.map(\.take) == serial.map(\.take))
    let advanced = try Prefill.overlap.schedule(
        ready: ready, widths: widths, capacity: 256, canRewrite: true)
    #expect(advanced.map(\.after) == [1, 1, 2])
    #expect(advanced.map(\.offset) == [0, 64, 112])
    #expect(advanced.map(\.take) == [64, 48, 37])
    let small = try Prefill.overlap.schedule(
        ready: [9, 72], widths: widths, capacity: 128, canRewrite: true)
    #expect(small.map(\.after) == [0, 1])
    #expect(small.map(\.width) == [8, 64])
    for invalid in [[], [-1, 2], [9, 8], [0, 0], [1, 257]] {
        #expect(throws: AdaptiveError.self) {
            try Prefill.overlap.schedule(ready: invalid, widths: widths, capacity: 256)
        }
    }
    #expect(throws: AdaptiveError.self) {
        try Prefill.overlap.schedule(ready: [12], widths: widths, capacity: 12)
    }
}

@Test func pipelinedPrefillPreservesWorkAndCausality() throws {
    // Includes non-model-specific, non-power-of-two and singleton width sets.
    for widths in [[64, 16, 8], [4, 12, 24, 4], [3], [1, 8, 2]] {
        let minimum = try #require(widths.min())
        for length in 1...1024 {
            let exact = try Prefill.padded.blocks(length: length, widths: widths)
            for rewrite in [true, false] {
                let ready = [0, min(5, length), max(min(5, length), length / 3), length, length]
                let plan = try Prefill.overlap.schedule(
                    ready: ready, widths: widths, capacity: 1100, canRewrite: rewrite)
                try require(plan.map(\.width).sorted() == exact.map(\.width).sorted(), "additional work")
                var filled = 0
                var previous = 0
                for (ordinal, step) in plan.enumerated() {
                    try require(
                        step.after >= previous && step.offset == filled && step.offset % minimum == 0
                            && step.take > 0 && step.take <= step.width && step.offset + step.width <= 1100
                            && step.offset + step.take <= ready[step.after],
                        "unavailable input or invalid write")
                    if !rewrite {
                        try require(
                            step.width == exact[ordinal].width && step.take == exact[ordinal].take,
                            "unlicensed state rewrite")
                    }
                    previous = step.after
                    filled += step.take
                }
                try require(filled == length, "incomplete prompt")
            }
        }
    }
}
