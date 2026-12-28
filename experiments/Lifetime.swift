// Link this client with each release being compared. No model or sample file is needed.
import AdaptiveInference
import Foundation
import Metal

private struct Sample: Codable {
    let calls: Int
    let bytes: Int
}

private struct Snapshot: Codable {
    let nestedPool: Bool
    let steps: [Sample]
    let outputsChecked: Int
    let afterPool: Int
    let limitBytes: Int
    let maximumError: Double
}

@main
struct Lifetime {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 4, let iterations = Int(args[1]), (1...8192).contains(iterations),
            ["default", "pool"].contains(args[2]), let device = MTLCreateSystemDefaultDevice()
        else { throw AdaptiveError("usage: Lifetime ITERATIONS default|pool OUTPUT") }
        let nested = args[2] == "pool"
        let path = URL(fileURLWithPath: args[3])
        let columns = 512
        var values = [Float](repeating: 0, count: columns * columns)
        for i in 0..<columns { values[i * columns + i] = 1 }
        let weights = try Matrix(rows: columns, columns: columns, values)
        let x = try Matrix(rows: 128, columns: columns, (0..<(128 * columns)).map { Float($0 % 97) })
        let executor = ProjectionDevice.gpu(try MetalExecutor())
        func run() throws -> Double {
            try executor.project(x, weights: weights).relativeError(to: x)
        }
        let limit = 192 << 20
        _ = try autoreleasepool { try run() }
        var steps = [Sample(calls: 0, bytes: device.currentAllocatedSize)]
        var highest = 0.0
        try autoreleasepool {
            for i in 1...iterations {
                let error = try nested ? autoreleasepool { try run() } : run()
                guard error.isFinite && error < 1e-5 else { throw AdaptiveError("incorrect projection") }
                highest = max(highest, error)
                let bytes = device.currentAllocatedSize
                let full = bytes - steps[0].bytes >= limit
                if full || i == iterations || i == 1 || i.isMultiple(of: 8) {
                    steps.append(Sample(calls: i, bytes: bytes))
                }
                if full { break }
            }
        }
        let result = Snapshot(
            nestedPool: nested, steps: steps, outputsChecked: steps.last!.calls,
            afterPool: device.currentAllocatedSize, limitBytes: limit, maximumError: highest)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        try encoder.encode(result).write(to: path, options: .withoutOverwriting)
        print("checked", result.outputsChecked, "peak", steps.map(\.bytes).max()!, "after", result.afterPool)
    }
}
