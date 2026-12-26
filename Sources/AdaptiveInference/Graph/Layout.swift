import Foundation

/// Tensor strides use elements. Negative strides can be packed from a checked host buffer.
public struct DenseLayout: Sendable, Equatable {
    public let shape: [Int]
    public let strides: [Int]
    public let count: Int
    let block: Int
    let rank: Int

    public init(shape: [Int], strides: [Int]) throws {
        try require(shape.count == strides.count, "rank mismatch")
        count = try product(shape)
        self.shape = shape
        self.strides = strides
        var block = 1, rank = shape.count
        var bound = 0
        for (n, s) in zip(shape, strides) {
            let distance = (n - 1).multipliedReportingOverflow(by: s)
            let sum = bound.addingReportingOverflow(Int(clamping: distance.partialValue.magnitude))
            try require(
                !distance.overflow && !sum.overflow && distance.partialValue != Int.min, "invalid stride")
            bound = sum.partialValue
        }
        while rank > 0 && (shape[rank - 1] == 1 || strides[rank - 1] == block) {
            rank -= 1
            block *= shape[rank]
        }
        self.block = block
        self.rank = rank
    }

    func forEachBlock(_ body: (Int, Int, Int) throws -> Void) rethrows {
        for row in 0..<(count / block) {
            var rem = row, offset = 0
            for axis in (0..<rank).reversed() {
                offset += (rem % shape[axis]) * strides[axis]
                rem /= shape[axis]
            }
            try body(row * block, offset, block)
        }
    }

    public func pack<T>(_ storage: [T], origin: Int = 0) throws -> [T] {
        var result = [T]()
        try forEachBlock { _, offset, width in
            let begin = origin.addingReportingOverflow(offset)
            try require(
                !begin.overflow && begin.partialValue >= 0 && begin.partialValue <= storage.count - width,
                "layout outside backing storage")
            result.append(contentsOf: storage[begin.partialValue..<(begin.partialValue + width)])
        }
        return result
    }
}
