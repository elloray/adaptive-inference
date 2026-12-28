import Foundation

/// Logical [B,C,H,W] to [B,windowRows,windowColumns,C,tileArea].
/// Padding is explicit and removed by the inverse transform.
public struct WindowLayout: Sendable {
    public let dimensions: [Int]
    public let packedShape: [Int]
    public let count, packedCount: Int
    private let h, w, tileH, tileW: Int

    public init(shape: [Int], tileH: Int, tileW: Int) throws {
        try require(shape.count == 4, "expected BCHW")
        count = try product(shape)
        self.dimensions = shape
        self.h = shape[2]
        self.w = shape[3]
        self.tileH = tileH
        self.tileW = tileW
        let area = try product([tileH, tileW])
        packedShape = [shape[0], (h - 1) / tileH + 1, (w - 1) / tileW + 1, shape[1], area]
        packedCount = try product(packedShape)
    }

    private func mapped(_ i: Int) -> Int {
        let x = i % w, y = i / w % h, c = i / w / h % dimensions[1], b = i / w / h / dimensions[1]
        let tile = (b * packedShape[1] + y / tileH) * packedShape[2] + x / tileW
        return (tile * dimensions[1] + c) * packedShape[4] + (y % tileH) * tileW + x % tileW
    }

    public func pack<T>(_ values: [T], padding: T, budget: Int = 1 << 30) throws -> [T] {
        try require(
            values.count == count && packedCount <= budget / max(MemoryLayout<T>.stride, 1), "window storage")
        var result = [T](repeating: padding, count: packedCount)
        for i in values.indices { result[mapped(i)] = values[i] }
        return result
    }

    public func unpack<T>(_ windows: [T]) throws -> [T] {
        try require(windows.count == packedCount, "packed window shape")
        return (0..<count).map { windows[mapped($0)] }
    }

    public func alignedBytes(elementSize: Int, line: Int) throws -> Int {
        let bytes = try product([packedShape[4], elementSize])
        try require(line > 0, "alignment must be positive")
        return try product([packedCount / packedShape[4], (bytes - 1) / line + 1, line])
    }
}
