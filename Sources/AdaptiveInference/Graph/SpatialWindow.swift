import Foundation

/// A fixed batch of one. Within a program a row is a pixel in scan order.
/// The original height and width are part of the tensor ABI and identity.
public struct ImageShape: Hashable, Encodable, Sendable {
    public let height, width: Int
    public var pixels: Int { height * width }

    public init(height: Int, width: Int) throws {
        let count = try product([height, width])
        try require(count <= 65_536, "image exceeds pixel budget")
        self.height = height
        self.width = width
    }
}

/// A stride-one, size-preserving window. Dense convolutions expose patch
/// extraction and projection as two stages. A depthwise or grouped product
/// directly consumes the window, without expanding an im2col buffer.
public struct SpatialWindow: Hashable, Sendable {
    public enum Operation: Hashable, Sendable {
        case patches
        case grouped(filter: String, groups: Int, outputs: Int)
        case maximum
        case average(includePadding: Bool)
    }

    public let image: ImageShape
    public let operation: Operation
    let height, width, dy, dx, top, left: Int
    var area: Int { height * width }
    var name: String {
        switch operation {
        case .patches: "patches"
        case .grouped: "groupedConv2d"
        case .maximum: "maxPool2d"
        case .average: "averagePool2d"
        }
    }

    public init(
        _ operation: Operation, image: ImageShape, kernel: [Int], dilation: [Int] = [1, 1],
        paddingTop: Int, paddingLeft: Int
    ) throws {
        guard kernel.count == 2, dilation.count == 2,
            (kernel + dilation).allSatisfy({ (1...256).contains($0) }),
            kernel[0] * kernel[1] <= 1024,
            (0...((kernel[0] - 1) * dilation[0])).contains(paddingTop),
            (0...((kernel[1] - 1) * dilation[1])).contains(paddingLeft)
        else { throw AdaptiveError("invalid spatial kernel, dilation or padding") }
        if case .grouped(let filter, let groups, let outputs) = operation {
            try require(
                !filter.isEmpty && groups > 0 && (1...65536).contains(outputs) && outputs.isMultiple(of: groups),
                "invalid grouped filter geometry")
        }
        self.image = image
        self.operation = operation
        height = kernel[0]
        width = kernel[1]
        dy = dilation[0]
        dx = dilation[1]
        top = paddingTop
        left = paddingLeft
        // A dilated pooling window must have a defined result at every pixel.
        switch operation {
        case .average(includePadding: false), .maximum:
            for (size, taps, rate, pad) in [(image.height, height, dy, top), (image.width, width, dx, left)] {
                for i in 0..<size {
                    let k = max(0, (pad - i + rate - 1) / rate)
                    try require(k < taps && i - pad + k * rate < size, "empty spatial pooling window")
                }
            }
        default: break
        }
    }

    var parameters: [String] {
        if case .grouped(let key, _, _) = operation { return [key] }
        return []
    }

    var signature: [String] {
        var dims = [image.height, image.width, height, width, dy, dx, top, left]
        switch operation {
        case .grouped(_, let groups, let outputs): dims += [groups, outputs]
        case .average(let include): dims.append(include ? 1 : 0)
        default: break
        }
        return dims.map(String.init)
    }

    func channels(for input: Int) throws -> Int {
        try require((1...65536).contains(input), "invalid image channels")
        let count: Int
        switch operation {
        case .patches: count = input * area
        case .grouped(_, let groups, let outputs):
            try require(input.isMultiple(of: groups), "image channels do not match groups")
            count = outputs
        case .average, .maximum: count = input
        }
        try require(count <= 65536 && image.pixels * count <= (1 << 24), "spatial activation budget exceeded")
        return count
    }

    func validate(_ weights: [String: Matrix], input: Int) throws {
        _ = try channels(for: input)
        if case .grouped(let key, let groups, let outputs) = operation {
            guard let filter = weights[key], filter.rows == outputs, filter.columns == input / groups * area else {
                throw AdaptiveError("spatial weight shape mismatch")
            }
        }
    }

    func evaluate(_ x: Matrix, weights: [String: Matrix]) throws -> Matrix {
        try require(x.rows == image.pixels, "wrong image size")
        try validate(weights, input: x.columns)
        let outputs = try channels(for: x.columns)
        var result = [Float](repeating: 0, count: x.rows * outputs)
        var offsets = [Int](repeating: -1, count: area)
        for pixel in 0..<x.rows {
            if pixel.isMultiple(of: image.width) { try Task.checkCancellation() }
            let y = pixel / image.width - top, z = pixel % image.width - left
            var valid = 0
            for k in 0..<area {
                let r = y + (k / width) * dy, c = z + (k % width) * dx
                if r >= 0 && r < image.height && c >= 0 && c < image.width {
                    offsets[k] = (r * image.width + c) * x.columns
                    valid += 1
                } else { offsets[k] = -1 }
            }
            let start = pixel * outputs
            switch operation {
            case .patches:
                // ONNX filter layout is [out, in, kernel height, kernel width].
                for channel in 0..<x.columns {
                    let base = start + channel * area
                    for k in 0..<area where offsets[k] >= 0 {
                        result[base + k] = x.elements[offsets[k] + channel]
                    }
                }
            case .grouped(let key, let groups, _):
                guard let filter = weights[key] else { throw AdaptiveError("missing grouped filter") }
                let span = x.columns / groups
                for out in 0..<outputs {
                    let first = (out / (outputs / groups)) * span
                    var sum = 0.0
                    for c in 0..<span {
                        let j = out * filter.columns + c * area
                        for k in 0..<area where offsets[k] >= 0 {
                            sum += Double(x.elements[offsets[k] + first + c]) * Double(filter.elements[j + k])
                        }
                    }
                    result[start + out] = Float(sum)
                }
            case .maximum:
                for c in 0..<outputs {
                    var value = -Float.infinity
                    for offset in offsets where offset >= 0 { value = max(value, x.elements[offset + c]) }
                    result[start + c] = value
                }
            case .average(let include):
                let count = Double(include ? area : valid)
                for c in 0..<outputs {
                    var sum = 0.0
                    for offset in offsets where offset >= 0 { sum += Double(x.elements[offset + c]) }
                    result[start + c] = Float(sum / count)
                }
            }
        }
        return try Matrix(rows: x.rows, columns: outputs, result)
    }
}
