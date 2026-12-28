import Foundation
import Testing
@testable import AdaptiveInference

func fixture(_ rows: Int, _ columns: Int, seed: Int = 0) throws -> Matrix {
    let v = (0..<(rows * columns)).map { i in sinf(Float(i + seed) * 0.221) }
    return try Matrix(rows: rows, columns: columns, v)
}

func naive(_ input: Matrix, _ weight: Matrix) throws -> Matrix {
    var values = [Float]()
    for row in 0..<input.rows {
        for col in 0..<weight.rows {
            var sum = 0.0
            for k in 0..<weight.columns {
                sum +=
                    Double(input.elements[row * input.columns + k])
                    * Double(weight.elements[col * weight.columns + k])
            }
            values.append(Float(sum))
        }
    }
    return try Matrix(rows: input.rows, columns: weight.rows, values)
}

@Test func projectionBackends() async throws {
    let x = try fixture(13, 17)
    let weight = try fixture(11, 17, seed: 2)
    let baseline = try naive(x, weight)
    let gpu = try MetalExecutor()
    for device in [ProjectionDevice.cpu, .gpu(gpu)] {
        let y = try device.project(x, weights: weight)
        #expect(try y.relativeError(to: baseline) < 1e-5)
        let z = try device.pointwise(x.transpose(), weights: weight)
        #expect(try z.transpose().relativeError(to: baseline) < 1e-5)
        let pieces = try device.fused(x, weights: [weight, weight.taking(1..<3), weight])
        #expect(try pieces[0].relativeError(to: baseline) < 1e-5)
        #expect(try pieces[2].relativeError(to: baseline) < 1e-5)
        #expect(try pieces[1].relativeError(to: naive(x, weight.taking(1..<3))) < 1e-5)
    }
    let split = try await SplitProjection.run(x, weights: weight, cpuRows: 7, gpu: gpu)
    #expect(try split.output.relativeError(to: baseline) < 1e-5)
    #expect(split.elapsedMS >= max(split.cpuMS, split.gpuMS))
    #expect(split.mergeMS > 0 && split.submittedBytes > 0)
    #expect(throws: AdaptiveError.self) { try ProjectionDevice.cpu.project(x, weights: x.transpose()) }
}

@Test func lowBitLinear() throws {
    let gpu = try MetalExecutor()
    let x = try fixture(5, 17)
    let w = try fixture(11, 17, seed: 3)
    for bits in [4, 8] {
        let q = try PackedWeights(w, bits: bits, groupSize: 5)
        #expect(q.bytes.count == (w.elements.count * bits + 7) / 8)
        let decoded = try q.unpack()
        for i in w.elements.indices {
            let group = (i / 17) * 4 + i % 17 / 5
            #expect(abs(decoded.elements[i] - w.elements[i]) <= q.scales[group] / 2 + 1e-6)
        }
        let y = try q.project(x, on: gpu)
        #expect(try y.relativeError(to: naive(x, decoded)) < 1e-5)
    }
    #expect(throws: AdaptiveError.self) { try PackedWeights(w, bits: 3, groupSize: 1) }
}

@Test func finiteRewrites() throws {
    let x = try Matrix(rows: 1, columns: 4, [64000, -64000, 0, -0.05])
    let norm = try x.rmsNorm(gain: [1, 1, 1, 1], epsilon: 0.00001)
    #expect(abs(norm.elements[0] - sqrtf(2)) < 0.0001)
    #expect(try x.silu().elements[1] == 0)
    #expect(try x.addingHalfResidual(x, scale: 4).elements[0] == 128000)
    #expect(throws: AdaptiveError.self) { try x.addingHalfResidual(x, scale: 1) }
    #expect(throws: AdaptiveError.self) { try Matrix(rows: Int.max, columns: 2, []) }
}

@Test func oneTokenMatrixVectorProductUsesOutputHeight() throws {
    for (inputWidth, outputWidth) in [(7, 3), (2, 11), (8, 1), (1, 5)] {
        let input = try fixture(1, inputWidth, seed: 54)
        let weight = try fixture(outputWidth, inputWidth, seed: 23)
        let expected = try naive(input, weight)
        let result = try ProjectionDevice.cpu.project(input, weights: weight)
        #expect(result.rows == 1 && result.columns == outputWidth)
        #expect(try result.relativeError(to: expected) < 1e-5)
    }
}

@Test func projectionShortTilesAvoidASecondFullWeightMatrix() throws {
    for (rows, width, channels) in [(2, 127, 11), (3, 13, 61), (4, 8, 8), (17, 7, 11)] {
        let input = try fixture(rows, width, seed: 33)
        let weight = try fixture(channels, width, seed: 73)
        let result = try ProjectionDevice.cpu.project(input, weights: weight)
        #expect(try result.worstRowError(to: naive(input, weight)) < 0.00001)
    }
}
