import Accelerate
import Foundation

/// Dense row-major matrix product shared by feature extraction and text execution.
func multiply(_ a: [Float], _ b: [Float], rows m: Int, inner k: Int, columns n: Int, transposeB: Bool = false)
    -> [Float]
{
    precondition(a.count == m * k && b.count == k * n)
    var result = [Float](repeating: 0, count: m * n)
    let x = vDSP_Length(m), y = vDSP_Length(k), z = vDSP_Length(n)
    if transposeB {
        var transposed = [Float](repeating: 0, count: b.count)
        vDSP_mtrans(b, 1, &transposed, 1, y, z)
        vDSP_mmul(a, 1, transposed, 1, &result, 1, x, z, y)
    } else {
        vDSP_mmul(a, 1, b, 1, &result, 1, x, z, y)
    }
    return result
}
