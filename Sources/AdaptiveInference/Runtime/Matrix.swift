import Accelerate
import Foundation

/// Dense row-major matrix product shared by feature extraction and text execution.
func multiply(_ a: [Float], _ b: [Float], rows m: Int, inner k: Int, columns n: Int, transposeB: Bool = false)
    -> [Float]
{
    precondition(a.count == m * k && b.count == k * n)
    var result = [Float](repeating: 0, count: m * n)
    let x = vDSP_Length(m), y = vDSP_Length(k), z = vDSP_Length(n)
    if transposeB && m == 1 {
        // [out, in] × [in, 1] has the same linear result as a one-row
        // projection. Do not transpose the entire vocabulary for each token.
        // vDSP orders lengths as output rows, output columns, reduction.
        vDSP_mmul(b, 1, a, 1, &result, 1, z, x, y)
    } else if transposeB && b.count > a.count + result.count {
        // For short tiles, W @ Xᵀ needs two small activation transposes
        // instead of materializing another complete [in, out] weight.
        var inputT = [Float](repeating: 0, count: a.count)
        var outputT = [Float](repeating: 0, count: result.count)
        vDSP_mtrans(a, 1, &inputT, 1, y, x)
        vDSP_mmul(b, 1, inputT, 1, &outputT, 1, z, x, y)
        vDSP_mtrans(outputT, 1, &result, 1, x, z)
    } else if transposeB {
        var transposed = [Float](repeating: 0, count: b.count)
        vDSP_mtrans(b, 1, &transposed, 1, y, z)
        vDSP_mmul(a, 1, transposed, 1, &result, 1, x, z, y)
    } else {
        vDSP_mmul(a, 1, b, 1, &result, 1, x, z, y)
    }
    return result
}
