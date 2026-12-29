import Accelerate
import Foundation

/// Dense row-major matrix product backed by Apple Accelerate BLAS (`cblas_sgemm` /
/// `cblas_sgemv`) so Apple Silicon AMX matrix coprocessors are engaged directly
/// with zero temporary transpose allocations.
func multiply(_ a: [Float], _ b: [Float], rows m: Int, inner k: Int, columns n: Int, transposeB: Bool = false)
    -> [Float]
{
    precondition(a.count == m * k && b.count == k * n)
    guard m > 0 && k > 0 && n > 0 else { return [] }
    var result = [Float](repeating: 0, count: m * n)
    let canUseBLAS = m <= Int(Int32.max) && k <= Int(Int32.max) && n <= Int(Int32.max)
    if canUseBLAS {
        a.withUnsafeBufferPointer { aPtr in
            b.withUnsafeBufferPointer { bPtr in
                result.withUnsafeMutableBufferPointer { cPtr in
                    guard let aBase = aPtr.baseAddress, let bBase = bPtr.baseAddress,
                        let cBase = cPtr.baseAddress
                    else { return }
                    if m == 1 && transposeB {
                        // Single-token GEMV: y[n] = B[n, k] * x[k] directly on AMX/NEON.
                        cblas_sgemv(
                            CblasRowMajor, CblasNoTrans, Int32(n), Int32(k),
                            1.0, bBase, Int32(k), aBase, 1, 0.0, cBase, 1)
                    } else {
                        cblas_sgemm(
                            CblasRowMajor,
                            CblasNoTrans,
                            transposeB ? CblasTrans : CblasNoTrans,
                            Int32(m), Int32(n), Int32(k),
                            1.0,
                            aBase, Int32(k),
                            bBase, Int32(transposeB ? k : n),
                            0.0,
                            cBase, Int32(n))
                    }
                }
            }
        }
        return result
    }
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
