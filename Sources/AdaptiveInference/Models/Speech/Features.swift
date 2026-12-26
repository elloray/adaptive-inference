import Accelerate
import CoreAI
import Foundation

struct MelBank: Sendable {
    static let shared = MelBank()
    let transform: [Float]
    let filters: [Float]

    private init() {
        // A 400-point periodic Hann DFT, with real and imaginary parts side by side.
        // Folding the window into this small, immutable matrix avoids per-frame setup.
        var table = [Float]()
        table.reserveCapacity(400 * 402)
        for t in 0..<400 {
            let phase = Double(t) * .pi / 200
            let window = 0.5 - 0.5 * cos(phase)
            for k in 0...200 {
                let w = phase * Double(k)
                table.append(Float(window * cos(w)))
                table.append(Float(-window * sin(w)))
            }
        }
        transform = table
        // Slaney's area-normalized triangular filters, 0 to 8 kHz.
        let high = 15.0 + log(8.0) * 27.0 / log(6.4)
        var edges = [Double]()
        for bin in 0..<130 {
            let mel = high * Double(bin) / 129
            edges.append(mel < 15 ? mel * 200 / 3 : 1000 * pow(6.4, (mel - 15) / 27))
        }
        var bands = [Float]()
        for bin in 0...200 {
            let f = Double(bin * 40)
            for band in 0..<128 {
                let a = edges[band], b = edges[band + 1], c = edges[band + 2]
                let triangle = max(0, min((f - a) / (b - a), (c - f) / (c - b)))
                bands.append(Float(2 * triangle / (c - a)))
            }
        }
        filters = bands
    }

    struct Block {
        let chunks: [Float16]
        let mask: [Float16]
        let valid: Int
    }

    func blocks(_ samples: [Float]) throws -> [Block] {
        try require((1...480000).contains(samples.count), "expected up to 30 seconds of audio")
        let n = max(16000, samples.count)
        let frames = n / 160
        var padded = [Float](repeating: 0, count: n + 400)
        padded.replaceSubrange(200..<(200 + samples.count), with: samples)
        for i in 0..<200 {
            padded[i] = padded[400 - i]
            padded[200 + n + i] = padded[200 + n - 2 - i]
        }
        var mel = [Float]()
        mel.reserveCapacity(frames * 128)
        for start in stride(from: 0, to: frames, by: 160) {
            let length = min(frames - start, 160)
            var windows = [Float]()
            windows.reserveCapacity(400 * length)
            for i in start..<(start + length) {
                windows.append(contentsOf: padded[i * 160..<(i * 160 + 400)])
            }
            let spectrum = multiply(windows, transform, rows: length, inner: 400, columns: 402)
            var power = [Float](repeating: 0, count: length * 201)
            for i in power.indices {
                let re = spectrum[i * 2], im = spectrum[i * 2 + 1]
                power[i] = re * re + im * im
            }
            let bands = multiply(power, filters, rows: length, inner: 201, columns: 128)
            mel.append(contentsOf: bands.map { log10f(max(1e-10, $0)) })
        }
        let floor = (mel.max() ?? 0) - 8
        var result = [Block]()
        for start in stride(from: 0, to: frames, by: 800) {
            let count = min(800, frames - start)
            let valid = (count / 100) * 13 + (count % 100 + 7) / 8
            var chunks = [Float16](repeating: 0, count: 800 * 128)
            for t in 0..<count {
                let base = (t / 100) * 12800 + t % 100
                for k in 0..<128 {
                    let value = mel[(start + t) * 128 + k]
                    chunks[base + k * 100] = Float16((max(value, floor) + 4) * 0.25)
                }
            }
            let mask = (0..<104).map { Float16($0 < valid ? 0 : -40000) }
            result.append(Block(chunks: chunks, mask: mask, valid: valid))
        }
        return result
    }
}
