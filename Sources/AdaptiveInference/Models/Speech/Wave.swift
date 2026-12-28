import Foundation

/// Uncompressed mono signed PCM16 at 16 kHz. Unknown WAV chunks are skipped, including pad bytes.
public struct Waveform: Sendable {
    public let samples: [Float]
    public var seconds: Double { Double(samples.count) / 16000 }
    public init(samples: [Float]) throws {
        try require(!samples.isEmpty && samples.allSatisfy(\.isFinite), "empty or non-finite waveform")
        self.samples = samples
    }
    public init(url: URL) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        try require(
            data.count >= 12 && data.prefix(4) == Data("RIFF".utf8) && data[8..<12] == Data("WAVE".utf8),
            "expected a RIFF WAV")
        func u32(_ i: Int) -> Int {
            data.withUnsafeBytes {
                Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: i, as: UInt32.self)))
            }
        }
        func u16(_ i: Int) -> Int {
            data.withUnsafeBytes {
                Int(UInt16(littleEndian: $0.loadUnaligned(fromByteOffset: i, as: UInt16.self)))
            }
        }
        let end = u32(4) + 8
        try require(end <= data.count && end >= 12, "invalid WAV length")
        var pcm: Range<Int>?
        var i = 12
        var validFormat = false
        while i + 8 <= end {
            let tag = String(decoding: data[i..<(i + 4)], as: UTF8.self)
            let size = u32(i + 4)
            i += 8
            try require(i + size <= end, "truncated WAV")
            if tag == "fmt " {
                try require(
                    !validFormat && size >= 16 && u16(i) == 1 && u16(i + 2) == 1 && u32(i + 4) == 16000
                        && u16(i + 12) == 2 && u16(i + 14) == 16,
                    "use mono PCM16, 16 kHz")
                validFormat = true
            } else if tag == "data" {
                try require(pcm == nil && size > 0 && size.isMultiple(of: 2), "invalid PCM chunk")
                pcm = i..<(i + size)
            }
            i += size + (size & 1)
        }
        guard validFormat, let pcm else { throw AdaptiveError("missing WAV format or audio") }
        samples = data.withUnsafeBytes { bytes in
            stride(from: pcm.lowerBound, to: pcm.upperBound, by: 2).map {
                Float(Int16(littleEndian: bytes.loadUnaligned(fromByteOffset: $0, as: Int16.self))) / 32768
            }
        }
    }
}
