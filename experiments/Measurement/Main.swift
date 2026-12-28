import AdaptiveInference
import Foundation

struct Probe: Codable {
    let model: String
    let verificationMS: Double
    let loadMS: Double
    var rows = [Observation]()
}

@main
struct SpeechLab {
    static func main() async {
        do { try await run() } catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8))
            exit(1)
        }
    }

    static func run() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.first == "decisions", args.count == 3 {
            return try Experiment.verifyDecisions(
                URL(fileURLWithPath: args[1]), plan: URL(fileURLWithPath: args[2]))
        }
        if args.first == "fit", args.count == 3 {
            return try Experiment.fit(URL(fileURLWithPath: args[1]), URL(fileURLWithPath: args[2]))
        }
        guard args.count >= 8 else {
            throw AdaptiveError(
                "run under the host experiment lock: probe MODEL DIGEST WAV_DIR MANIFEST OUT DECODER ENCODERS [LIMIT]"
            )
        }
        let root = URL(fileURLWithPath: args[1])
        let inputs = try Clip.read(URL(fileURLWithPath: args[4]), root: URL(fileURLWithPath: args[3]))
        let destination = URL(fileURLWithPath: args[5])
        let encoders = try args[7].split(separator: ",").map { name -> Preference in
            guard let unit = Preference(rawValue: String(name)) else { throw AdaptiveError("bad encoder") }
            return unit
        }
        guard let decoder = Preference(rawValue: args[6]), !encoders.isEmpty,
            !FileManager.default.fileExists(atPath: destination.path)
        else { throw AdaptiveError("bad decoder or existing output") }
        let before = ContinuousClock.now
        let package = try QwenASR(at: root, trustedDigest: args[2])
        let verified = ContinuousClock.now
        let model = try await SpeechRunner(package, encoders: Set(encoders), decoder: decoder)
        var data = Probe(
            model: package.identity, verificationMS: milliseconds(verified - before),
            loadMS: milliseconds(.now - verified))
        if ["replay", "replay-v3"].contains(args[0]), args.count == 10,
            let id = Int(args[9]), inputs.indices.contains(id)
        {
            return try await Experiment.replay(
                model, clip: inputs[id], plan: URL(fileURLWithPath: args[8]), destination: destination,
                qualified: args[0] == "replay-v3")
        }
        if args[0] == "batch", args.count == 9 {
            return try await Experiment.run(
                inputs: inputs, runner: model,
                scheduleURL: URL(fileURLWithPath: args[8]), resultURL: destination,
                verificationMS: data.verificationMS, loadMS: data.loadMS)
        }
        let policies: [Prefill]
        switch args[0] {
        case "truth": policies = [.greedy]
        case "probe": policies = [.greedy, .padded]
        case "probe-all": policies = Prefill.allCases
        default: throw AdaptiveError("expected probe")
        }
        let maximum = args.count > 8 ? Int(args[8]) ?? 0 : inputs.count
        guard (1...inputs.count).contains(maximum) else { throw AdaptiveError("bad limit") }
        for clip in inputs.prefix(maximum) {
            for device in encoders {
                for policy in policies {
                    let start = ContinuousClock.now
                    let result = try await model.transcribe(clip.waveform, encoder: device, prefill: policy)
                    let elapsed = milliseconds(.now - start)
                    data.rows.append(
                        Observation(
                            clip, result, encoder: device, decoder: decoder, policy: policy, ms: elapsed))
                }
            }
            try Evidence.save(data, at: destination)
        }
    }
}
