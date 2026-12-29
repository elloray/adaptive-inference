import AdaptiveInference
import CoreAI
import Foundation

private let help = """
    adaptive-inference profile [--save FILE]
    adaptive-inference inspect MODEL [--digest SHA256] [--unit UNIT] [--component main|embedding]
    adaptive-inference estimate MODEL [--rows N] [--steps N|open] [--uses N] [--digest SHA256] [--save FILE]
    adaptive-inference estimate TEXT_MODEL --rows PROMPT_TOKENS --max N [--uses N] [--digest SHA256] [--save FILE]
    adaptive-inference estimate MODEL --call CALL.json [--uses N] [--digest SHA256] [--save FILE]
    adaptive-inference run MODEL CALL.json [--goal performance|energy|balanced] [--plan FILE]
        [--unit UNIT | --route ID] [--digest SHA256] [--report FILE] [--private]
        [--learning bundled|disabled] [--power-file JSONL]
    adaptive-inference calibrate MODEL SETS.json [--digest SHA256] [--save FILE] [--power-file JSONL]
        [--decoder UNIT] [--program-index-digest SHA256]
    adaptive-inference transcribe MODEL AUDIO.wav [--goal performance|energy|balanced]
        [--plan FILE] [--mode dynamic|frozen|fixed|direct] [--encoder UNIT]
        [--decoder UNIT] [--prefill greedy|padded|overlap] [--digest SHA256] [--report FILE] [--private | --token-fingerprint]
    adaptive-inference generate MODEL PROMPT [--max N] [--route ID] [--compact q4|q8|f16]
        [--stream] [--temp F] [--top-k N] [--top-p F] [--min-p F] [--rep-penalty F] [--seed N] [--stop TEXT]
        [--goal performance|energy|balanced] [--plan FILE] [--digest SHA256] [--program-index-digest SHA256]
        [--report FILE] [--private | --token-fingerprint]
    adaptive-inference chat MODEL [--compact q4|q8|f16] [--kv f16|i8] [--system TEXT]
        [--max N] [--temp F] [--top-k N] [--top-p F] [--min-p F] [--rep-penalty F] [--seed N]
        [--template auto|chatML|llama3|mistral|plain] [--digest SHA256]
    adaptive-inference benchmark [--model MODEL] [--mode q4|q8|f16] [--kv f16|i8]
        [--prompt-len N] [--decode-steps N] [--save FILE] [--install-priors]
    adaptive-inference plan MEASUREMENTS.json [--save FILE]
    adaptive-inference specialize MODEL.aimodel [--unit UNIT] [--digest SHA256]
    adaptive-inference prime MODEL.aimodel [--unit UNIT] [--digest SHA256]

    UNIT is system, cpu, gpu or ane. Direct uses system defaults unless explicitly overridden.
    Automatic speech loading compares qualified pairs. --decoder pins a single preference.
    Dynamic run, generate and transcribe accept --learning bundled|disabled and --power-file JSONL.
    For run, omit entry to use an unambiguous default. Calibration calls require an explicit entry.
    For ONNX or editable graphs use run with entry forward and the input names from inspect.
    For paired programs use entry encoder-decoder with source and optional continuation.
    Supply prompt for cross-attention. A prefix can omit prompt.
    A streamable graph also accepts entry sequence with prompt and optional continuation.
    For .mlmodel, .mlpackage or .mlmodelc use entry main with named array inputs.
    For a resolved .aimodel sequence or Core ML state use adaptive.sequence/N with prefill/ and decode/i/ bindings.
    For Core AI export directories --component selects main (default) or embedding.
    Inspect without --unit reads the asset summary only. An explicit unit loads the program to resolve ports.
    Optionally pin a route with --route.
    A model with samples may calibrate once at load. Without samples or a plan the baseline runs.
    Explicit plan errors are fatal. The CLI never collects user inputs.
    Use ADAPTIVE_PLAN_DIRECTORY to isolate CLI plans from the system model cache.
    Use --token-fingerprint only for public fixtures. The digest can reveal repeated outputs.
    Use --private to suppress text. Reports contain timings and decisions, without recordings or text.
    """

private struct Arguments {
    let command: String
    var names = [String]()
    var flags = [String: String]()
    var quiet = false
    var fingerprint = false
    var installPriors = false
    var stream = false
    init(_ args: [String]) throws {
        command = args.first ?? "help"
        var next = 1
        while next < args.count {
            let item = args[next]
            next += 1
            if item == "--private" {
                quiet = true
            } else if item == "--stream" {
                guard command == "generate", !stream else { throw AdaptiveError(help) }
                stream = true
            } else if item == "--install-priors" {
                guard command == "benchmark", !installPriors else { throw AdaptiveError(help) }
                installPriors = true
            } else if item == "--token-fingerprint" {
                guard ["generate", "transcribe"].contains(command), !fingerprint else {
                    throw AdaptiveError(help)
                }
                fingerprint = true
            } else if item.hasPrefix("--") {
                let key = String(item.dropFirst(2))
                guard flags[key] == nil, next < args.count else {
                    throw AdaptiveError("duplicate or incomplete option \(key)")
                }
                flags[key] = args[next]
                next += 1
            } else {
                names.append(item)
            }
        }
    }

    func power() throws -> Calibrator.Meter? {
        guard let log = url("power-file") else { return nil }
        let reader = try ChipPowerLog(log)
        return { try await reader.measure($0) }
    }

    func learning() throws -> LearningPolicy {
        switch flags["learning"] ?? "bundled" {
        case "bundled": return .bundled
        case "disabled": return .disabled
        default: throw AdaptiveError("unknown learning policy")
        }
    }

    func tokenDigest(_ ids: [Int]) throws -> String? {
        guard fingerprint else { return nil }
        let words = try ids.map { value -> Int32 in
            guard let word = Int32(exactly: value) else { throw AdaptiveError("token outside Int32 range") }
            return word.littleEndian
        }
        return words.withUnsafeBytes { Evidence.digest(Data($0)) }
    }

    func validate(_ count: Int, _ options: Set<String>) throws {
        guard !(fingerprint && quiet), names.count == count, Set(flags.keys).isSubset(of: options) else {
            throw AdaptiveError(help)
        }
    }
    func option<T: RawRepresentable>(_ name: String, _ fallback: T) throws -> T where T.RawValue == String {
        guard let value = flags[name] else { return fallback }
        guard let result = T(rawValue: value) else { throw AdaptiveError("invalid \(name)") }
        return result
    }
    func url(_ option: String) -> URL? { flags[option].map { URL(fileURLWithPath: $0) } }

    func sampling(defaultTemp: Float = 0.0, defaultTopK: Int = 0, defaultTopP: Float = 1.0) throws -> SamplingConfig {
        let temp: Float
        if let raw = flags["temp"] {
            guard let v = Float(raw), v >= 0 else { throw AdaptiveError("invalid --temp") }
            temp = v
        } else {
            temp = defaultTemp
        }
        let topK: Int
        if let raw = flags["top-k"] {
            guard let v = Int(raw), v >= 0 else { throw AdaptiveError("invalid --top-k") }
            topK = v
        } else {
            topK = defaultTopK
        }
        let topP: Float
        if let raw = flags["top-p"] {
            guard let v = Float(raw), v > 0 && v <= 1 else { throw AdaptiveError("invalid --top-p") }
            topP = v
        } else {
            topP = defaultTopP
        }
        let minP: Float
        if let raw = flags["min-p"] {
            guard let v = Float(raw), v >= 0 && v <= 1 else { throw AdaptiveError("invalid --min-p") }
            minP = v
        } else {
            minP = 0.0
        }
        let rep: Float
        if let raw = flags["rep-penalty"] {
            guard let v = Float(raw), v >= 1 else { throw AdaptiveError("invalid --rep-penalty") }
            rep = v
        } else {
            rep = 1.0
        }
        let seed: UInt64?
        if let raw = flags["seed"] {
            guard let v = UInt64(raw) else { throw AdaptiveError("invalid --seed") }
            seed = v
        } else {
            seed = nil
        }
        let stops = flags["stop"].map { [$0] } ?? []
        return SamplingConfig(
            temperature: temp, topK: topK, topP: topP, minP: minP,
            repetitionPenalty: rep, seed: seed, stopSequences: stops)
    }
}

private struct Performance: Encodable {
    let model: String
    let route: String
    let receipt: Receipt?
    let loadMS, requestMS: Double
    let tokens: Int
    let featuresMS, encoderMS: Double?
    let prefillMS, decodeMS: Double
    var tokenDigest: String? = nil
    var overlapMS: Double? = nil
    var sequenceDigest: String? = nil
}

/// A CLI prediction may omit the function. Sample files keep their named
/// entry so cached qualification has one unambiguous execution boundary.
private struct Prediction: Decodable {
    let entry: String?
    let inputs: [String: TensorValues]
}

private struct Inspection: Encodable {
    let kind, digest: String
    let programs: [ProgramSummary]
    let parameterBytes: Int?
    var candidates: [Route]? = nil
    var editable: EditableModel.Summary? = nil
    var encoder, decoder: EditableModel.Summary?
    var connection: EncoderDecoder.Connection?
    var family: String? = nil
    var graphState: GraphStateSchema? = nil
    var sequenceContract: SequenceSession.Contract? = nil
    var programInference: ProgramInference? = nil
}

@main
struct CLI {
    static func main() async {
        do { try await run(Arguments(Array(CommandLine.arguments.dropFirst()))) } catch {
            FileHandle.standardError.write(Data("adaptive-inference: \(error)\n".utf8))
            exit(1)
        }
    }

    /// Applications pass a PlanDirectory explicitly. Only this executable
    /// honors an environment override, leaving Core AI caches untouched.
    private static var plans: PlanDirectory {
        guard let path = ProcessInfo.processInfo.environment["ADAPTIVE_PLAN_DIRECTORY"], !path.isEmpty
        else { return PlanDirectory() }
        return PlanDirectory(URL(fileURLWithPath: path, isDirectory: true))
    }

    private static func write<T: Encodable>(_ value: T, file: URL? = nil, diagnostic: Bool = false) throws {
        if let file { try Evidence.save(value, at: file) }
        let handle = diagnostic ? FileHandle.standardError : .standardOutput
        handle.write(try Evidence.data(value, readable: !diagnostic))
        handle.write(Data([10]))
    }

    private static func run(_ args: Arguments) async throws {
        if ["help", "--help", "-h"].contains(args.command) { print(help); return }
        if args.command == "profile" {
            try args.validate(0, ["save"])
            try write(HardwareProfile.current(), file: args.url("save"))
            return
        }
        if args.command == "benchmark" {
            try args.validate(0, ["model", "mode", "kv", "prompt-len", "decode-steps", "save"])
            let weightMode: CompactWeightMode
            switch args.flags["mode"] ?? "q4" {
            case "q4": weightMode = .quantizedQ4()
            case "q8": weightMode = .quantizedQ8()
            case "f16": weightMode = .mappedFP16
            default: throw AdaptiveError("invalid --mode (expected q4, q8, or f16)")
            }
            let kvPrecision: KVStoragePrecision
            switch args.flags["kv"] ?? "f16" {
            case "f16": kvPrecision = .float16
            case "i8": kvPrecision = .int8
            default: throw AdaptiveError("invalid --kv (expected f16 or i8)")
            }
            let promptLen = Int(args.flags["prompt-len"] ?? "32") ?? 32
            let decodeSteps = Int(args.flags["decode-steps"] ?? "24") ?? 24
            let report = try await DeviceBenchmarkRunner.run(options: .init(
                modelURL: args.url("model"),
                weightMode: weightMode,
                kvPrecision: kvPrecision,
                promptTokens: promptLen,
                decodeSteps: decodeSteps,
                compareCPUSync: true,
                includeSyntheticLLMIfNoModel: true,
                installCalibratedPriors: args.installPriors,
                persistCalibratedPriors: args.installPriors))
            try write(report, file: args.url("save"), diagnostic: false)
            return
        }
        guard let first = args.names.first else { throw AdaptiveError(help) }
        let root = URL(fileURLWithPath: first)
        let digest = args.flags["digest"]
        let component = try args.flags["component"].map { _ in try args.option("component", CoreAIComponent.main) }
        if component != nil, !Artifact.recognizesBundle(root) {
            throw AdaptiveError("--component requires a Core AI export directory")
        }
        switch args.command {
        case "estimate":
            guard let uses = Int(args.flags["uses"] ?? "1"), uses > 0 else {
                throw AdaptiveError("expected positive --uses")
            }
            let estimate: ColdStartEstimate
            if let file = args.url("call") {
                try args.validate(1, ["digest", "call", "save", "component", "uses"])
                guard root.pathExtension == "aimodel" || Artifact.recognizesBundle(root)
                    || EncoderDecoder.recognizes(root) else {
                    throw AdaptiveError("expected a Core AI program or encoder-decoder package")
                }
                let call = try Evidence.read(FunctionCall.self, at: file)
                let handle = try await Adaptive.load(
                    model: root, options: .init(
                        digest: digest, mode: .frozen, learning: .disabled, coreAIComponent: component))
                estimate = try await handle.estimatePlacement(for: call.materialize(), expectedUses: uses)
            } else if let limit = args.flags["max"] {
                try args.validate(1, ["digest", "rows", "max", "uses", "save"])
                guard let maximum = Int(limit), maximum > 0,
                    let size = args.flags["rows"], let rows = Int(size), rows > 0
                else { throw AdaptiveError("expected prompt token count and generation limit") }
                let decoder = try DenseDecoder(at: root, trustedDigest: digest)
                let workload = try TextWorkload(decoder, metal: try? MetalExecutor())
                let handle = ModelHandle.text(try Adaptive.load(model: workload, mode: .frozen))
                estimate = try await handle.estimateGenerationPlacement(
                    promptTokens: rows, maximum: maximum, expectedUses: uses)
            } else {
                try args.validate(1, ["digest", "rows", "steps", "uses", "save"])
                guard EditableModel.format(at: root) != nil else { throw AdaptiveError(help) }
                let model = try EditableModel(at: root, trustedDigest: digest)
                let size = args.flags["rows"] ?? model.summary.rows.map { String($0) }
                guard let size, let rows = Int(size), rows > 0 else {
                    throw AdaptiveError("expected positive --rows for a dynamic model")
                }
                let handle = ModelHandle.editable(try Adaptive.load(model: model, mode: .frozen))
                if let value = args.flags["steps"] {
                    let steps = Int(value)
                    guard value == "open" || steps != nil else { throw AdaptiveError(help) }
                    estimate = try await handle.estimateSequencePlacement(
                        promptRows: rows, expectedSteps: steps, expectedUses: uses)
                } else {
                    estimate = try await handle.estimatePlacement(rows: rows, expectedUses: uses)
                }
            }
            try write(estimate, file: args.url("save"))
        case "inspect":
            let program = root.pathExtension == "aimodel" || Artifact.recognizesBundle(root)
            try args.validate(1, program ? ["digest", "unit", "component"] : ["digest"])
            if CoreMLWorkload.recognizes(root) {
                try write(try await Adaptive.inspectCoreML(model: root, options: .init(digest: digest)))
            } else if program {
                let model = try Artifact.open(root, expectedDigest: digest, component: component)
                var inspection = Inspection(
                    kind: "program", digest: model.digest, programs: [model.summary], parameterBytes: nil,
                    candidates: try CoreWorkload.identity(for: model).routes,
                    sequenceContract: try model.resolvedSequence())
                if args.flags["unit"] != nil {
                    let unit = try args.option("unit", Preference.system)
                    let loaded = try await CoreWorkload(model, preferences: [unit])
                    inspection.sequenceContract = loaded.sequenceContract
                    inspection.programInference = loaded.programInference
                }
                try write(inspection)
            } else if FileManager.default.fileExists(atPath: root.appending(path: GraphFamily.filename).path) {
                let model = try GraphFamily(at: root, trustedDigest: digest)
                try write(
                    Inspection(
                        kind: "family", digest: model.identity.model, programs: model.summaries,
                        parameterBytes: nil))
            } else if EncoderDecoder.recognizes(root) {
                let model = try EncoderDecoder(at: root, trustedDigest: digest)
                try write(
                    Inspection(
                        kind: EncoderDecoder.entry, digest: model.identity.model, programs: [],
                        parameterBytes: model.encoder.parameterBytes + model.decoder.parameterBytes,
                        candidates: model.identity.routes, encoder: model.encoder.summary,
                        decoder: model.decoder.summary, connection: model.connection))
            } else if let format = EditableModel.format(at: root) {
                let model = try EditableModel(at: root, trustedDigest: digest)
                try write(
                    Inspection(
                        kind: format.rawValue,
                        digest: model.identity.model, programs: [],
                        parameterBytes: model.parameterBytes, candidates: model.identity.routes,
                        editable: model.summary))
            } else if FileManager.default.fileExists(atPath: root.appending(path: "echo-model.json").path) {
                let model = try QwenASR(at: root, trustedDigest: digest)
                let summaries = try ["audio_encoder.aimodel", "decoder.aimodel"].map {
                    try ProgramSummary(asset: root.appending(path: $0))
                }
                try write(
                    Inspection(kind: "speech", digest: model.identity, programs: summaries, parameterBytes: nil)
                )
            } else {
                let model = try DenseDecoder(at: root, trustedDigest: digest)
                // Report generated candidates without specializing any graph
                // or opening optional, pre-exported programs during inspection.
                let generated = try TextWorkload(model, metal: try? MetalExecutor())
                try write(
                    Inspection(
                        kind: "text", digest: model.identity, programs: [], parameterBytes: model.parameterBytes,
                        candidates: generated.identity.routes, family: model.family.rawValue,
                        graphState: model.body.stateSchema
                    ))
            }
        case "run":
            try args.validate(
                2, ["digest", "plan", "goal", "report", "unit", "route", "learning", "power-file", "component"])
            let explicit = try args.flags["unit"].map { _ in try args.option("unit", Preference.system) }
            if explicit != nil && args.flags["route"] != nil { throw AdaptiveError("choose a unit or route") }
            let mode = args.flags["route"].map { ExecutionMode.fixed($0) } ?? .dynamic
            let options = LoadOptions(
                digest: digest, plan: args.url("plan"), plans: plans, mode: mode, preference: explicit,
                learning: try args.learning(), calibrationPower: try args.power(), coreAIComponent: component)
            let call = try Evidence.read(Prediction.self, at: URL(fileURLWithPath: args.names[1]))
            let goal = try args.option("goal", Goal.performance)
            let handle = try await Adaptive.load(model: root, goal: goal, options: options)
            let tensors = try call.inputs.mapValues { try $0.materialize() }
            let item: Inference<[String: NDArray]>
            if let entry = call.entry {
                item = try await handle.call(FunctionInput(entry, tensors))
            } else {
                item = try await handle.call(tensors)
            }
            if !args.quiet { try write(item.output.mapValues { try TensorValues($0) }) }
            try write(item.receipt, file: args.url("report"), diagnostic: true)
        case "calibrate":
            try args.validate(2, ["digest", "program-index-digest", "decoder", "save", "power-file", "component"])
            let sets = try TuningInputs.read(from: URL(fileURLWithPath: args.names[1]), for: root)
            let decoder = try args.flags["decoder"].map { _ in try args.option("decoder", Preference.system) }
            let options = LoadOptions(
                digest: digest, programIndexDigest: args.flags["program-index-digest"], preference: decoder,
                coreAIComponent: component)
            let meter = try args.power()
            let plan = try await Adaptive.calibrate(model: root, samples: sets, options: options, power: meter)
            if let dest = args.url("save") { try plan.save(at: dest) } else { _ = try plans.install(plan) }
            print("Qualified routes:", plan.qualified.sorted().joined(separator: ", "))
            print("Excluded routes:", plan.failures.keys.sorted().joined(separator: ", "))
            for item in plan.rejections ?? [] {
                print("Class rejection", item.route, item.request.phase, item.request.shape, item.reason)
            }
            print(
                "Energy measurements:", plan.observations.filter { $0.mj != nil }.count, "of",
                plan.observations.count)
        case "plan":
            try args.validate(1, ["save"])
            let table = try Calibration.importMeasurements(root)
            if let url = args.url("save") {
                try table.save(at: url)
                _ = try Calibration.load(from: url, identity: table.identity)
                print("Verified plan file")
            } else {
                _ = try plans.install(table)
                print("Installed matching measurements in the local plan directory")
            }
        case "specialize", "prime":
            try args.validate(1, ["unit", "digest", "component"])
            let unit = try args.option("unit", Preference.system)
            let asset = try Artifact.open(root, expectedDigest: digest, component: component)
            try asset.summary.checkRecurrent(on: unit)
            let start = ContinuousClock.now
            if args.command == "specialize" {
                let source = try await ProgramStore.specialize(asset, preference: unit)
                print(source.rawValue, milliseconds(.now - start))
            } else {
                let handle = try await Program(asset: asset.url, preference: unit, required: Set(asset.entries))
                print("Loaded", handle.descriptors.count, "entries", milliseconds(.now - start))
            }
        case "transcribe":
            try args.validate(
                2,
                [
                    "digest", "plan", "goal", "mode", "encoder", "decoder", "prefill", "report", "learning",
                    "power-file",
                ])
            try await speech(root, args)
        case "generate":
            try args.validate(
                2,
                [
                    "digest", "program-index-digest", "max", "goal", "plan", "route", "report", "learning",
                    "power-file", "compact", "temp", "top-k", "top-p", "min-p", "rep-penalty", "seed", "stop",
                ])
            let maximum = Int(args.flags["max"] ?? "64") ?? 0
            let goal = try args.option("goal", Goal.performance)
            let sampling = try args.sampling()
            let compactMode: CompactWeightMode?
            switch args.flags["compact"] {
            case nil:
                compactMode = (args.stream || !sampling.usesFastGPUArgmax || !sampling.stopSequences.isEmpty)
                    ? .quantizedQ4() : nil
            case "q4": compactMode = .quantizedQ4()
            case "q8": compactMode = .quantizedQ8()
            case "f16": compactMode = .mappedFP16
            default: throw AdaptiveError("invalid --compact mode (expected q4, q8, or f16)")
            }
            let settings = LoadOptions(
                digest: digest, programIndexDigest: args.flags["program-index-digest"], plan: args.url("plan"),
                plans: plans,
                mode: args.flags["route"].map { .fixed($0) } ?? .dynamic,
                learning: try args.learning(), calibrationPower: try args.power(),
                preferCompactText: compactMode != nil,
                compactWeightMode: compactMode ?? .quantizedQ4())
            let opened = ContinuousClock.now
            let handle = try await Adaptive.load(model: root, goal: goal, options: settings)
            let start = ContinuousClock.now
            if args.stream {
                var tokenIDs = [Int]()
                var prefillMS = 0.0
                var decodeTotalMS = 0.0
                for try await event in handle.stream(args.names[1], maxTokens: maximum, sampling: sampling) {
                    tokenIDs.append(event.tokenID)
                    if event.step == 0 { prefillMS = event.elapsedMS } else { decodeTotalMS += event.elapsedMS }
                    if !args.quiet && !event.text.isEmpty {
                        FileHandle.standardOutput.write(Data(event.text.utf8))
                        fflush(stdout)
                    }
                }
                if !args.quiet { print() }
                let elapsed = milliseconds(.now - start)
                let modelID: String
                switch handle {
                case .compactText(let e): modelID = e.model.identity.model
                case .text(let e): modelID = e.model.identity.model
                default: modelID = root.lastPathComponent
                }
                try write(
                    Performance(
                        model: modelID, route: "stream/compact-gpu", receipt: nil,
                        loadMS: milliseconds(start - opened), requestMS: elapsed,
                        tokens: tokenIDs.count, featuresMS: nil, encoderMS: nil,
                        prefillMS: prefillMS, decodeMS: decodeTotalMS,
                        tokenDigest: args.tokenDigest(tokenIDs)),
                    file: args.url("report"), diagnostic: true)
            } else {
                let modelID: String
                switch handle {
                case .text(let engine): modelID = engine.model.identity.model
                case .compactText(let engine): modelID = engine.model.identity.model
                default: throw AdaptiveError("expected text model")
                }
                let item = try await handle.generate(args.names[1], maxTokens: maximum, sampling: sampling)
                let elapsed = milliseconds(.now - start)
                if !args.quiet { print(item.output.text) }
                try write(
                    Performance(
                        model: modelID, route: item.receipt.decision.route,
                        receipt: item.receipt, loadMS: milliseconds(start - opened), requestMS: elapsed,
                        tokens: item.output.tokens.count, featuresMS: nil, encoderMS: nil,
                        prefillMS: item.output.prefillMS, decodeMS: item.output.decodeMS.reduce(0, +),
                        tokenDigest: args.tokenDigest(item.output.tokens)),
                    file: args.url("report"), diagnostic: true)
            }
        case "chat":
            try args.validate(
                1,
                [
                    "digest", "compact", "kv", "system", "max", "temp", "top-k", "top-p",
                    "min-p", "rep-penalty", "seed", "template",
                ])
            let weightMode: CompactWeightMode
            switch args.flags["compact"] ?? "q4" {
            case "q4": weightMode = .quantizedQ4()
            case "q8": weightMode = .quantizedQ8()
            case "f16": weightMode = .mappedFP16
            default: throw AdaptiveError("invalid --compact mode (expected q4, q8, or f16)")
            }
            let kvPrecision: KVStoragePrecision
            switch args.flags["kv"] ?? "f16" {
            case "f16": kvPrecision = .float16
            case "i8": kvPrecision = .int8
            default: throw AdaptiveError("invalid --kv (expected f16 or i8)")
            }
            let template = try args.option("template", ChatTemplate.auto)
            let maxTokens = Int(args.flags["max"] ?? "256") ?? 256
            let sampling = try args.sampling(defaultTemp: 0.7, defaultTopK: 40, defaultTopP: 0.9)
            let loadStart = ContinuousClock.now
            let decoder = try CompactDenseDecoder(at: root, mode: weightMode, trustedDigest: digest)
            let loadMS = milliseconds(.now - loadStart)
            let session = try decoder.chat(
                systemPrompt: args.flags["system"], template: template, kvPrecision: kvPrecision)
            let cacheTag = decoder.loadedFromWeightCache ? " [mmap .aqpack cache hit]" : ""
            FileHandle.standardError.write(Data(
                String(
                    format: "Loaded %@ (%dL, %dd, template=%@) in %.1f ms%@. Commands: /undo /reset /stats /quit\n",
                    root.lastPathComponent, decoder.layers, decoder.width, session.template.rawValue, loadMS, cacheTag
                ).utf8))

            while true {
                FileHandle.standardError.write(Data("\n> ".utf8))
                guard let line = readLine() else { break }
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                if trimmed == "/quit" || trimmed == "/exit" { break }
                if trimmed == "/reset" {
                    await session.reset()
                    FileHandle.standardError.write(Data("[KV cache & history reset]\n".utf8))
                    continue
                }
                if trimmed == "/undo" {
                    let undone = try await session.undoLastTurn()
                    let pos = await session.kvPosition()
                    FileHandle.standardError.write(Data(
                        (undone ? "[Undid last turn in O(1); KV position = \(pos)]\n" : "[Nothing to undo]\n").utf8))
                    continue
                }
                if trimmed == "/stats" {
                    let pos = await session.kvPosition()
                    let turns = await session.turnCount
                    if let s = await session.lastTurnStats {
                        FileHandle.standardError.write(Data(
                            String(
                                format: "[turns=%d kv=%d/%d last: prefill %.1fms (delta %d, cached %d) | decode %.1f tok/s]\n",
                                turns, pos, decoder.context, s.prefillMS, s.promptTokensComputed,
                                s.cachedPrefixTokens, s.decodeTokensPerSecond
                            ).utf8))
                    } else {
                        FileHandle.standardError.write(Data("[turns=\(turns) kv=\(pos)/\(decoder.context)]\n".utf8))
                    }
                    continue
                }
                for try await event in session.stream(trimmed, maxTokens: maxTokens, sampling: sampling) {
                    if !event.text.isEmpty {
                        FileHandle.standardOutput.write(Data(event.text.utf8))
                        fflush(stdout)
                    }
                }
                print()
                if let s = await session.lastTurnStats {
                    FileHandle.standardError.write(Data(
                        String(
                            format: "[prefill %.1fms (delta %d, cached %d) | decode %d tok @ %.1f tok/s]\n",
                            s.prefillMS, s.promptTokensComputed, s.cachedPrefixTokens,
                            s.generatedTokens, s.decodeTokensPerSecond
                        ).utf8))
                }
            }
        default: throw AdaptiveError(help)
        }
    }

    private static func speech(_ root: URL, _ args: Arguments) async throws {
        let waveform = try Waveform(url: URL(fileURLWithPath: args.names[1]))
        let goal = try args.option("goal", Goal.performance)
        let mode = args.flags["mode"] ?? "dynamic"
        let encoder = try args.option("encoder", Preference.system)
        let decoder = try args.option(
            "decoder",
            mode == "direct"
                ? Preference.system : (HardwareProfile.current().neuralEngines > 0 ? .ane : .system))
        let fixed = try SpeechRoute(
            encoder: encoder, decoder: decoder, prefill: args.option("prefill", Prefill.greedy))
        let plan = args.url("plan")
        let requested: ExecutionMode
        switch mode {
        case "dynamic", "frozen":
            guard args.flags["encoder"] == nil && args.flags["prefill"] == nil else {
                throw AdaptiveError("use --mode fixed to select a route")
            }
            requested = mode == "dynamic" ? .dynamic : .frozen
        case "direct", "fixed":
            guard plan == nil && args.flags["learning"] == nil && args.flags["power-file"] == nil else {
                throw AdaptiveError("direct and fixed modes do not use plans or calibration options")
            }
            requested = .fixed(fixed.id)
        default: throw AdaptiveError("invalid speech mode")
        }
        let opened = ContinuousClock.now
        let result: Transcript, receipt: Receipt?, model: String
        let start: ContinuousClock.Instant
        if mode == "direct" {
            let package = try QwenASR(at: root, trustedDigest: args.flags["digest"])
            let runner = try await SpeechRunner(package, encoders: [encoder], decoder: decoder)
            model = package.identity
            start = .now
            result = try await runner.transcribe(waveform, encoder: encoder, prefill: fixed.prefill)
            receipt = nil
        } else {
            let options = LoadOptions(
                digest: args.flags["digest"], plan: plan, plans: plans, mode: requested,
                preference: mode == "fixed" || args.flags["decoder"] != nil ? decoder : nil,
                learning: try args.learning(), calibrationPower: try args.power())
            let handle = try await Adaptive.load(model: root, goal: goal, options: options)
            guard case .speech(let engine) = handle else { throw AdaptiveError("expected speech model") }
            model = engine.model.identity.model
            start = .now
            let item = try await handle.transcribe(waveform)
            result = item.output
            receipt = item.receipt
        }
        let elapsed = milliseconds(.now - start)
        let tokenDigest = try args.tokenDigest(result.tokens)
        if !args.quiet { print(result.text) }
        try write(
            Performance(
                model: model, route: receipt?.decision.route ?? fixed.id, receipt: receipt,
                loadMS: milliseconds(start - opened), requestMS: elapsed, tokens: result.tokens.count,
                featuresMS: result.featureMS, encoderMS: result.encoderMS, prefillMS: result.prefillMS,
                decodeMS: result.decodeMS, tokenDigest: tokenDigest, overlapMS: result.overlapMS,
                sequenceDigest: args.tokenDigest(result.tokens + [result.stopToken])),
            file: args.url("report"), diagnostic: true
        )
    }
}
