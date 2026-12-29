import Foundation
import CoreAI

/// Supplied only for one-time local qualification. New request shapes without
/// representative examples continue to use a verified reference route.
public enum TuningInputs: Sendable {
    case graph([CalibrationSet<FunctionInput>])
    case speech([CalibrationSet<Waveform>])
    case text([CalibrationSet<Prompt>])
}

public extension HardwareProfile {
    /// Presence is a filter, not evidence that a specific asset will run on a unit.
    var preferences: Set<Preference> {
        var devices: Set<Preference> = [.system, .cpu]
        if metal != nil { devices.insert(.gpu) }
        if neuralEngines > 0 { devices.insert(.ane) }
        return devices
    }
}

public extension Adaptive {
    /// Native Swift graphs use the same reference and numerical gate as
    /// imported files. The returned plan can be supplied to Adaptive.load.
    static func calibrate(
        model program: TensorProgram, samples: [CalibrationSet<FunctionInput>],
        stateBudget: MemoryBudget? = nil, power: Calibrator.Meter? = nil,
        preset: CalibrationPreset = .defaultForCurrentPlatform
    ) async throws -> Calibration {
        let model = try EditableModel(program: program, stateBudget: stateBudget)
        return try await tune(model, samples: .graph(samples), power: power, preset: preset)
    }

    /// Perform one explicit calibration using independent inputs for qualification.
    /// Use this API to inspect results before installation or supply custom data.
    static func calibrate(
        model directory: URL, samples: TuningInputs,
        options: LoadOptions = .init(), power: Calibrator.Meter? = nil
    ) async throws -> Calibration {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        try require(options.plan == nil, "calibration cannot consume a previous plan")
        if case .fixed = options.mode { throw AdaptiveError("fixed mode does not calibrate") }
        let preset = options.calibrationPreset
        switch samples {
        case .graph:
            try require(options.preference == nil, "graph calibration compares all available preferences")
            if options.coreAIComponent == nil, CoreMLWorkload.recognizes(root) {
                let info = try await CoreMLImport(at: root, options: options)
                let model = try await CoreMLWorkload(info, budget: options.stateBudget)
                return try await tune(model, samples: samples, power: power, preset: preset)
            }
            guard let asset = try Artifact.program(at: root, options: options) else {
                let familyPackage = FileManager.default.fileExists(atPath: root.appending(path: GraphFamily.filename).path)
                if !familyPackage, EncoderDecoder.recognizes(root) {
                    return try await tune(openPair(root, options: options), samples: samples, power: power, preset: preset)
                }
                if !familyPackage, EditableModel.format(at: root) != nil {
                    let model = try openEditable(root, options: options)
                    return try await tune(model, samples: samples, power: power, preset: preset)
                }
                let family = try GraphFamily(at: root, trustedDigest: options.digest)
                return try await tune(family, samples: samples, store: options.programStore, power: power, preset: preset)
            }
            return try await tune(
                asset, samples: samples, store: options.programStore, power: power,
                stateBudget: options.stateBudget, preset: preset)
        case .speech:
            let package = try QwenASR(at: root, trustedDigest: options.digest)
            return try await tune(package, samples: samples, options: options, power: power)
        case .text:
            try require(options.preference == nil, "text calibration uses registered backends")
            if options.preferCompactText {
                let model = try openCompactText(at: root, options: options)
                return try await tune(model, samples: samples, power: power, preset: preset)
            }
            let model = try await openText(at: root, options: options)
            return try await tune(model, samples: samples, power: power, preset: preset)
        }
    }

    internal static func openEditable(_ root: URL, options: LoadOptions) throws -> EditableModel {
        try require(options.preference == nil, "choose an editable graph route instead of a Core AI unit")
        try require(options.programIndexDigest == nil, "editable graphs cannot load external programs")
        return try EditableModel(
            at: root, trustedDigest: options.digest, budget: options.budget, stateBudget: options.stateBudget)
    }

    internal static func tune(
        _ model: EditableModel, samples: TuningInputs, power: Calibrator.Meter?,
        preset: CalibrationPreset = .defaultForCurrentPlatform
    ) async throws -> Calibration {
        guard case .graph(let sets) = samples else { throw AdaptiveError("expected graph samples") }
        let closed = try await Calibrator.fit(model, sets: sets, preset: preset, power: power, equivalent: model.equivalent)
        return try await OpenStreamCalibration.enrich(closed, model: model, sets: sets, power: power)
    }

    internal static func tune(
        _ family: GraphFamily, samples: TuningInputs,
        store: ProgramStore?, power: Calibrator.Meter?,
        preset: CalibrationPreset = .defaultForCurrentPlatform
    ) async throws -> Calibration {
        guard case .graph(let sets) = samples else { throw AdaptiveError("expected graph samples") }
        let workload = try await FamilyWorkload(
            family, selected: Set(family.identity.routes.map(\.id)),
            required: family.baseline, store: store)
        return try await Calibrator.fit(workload, sets: sets, preset: preset, power: power, excluded: workload.failures) {
            try TensorValues.equivalent($0, $1)
        }
    }

    internal static func tune(
        _ asset: Artifact, samples: TuningInputs,
        store: ProgramStore?, power: Calibrator.Meter?, stateBudget: MemoryBudget? = nil,
        preset: CalibrationPreset = .defaultForCurrentPlatform
    ) async throws -> Calibration {
        guard case .graph(let sets) = samples else { throw AdaptiveError("expected graph samples") }
        let topology = try ProgramTopology(asset)
        let units = topology.identity.hardware.preferences.filter { unit in
            topology.identity.routes.contains { $0.id == unit.rawValue }
        }
        let model = try await CoreWorkload(
            asset, topology: topology, preferences: units, optional: units.subtracting([topology.baseline]),
            store: store, certified: nil, stateBudget: stateBudget)
        return try await Calibrator.fit(model, sets: sets, preset: preset, power: power, excluded: model.loadFailures) {
            try TensorValues.equivalent($0, $1)
        }
    }

    internal static func tune(
        _ package: QwenASR, samples: TuningInputs,
        options: LoadOptions, power: Calibrator.Meter?
    ) async throws -> Calibration {
        guard case .speech(let sets) = samples else { throw AdaptiveError("expected speech samples") }
        let hardware = HardwareProfile.current()
        let units = hardware.preferences
        let (baseline, routes) = SpeechRoute.menu(on: hardware, decoder: options.preference)
        var store = options.programStore
        if options.preference == nil && store == nil { store = try ProgramStore(capacity: 1 + units.count) }
        let runner = try await SpeechRunner(
            package, encoders: units, decoder: baseline.decoder, optional: units.subtracting([.system]),
            store: store, stateBudget: options.stateBudget)
        let model = try SpeechWorkload(runner: runner, candidates: routes, baseline: baseline)
        var excluded = [String: String]()
        for route in routes { excluded[route.id] = runner.encoderFailures[route.encoder] }
        return try await Calibrator.fit(
            model, sets: sets, preset: options.calibrationPreset, power: power, excluded: excluded,
            screen: model.screenEncoders
        ) { $0.tokens == $1.tokens && $0.stopToken == $1.stopToken }
    }

    internal static func tune(
        _ model: TextWorkload, samples: TuningInputs,
        power: Calibrator.Meter?,
        preset: CalibrationPreset = .defaultForCurrentPlatform
    ) async throws -> Calibration {
        guard case .text(let sets) = samples else { throw AdaptiveError("expected text samples") }
        return try await Calibrator.fit(model, sets: sets, preset: preset, power: power, screen: model.screen) {
            $0.tokens == $1.tokens
        }
    }

    internal static func tune(
        _ model: CompactTextWorkload, samples: TuningInputs,
        power: Calibrator.Meter?,
        preset: CalibrationPreset = .defaultForCurrentPlatform
    ) async throws -> Calibration {
        guard case .text(let sets) = samples else { throw AdaptiveError("expected text samples") }
        return try await Calibrator.fit(model, sets: sets, preset: preset, power: power) {
            $0.tokens == $1.tokens
        }
    }

    internal static func openCompactText(at root: URL, options: LoadOptions) throws -> CompactTextWorkload {
        let compact = try CompactDenseDecoder(
            at: root, mode: options.compactWeightMode, metal: try? MetalExecutor(),
            trustedDigest: options.digest, budget: options.budget)
        return try CompactTextWorkload(compact, budget: options.stateBudget)
    }

    /// A model can supply optional prompt specializations in programs/*. Each
    /// directory must bind its asset to this exact tensor inventory. Opening a
    /// directory never loads arbitrary plugins, scripts or model-supplied code.
    internal static func openText(at root: URL, options: LoadOptions) async throws -> TextWorkload {
        let model = try DenseDecoder(at: root, trustedDigest: options.digest, budget: options.budget)
        var programs = [TextProgram]()
        let devices = HardwareProfile.current().preferences
        if FileManager.default.fileExists(atPath: root.appending(path: "programs/index.json").path) {
            let indexURL = try AssetInventory.checkedURL(root, "programs/index.json")
            struct Entry: Decodable {
                let name: String
                let preference: Preference
                let digest: String
            }
            let index = try Data(contentsOf: indexURL)
            if let expected = options.programIndexDigest {
                try require(Evidence.digest(index) == expected, "untrusted text program index")
            } else if options.digest != nil {
                throw AdaptiveError("supply a separate trust digest for the optional text program index")
            }
            let entries = try JSONDecoder().decode([Entry].self, from: index)
            try require(entries.count <= 64, "too many text specializations")
            for item in entries {
                try require(!item.name.contains("/"), "unexpected program directory")
                let directory = try AssetInventory.checkedURL(root, "programs/" + item.name, kind: .directory)
                let meta = try AssetInventory.checkedURL(directory, "program.json")
                let actual = try Evidence.digest(file: meta)
                try require(actual == item.digest, "mismatched text specialization")
                if devices.contains(item.preference) {
                    programs.append(
                        try await TextProgram(at: directory, model: model, preference: item.preference))
                }
            }
        } else if options.programIndexDigest != nil {
            throw AdaptiveError("missing text program index")
        }
        return try TextWorkload(
            model, metal: try? MetalExecutor(), programs: programs, budget: options.stateBudget)
    }
}
