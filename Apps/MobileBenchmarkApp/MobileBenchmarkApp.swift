#if os(iOS)
import AdaptiveInference
import SwiftUI
import UniformTypeIdentifiers

/// Reference iOS 27 / iPadOS 27 benchmark and hardware calibration harness for
/// iPhone 18 Pro+ (A20 Pro, 12 GB WMCM, GPU Neural Accelerators, Dual 32-core ANE)
/// and M-series iPads.
///
/// Measures on-device Metal 4 MPP TFLOPS, Q4/Q8 GEMV bandwidth, Split-K FlashDecoding,
/// GPU-resident single-CB vs CPU-sync LLM speedup, thermal tier progression,
/// `os_proc_available_memory()` headroom, and 120Hz ProMotion scroll contention,
/// then exports `DeviceBenchmarkReport` JSON and installs calibrated `SiliconPriors`.
@main
struct MobileBenchmarkApp: App {
    init() {
        _ = MobileRuntime.shared.bootstrap()
    }

    var body: some Scene {
        WindowGroup {
            BenchmarkDashboardView()
        }
    }
}

@MainActor
final class BenchmarkViewModel: ObservableObject {
    @Published var capabilities = SiliconCapabilities.current()
    @Published var resources = Resources.current()
    @Published var selectedMode: ModeChoice = .q4
    @Published var selectedKV: KVStoragePrecision = .float16
    @Published var promptTokens = 32
    @Published var decodeSteps = 24
    @Published var modelDirectory: URL?
    @Published var isRunning = false
    @Published var stress120HzScroll = false
    @Published var report: DeviceBenchmarkReport?
    @Published var errorMessage: String?
    @Published var exportJSON: String?
    @Published var priorsInstalled = false

    enum ModeChoice: String, CaseIterable, Identifiable {
        case q4 = "Q4"
        case q8 = "Q8"
        case mappedFP16 = "mmap FP16"

        var id: String { rawValue }
        var weightMode: CompactWeightMode {
            switch self {
            case .q4: return .quantizedQ4()
            case .q8: return .quantizedQ8()
            case .mappedFP16: return .mappedFP16
            }
        }
    }

    func refreshTelemetry() {
        capabilities = SiliconCapabilities.current()
        resources = Resources.current()
    }

    func runBenchmark(persistPriors: Bool) {
        guard !isRunning else { return }
        isRunning = true
        errorMessage = nil
        priorsInstalled = false
        let mode = selectedMode.weightMode
        let kv = selectedKV
        let pTokens = promptTokens
        let steps = decodeSteps
        let modelURL = modelDirectory

        Task.detached(priority: .userInitiated) {
            let scoped = modelURL?.startAccessingSecurityScopedResource() ?? false
            defer { if scoped { modelURL?.stopAccessingSecurityScopedResource() } }
            do {
                let result = try await DeviceBenchmarkRunner.run(options: .init(
                    modelURL: modelURL,
                    weightMode: mode,
                    kvPrecision: kv,
                    promptTokens: pTokens,
                    decodeSteps: steps,
                    compareCPUSync: true,
                    includeSyntheticLLMIfNoModel: true,
                    installCalibratedPriors: true,
                    persistCalibratedPriors: persistPriors))
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let json = String(data: try encoder.encode(result), encoding: .utf8)
                await MainActor.run {
                    self.report = result
                    self.exportJSON = json
                    self.priorsInstalled = true
                    self.refreshTelemetry()
                    self.isRunning = false
                }
            } catch {
                await MainActor.run {
                    self.errorMessage = String(describing: error)
                    self.refreshTelemetry()
                    self.isRunning = false
                }
            }
        }
    }
}

struct BenchmarkDashboardView: View {
    @StateObject private var vm = BenchmarkViewModel()
    @State private var showFolderPicker = false

    var body: some View {
        NavigationStack {
            List {
                Section("Hardware & Live Telemetry") {
                    LabeledContent("Device Class", value: vm.capabilities.deviceClass.rawValue)
                    LabeledContent("Metal 4 / GPU NA", value: "\(vm.capabilities.hasMetal4) / \(vm.capabilities.hasGPUNeuralAccelerators)")
                    LabeledContent("ANE Tier", value: vm.capabilities.aneTier.rawValue)
                    LabeledContent("Thermal Tier", value: "\(ThermalTier(rawThermal: vm.resources.thermal))")
                    LabeledContent("Available RAM", value: ByteCountFormatter.string(
                        fromByteCount: Int64(vm.resources.available), countStyle: .memory))
                    LabeledContent("Low Power Mode", value: vm.resources.lowPower ? "On" : "Off")
                    if let wait = vm.resources.gpuQueueWaitMS {
                        LabeledContent("GPU Queue Wait", value: String(format: "%.2f ms", wait))
                    }
                }

                Section("Benchmark Configuration") {
                    Picker("Weights", selection: $vm.selectedMode) {
                        ForEach(BenchmarkViewModel.ModeChoice.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)

                    Picker("KV Cache", selection: $vm.selectedKV) {
                        Text("FP16").tag(KVStoragePrecision.float16)
                        Text("INT8").tag(KVStoragePrecision.int8)
                    }
                    .pickerStyle(.segmented)

                    Stepper("Prompt Tokens: \(vm.promptTokens)", value: $vm.promptTokens, in: 8...512, step: 8)
                    Stepper("Decode Steps: \(vm.decodeSteps)", value: $vm.decodeSteps, in: 8...128, step: 8)

                    Button {
                        showFolderPicker = true
                    } label: {
                        LabeledContent("Safetensors Folder", value: vm.modelDirectory?.lastPathComponent ?? "Built-in 8L Synthetic")
                    }

                    Toggle("120Hz ProMotion Contention Strip", isOn: $vm.stress120HzScroll)
                }

                if vm.stress120HzScroll {
                    Section("120Hz UI Compositor Load") {
                        TimelineView(.animation) { context in
                            let phase = context.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 2.0) / 2.0
                            Canvas { ctx, size in
                                for i in 0..<24 {
                                    let x = CGFloat((Double(i) / 24.0 + phase).truncatingRemainder(dividingBy: 1.0)) * size.width
                                    let rect = CGRect(x: x, y: 4, width: 12, height: size.height - 8)
                                    ctx.fill(Path(roundedRect: rect, cornerRadius: 4), with: .color(.accentColor.opacity(0.6)))
                                }
                            }
                            .frame(height: 36)
                        }
                    }
                }

                Section {
                    Button {
                        vm.runBenchmark(persistPriors: true)
                    } label: {
                        HStack {
                            if vm.isRunning { ProgressView().padding(.trailing, 8) }
                            Text(vm.isRunning ? "Running On-Device Benchmark…" : "Run Benchmark & Calibrate Priors")
                        }
                        .frame(maxWidth: .infinity)
                    }
                    .disabled(vm.isRunning)
                }

                if let err = vm.errorMessage {
                    Section("Error") {
                        Text(err).foregroundStyle(.red).font(.footnote)
                    }
                }

                if let report = vm.report {
                    Section("Metal 4 & Memory Microbenchmarks") {
                        LabeledContent("MPP FP16 GEMM", value: String(format: "%.2f TFLOPS", report.microbenchmarks.fp16MatmulTFLOPS))
                        LabeledContent("Q4 GEMV Bandwidth", value: String(format: "%.1f GB/s", report.microbenchmarks.q4GemvBandwidthGBs))
                        LabeledContent("Q8 GEMV Bandwidth", value: String(format: "%.1f GB/s", report.microbenchmarks.q8GemvBandwidthGBs))
                        LabeledContent("GPU Dispatch Overhead", value: String(format: "%.3f ms", report.microbenchmarks.gpuDispatchOverheadMS))
                        LabeledContent("Split-K Attention (512)", value: String(format: "%.3f ms", report.microbenchmarks.splitKAttention512MS))
                    }

                    if let m = report.modelMetrics {
                        Section("LLM Pipeline (\(m.source))") {
                            LabeledContent("Load Time", value: String(format: "%.1f ms", m.loadMS))
                            LabeledContent("Resident / Mapped", value: "\(m.residentWeightBytes / (1 << 20)) MB / \(m.mappedWeightBytes / (1 << 20)) MB")
                            LabeledContent("GPU-Resident Prefill", value: String(format: "%.1f ms", m.gpuResidentPrefillMS))
                            LabeledContent("GPU-Resident Decode", value: String(format: "%.1f tok/s", m.gpuResidentDecodeTokPerSec))
                            LabeledContent("Command Buffers", value: "\(m.gpuResidentCommandBuffers)")
                            if let speedup = m.gpuResidentSpeedup {
                                LabeledContent("vs CPU-Sync Speedup", value: String(format: "%.2fx", speedup))
                            }
                            if let match = m.exactTokenMatch {
                                LabeledContent("Token Parity", value: match ? "Exact" : "Diverged")
                            }
                        }
                    }

                    Section("Calibrated SiliconPriors") {
                        LabeledContent("Profile", value: report.calibratedPriors.label)
                        LabeledContent("Installed", value: vm.priorsInstalled ? "Persisted to Application Support" : "In-Memory")
                        if let json = vm.exportJSON {
                            ShareLink(item: json, preview: SharePreview("Adaptive Benchmark Report")) {
                                Label("Export JSON Report", systemImage: "square.and.arrow.up")
                            }
                        }
                    }
                }
            }
            .navigationTitle("Adaptive iOS Benchmark")
            .toolbar {
                Button("Refresh") { vm.refreshTelemetry() }
            }
            .fileImporter(
                isPresented: $showFolderPicker,
                allowedContentTypes: [.folder],
                allowsMultipleSelection: false
            ) { result in
                if case .success(let urls) = result, let first = urls.first {
                    vm.modelDirectory = first
                }
            }
        }
    }
}
#endif
