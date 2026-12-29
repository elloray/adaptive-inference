#if os(iOS)
import AdaptiveInference
import SwiftUI
import UniformTypeIdentifiers

/// Reference iOS 27 / iPadOS 27 streaming chat + hardware calibration app for
/// iPhone 18 Pro+ (A20 Pro, 12 GB WMCM, GPU Neural Accelerators, Dual 32-core ANE)
/// and M-series iPads.
@main
struct MobileBenchmarkApp: App {
    init() {
        _ = MobileRuntime.shared.bootstrap()
    }

    var body: some Scene {
        WindowGroup {
            TabView {
                ChatTabView()
                    .tabItem {
                        Label("Live Chat", systemImage: "bubble.left.and.bubble.right.fill")
                    }
                BenchmarkDashboardView()
                    .tabItem {
                        Label("Benchmark", systemImage: "gauge.with.dots.needle.67percent")
                    }
            }
        }
    }
}

// MARK: - Live Streaming Chat Tab

@MainActor
final class ChatViewModel: ObservableObject {
    struct Bubble: Identifiable {
        let id = UUID()
        let isUser: Bool
        var text: String
    }

    enum SamplingPreset: String, CaseIterable, Identifiable {
        case greedy = "Greedy"
        case balanced = "Balanced"
        case creative = "Creative"

        var id: String { rawValue }
        var config: SamplingConfig {
            switch self {
            case .greedy: return .greedy
            case .balanced: return .balanced
            case .creative: return .creative
            }
        }
    }

    @Published var bubbles = [Bubble]()
    @Published var draftInput = ""
    @Published var modelDirectory: URL?
    @Published var modelLabel = "Not Loaded"
    @Published var samplingPreset: SamplingPreset = .balanced
    @Published var isLoadingModel = false
    @Published var isGenerating = false
    @Published var liveTPS: Double = 0
    @Published var lastTTFTMS: Double = 0
    @Published var cachedPrefixTokens = 0
    @Published var loadMS: Double = 0
    @Published var loadedFromCache = false
    @Published var errorMessage: String?

    private var chatSession: ChatSession?
    private var syntheticDir: URL?
    private var activeTask: Task<Void, Never>?

    func loadModel(at directory: URL?) {
        guard !isLoadingModel else { return }
        activeTask?.cancel()
        isLoadingModel = true
        errorMessage = nil
        let targetURL = directory

        Task.detached(priority: .userInitiated) {
            let scoped = targetURL?.startAccessingSecurityScopedResource() ?? false
            defer { if scoped { targetURL?.stopAccessingSecurityScopedResource() } }
            do {
                let resolvedURL: URL
                let label: String
                let tempSynth: URL?
                if let targetURL {
                    resolvedURL = targetURL
                    label = targetURL.lastPathComponent
                    tempSynth = nil
                } else {
                    let dir = FileManager.default.temporaryDirectory.appending(
                        path: "adaptive-ios-chat-synth", directoryHint: .isDirectory)
                    if !FileManager.default.fileExists(atPath: dir.appending(path: "model.safetensors").path) {
                        try DeviceBenchmarkRunner.writeSyntheticBenchmarkModel(to: dir)
                    }
                    resolvedURL = dir
                    label = "Built-in 8L Q4 Demo"
                    tempSynth = dir
                }
                let t0 = ContinuousClock.now
                let decoder = try CompactDenseDecoder(at: resolvedURL, mode: .quantizedQ4())
                let elapsed = Self.elapsedMS(since: t0)
                let session = try decoder.chat(kvPrecision: .float16)
                await MainActor.run {
                    self.chatSession = session
                    self.syntheticDir = tempSynth
                    self.modelDirectory = targetURL
                    self.modelLabel = label
                    self.loadMS = elapsed
                    self.loadedFromCache = decoder.loadedFromWeightCache
                    self.bubbles.removeAll()
                    self.cachedPrefixTokens = 0
                    self.liveTPS = 0
                    self.lastTTFTMS = 0
                    self.isLoadingModel = false
                }
            } catch {
                await MainActor.run {
                    self.errorMessage = String(describing: error)
                    self.isLoadingModel = false
                }
            }
        }
    }

    private nonisolated static func elapsedMS(since start: ContinuousClock.Instant) -> Double {
        let d = ContinuousClock.now - start
        return Double(d.components.seconds) * 1000.0 + Double(d.components.attoseconds) / 1e15
    }

    func send() {
        let text = draftInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !isGenerating, let session = chatSession else { return }
        draftInput = ""
        errorMessage = nil
        isGenerating = true
        bubbles.append(Bubble(isUser: true, text: text))
        let assistantID = UUID()
        bubbles.append(Bubble(isUser: false, text: ""))
        let bubbleIdx = bubbles.count - 1
        let sampling = samplingPreset.config

        activeTask = Task {
            do {
                for try await event in session.stream(text, maxTokens: 128, sampling: sampling) {
                    if event.step == 0 { lastTTFTMS = event.elapsedMS }
                    if event.tokensPerSecond > 0 { liveTPS = event.tokensPerSecond }
                    if !event.text.isEmpty && bubbleIdx < bubbles.count {
                        bubbles[bubbleIdx].text += event.text
                    }
                }
                if let stats = await session.lastTurnStats {
                    lastTTFTMS = stats.prefillMS
                    liveTPS = stats.decodeTokensPerSecond
                    cachedPrefixTokens = stats.cachedPrefixTokens
                }
            } catch is CancellationError {
                // User cancelled mid-turn; ChatSession rolled back partial KV cleanly.
            } catch {
                errorMessage = String(describing: error)
            }
            _ = assistantID
            isGenerating = false
        }
    }

    func stopGenerating() {
        activeTask?.cancel()
    }

    func undoLastTurn() {
        guard !isGenerating, let session = chatSession else { return }
        Task {
            do {
                if try await session.undoLastTurn() {
                    if bubbles.count >= 2 { bubbles.removeLast(2) }
                    cachedPrefixTokens = await session.kvPosition()
                }
            } catch {
                errorMessage = String(describing: error)
            }
        }
    }

    func resetChat() {
        activeTask?.cancel()
        guard let session = chatSession else { return }
        Task {
            await session.reset()
            bubbles.removeAll()
            cachedPrefixTokens = 0
            liveTPS = 0
            lastTTFTMS = 0
        }
    }
}

struct ChatTabView: View {
    @StateObject private var vm = ChatViewModel()
    @State private var showFolderPicker = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                // Live telemetry strip
                HStack(spacing: 12) {
                    Label(vm.modelLabel, systemImage: vm.loadedFromCache ? "bolt.fill" : "cpu")
                        .font(.caption.bold())
                        .lineLimit(1)
                    Spacer()
                    if vm.lastTTFTMS > 0 {
                        Text(String(format: "TTFT %.1fms", vm.lastTTFTMS))
                            .font(.caption2.monospacedDigit())
                    }
                    if vm.liveTPS > 0 {
                        Text(String(format: "%.0f tok/s", vm.liveTPS))
                            .font(.caption2.bold().monospacedDigit())
                            .foregroundStyle(.green)
                    }
                    if vm.cachedPrefixTokens > 0 {
                        Text("KV:\(vm.cachedPrefixTokens)")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal)
                .padding(.vertical, 8)
                .background(.ultraThinMaterial)

                Picker("Sampling", selection: $vm.samplingPreset) {
                    ForEach(ChatViewModel.SamplingPreset.allCases) { p in
                        Text(p.rawValue).tag(p)
                    }
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
                .padding(.vertical, 6)

                if let err = vm.errorMessage {
                    Text(err).font(.caption).foregroundStyle(.red).padding(.horizontal)
                }

                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 10) {
                            if vm.bubbles.isEmpty {
                                ContentUnavailableView(
                                    vm.modelLabel == "Not Loaded" ? "Load a Model to Start" : "Persistent GPU KV Ready",
                                    systemImage: "sparkles",
                                    description: Text(
                                        vm.modelLabel == "Not Loaded"
                                            ? "Tap Load Demo or pick a local Safetensors folder."
                                            : String(format: "Loaded in %.1f ms%@ • Turn 2+ reuses KV with zero re-prefill.",
                                                     vm.loadMS, vm.loadedFromCache ? " (.aqpack mmap)" : "")
                                    )
                                )
                                .padding(.top, 40)
                            }
                            ForEach(vm.bubbles) { bubble in
                                HStack {
                                    if bubble.isUser { Spacer(minLength: 40) }
                                    Text(bubble.text.isEmpty ? "…" : bubble.text)
                                        .padding(10)
                                        .background(bubble.isUser ? Color.accentColor : Color.secondary.opacity(0.15))
                                        .foregroundStyle(bubble.isUser ? .white : .primary)
                                        .clipShape(RoundedRectangle(cornerRadius: 14))
                                    if !bubble.isUser { Spacer(minLength: 40) }
                                }
                                .id(bubble.id)
                            }
                        }
                        .padding()
                    }
                    .onChange(of: vm.bubbles.last?.text) { _, _ in
                        if let last = vm.bubbles.last {
                            proxy.scrollTo(last.id, anchor: .bottom)
                        }
                    }
                }

                HStack(spacing: 8) {
                    TextField("Message (e.g. t1 t2 t3 for demo)…", text: $vm.draftInput)
                        .textFieldStyle(.roundedBorder)
                        .disabled(vm.modelLabel == "Not Loaded" || vm.isGenerating)
                        .onSubmit { vm.send() }

                    if vm.isGenerating {
                        Button(role: .destructive) { vm.stopGenerating() } label: {
                            Image(systemName: "stop.circle.fill").font(.title2)
                        }
                    } else {
                        Button { vm.send() } label: {
                            Image(systemName: "arrow.up.circle.fill").font(.title2)
                        }
                        .disabled(vm.modelLabel == "Not Loaded" || vm.draftInput.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                }
                .padding()
                .background(.bar)
            }
            .navigationTitle("On-Device Chat")
            .toolbar {
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Menu {
                        Button("Load Built-in 8L Q4 Demo") { vm.loadModel(at: nil) }
                        Button("Open Safetensors Folder…") { showFolderPicker = true }
                        Divider()
                        Button("Undo Last Turn (O(1) KV Rollback)") { vm.undoLastTurn() }
                            .disabled(vm.bubbles.count < 2 || vm.isGenerating)
                        Button("Reset Conversation", role: .destructive) { vm.resetChat() }
                            .disabled(vm.isGenerating)
                    } label: {
                        if vm.isLoadingModel {
                            ProgressView()
                        } else {
                            Image(systemName: "ellipsis.circle")
                        }
                    }
                }
            }
            .fileImporter(
                isPresented: $showFolderPicker,
                allowedContentTypes: [.folder],
                allowsMultipleSelection: false
            ) { result in
                if case .success(let urls) = result, let first = urls.first {
                    vm.loadModel(at: first)
                }
            }
            .task {
                if vm.modelLabel == "Not Loaded" {
                    vm.loadModel(at: nil)
                }
            }
        }
    }
}

// MARK: - Hardware Benchmark & Calibration Tab

@MainActor
final class BenchmarkViewModel: ObservableObject {
    @Published var capabilities = SiliconCapabilities.current()
    @Published var resources = Resources.current()
    @Published var selectedMode: ModeChoice = .q4
    @Published var selectedKV: KVStoragePrecision = .float16
    @Published var promptTokens = 256
    @Published var decodeSteps = 32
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
                    Section("Metal 4 & Quantized Kernel Microbenchmarks") {
                        LabeledContent("MPP FP16 GEMM (64x64)", value: String(format: "%.2f TFLOPS", report.microbenchmarks.fp16MatmulTFLOPS))
                        LabeledContent("W4A16 Prefill GEMM", value: String(format: "%.2f TFLOPS", report.microbenchmarks.w4a16PrefillTFLOPS))
                        LabeledContent("W8A16 Prefill GEMM", value: String(format: "%.2f TFLOPS", report.microbenchmarks.w8a16PrefillTFLOPS))
                        LabeledContent("Q4 NR=2 Bandwidth", value: String(format: "%.1f GB/s", report.microbenchmarks.q4GemvBandwidthGBs))
                        LabeledContent("Q8 NR=2 Bandwidth", value: String(format: "%.1f GB/s", report.microbenchmarks.q8GemvBandwidthGBs))
                        LabeledContent("GPU Dispatch Overhead", value: String(format: "%.3f ms", report.microbenchmarks.gpuDispatchOverheadMS))
                        LabeledContent("Split-K Attention (512)", value: String(format: "%.3f ms", report.microbenchmarks.splitKAttention512MS))
                    }

                    if let m = report.modelMetrics {
                        Section("LLM Pipeline (\(m.source))") {
                            LabeledContent("Cold Load Time", value: String(format: "%.1f ms", m.loadMS))
                            if let cached = m.cachedLoadMS, let speedup = m.weightCacheLoadSpeedup {
                                LabeledContent(".aqpack mmap Reload", value: String(format: "%.2f ms (%.1fx)", cached, speedup))
                            }
                            LabeledContent("Resident / Mapped", value: "\(m.residentWeightBytes / (1 << 20)) MB / \(m.mappedWeightBytes / (1 << 20)) MB")
                            LabeledContent("GPU-Resident Prefill", value: String(format: "%.2f ms", m.gpuResidentPrefillMS))
                            LabeledContent("GPU-Resident Decode (1-CB/tok)", value: String(format: "%.1f tok/s", m.gpuResidentDecodeTokPerSec))
                            if let auto = m.autonomousDecodeTokPerSec, let cbs = m.autonomousCommandBuffers {
                                LabeledContent("Autonomous Decode (\(cbs) CBs)", value: String(format: "%.1f tok/s", auto))
                            }
                            if let spec = m.speculativeLookupTokPerSec, let tps = m.speculativeTokensPerStep {
                                LabeledContent("Suffix Speculative", value: String(format: "%.1f tok/s (%.2fx/step)", spec, tps))
                            }
                            if let b16 = m.batchedDecodeB16TokPerSec {
                                LabeledContent("Batched Decode (B=16)", value: String(format: "%.1f tok/s", b16))
                            }
                            LabeledContent("Step Command Buffers", value: "\(m.gpuResidentCommandBuffers)")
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
