// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Adaptive",
    platforms: [.macOS("27.0"), .iOS("27.0")],
    products: [
        .library(name: "AdaptiveInference", targets: ["AdaptiveInference"]),
        .executable(name: "adaptive-inference", targets: ["AdaptiveCLI"]),
    ],
    targets: [
        .target(
            name: "AdaptiveInference",
            cSettings: [.define("ACCELERATE_NEW_LAPACK")]
        ),
        .executableTarget(name: "AdaptiveCLI", dependencies: ["AdaptiveInference"]),
        .executableTarget(name: "MoEBench", dependencies: ["AdaptiveInference"], path: "Sources/MoEBench"),
        .executableTarget(name: "SpeechLab", dependencies: ["AdaptiveInference"], path: "experiments/Measurement"),
        .executableTarget(name: "SequenceLab", dependencies: ["AdaptiveInference"], path: "experiments/Sequence"),
        .testTarget(name: "AdaptiveInferenceTests", dependencies: ["AdaptiveInference"]),
    ]
)
