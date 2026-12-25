"""Build the standalone Swift library, then optionally the Python host."""
import argparse
import os
from pathlib import Path
import subprocess
import sysconfig


def build(directory, native_only=False):
    src = Path(__file__).resolve().with_name("csrc")
    out = Path(directory).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lib = out / "libadaptive_coreai.dylib"
    subprocess.run([
        os.environ.get("SWIFTC", "swiftc"), "-swift-version", "6", "-parse-as-library", "-O",
        "-target", "arm64-apple-macos27.0", "-module-name", "AdaptiveCoreAI", "-emit-library",
        "-emit-clang-header-path", out / "adaptive_coreai.h",
        "-Xlinker", "-install_name", "-Xlinker", "@rpath/" + lib.name,
        *sorted(src.glob("*.swift")), "-o", lib,
    ], check=True)
    if native_only:
        return lib

    import pybind11
    extension = out / ("_adaptive_apple_coreai" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run([
        os.environ.get("CXX", "clang++"), "-std=c++20", "-O2", "-Wall", "-Wextra",
        "-fvisibility=hidden", "-fPIC", "-mmacosx-version-min=27.0",
        "-I", out, "-I", sysconfig.get_path("include"), "-I", pybind11.get_include(),
        "-bundle", "-Wl,-undefined,dynamic_lookup", "-Wl,-rpath,@loader_path", src / "coreai.cpp",
        "-L", out, "-ladaptive_coreai", "-o", extension,
    ], check=True)
    return extension


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    print(build(args.directory, args.native_only))
