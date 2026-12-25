"""Build and load the optional, in-process Swift helper independently of Adaptive."""
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile


LIBRARY_ENV = "ADAPTIVE_APPLE_ANE_LIBRARY"


def build(directory):
    """Compile the packaged source in a private build directory, then publish atomically."""
    root = Path(directory).resolve()
    root.mkdir(exist_ok=True, parents=True)
    source = Path(__file__).with_suffix(".swift")
    library = root / "libadaptive_apple_ane.dylib"
    with tempfile.TemporaryDirectory(dir=root) as work:
        output = Path(work) / library.name
        subprocess.run(["xcrun", "swiftc", "-parse-as-library", "-O", "-emit-library",
                        "-target", "arm64-apple-macosx27.0", "-module-cache-path",
                        str(root / "swift-modules"), str(source), "-o", str(output)],
                       check=True, timeout=180)
        os.replace(output, library)
    return library


def invalidator():
    """Only load a trusted, explicitly selected helper. CDLL drops the GIL during the call."""
    library = Path(os.environ.get(LIBRARY_ENV, ""))
    if not library.is_absolute() or not library.is_file():
        raise RuntimeError(f"set {LIBRARY_ENV} to the absolute path printed by "
                           "python -m adaptive_apple.ane_cache BUILD_DIRECTORY")
    try:
        delete = ctypes.CDLL(str(library)).adaptive_apple_delete_ane_specialization
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"cannot load ANE cache helper: {exc}") from exc
    delete.argtypes = [ctypes.c_char_p]
    delete.restype = ctypes.c_int32

    def invalidate(model):
        status = delete(os.fsencode(model))
        if status:
            raise RuntimeError(f"ANE cache invalidation failed: {status}")

    return invalidate


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(build(parser.parse_args().directory))
