#!/bin/sh
# A private run directory keeps all generated assets and caches out of the repo.
set -eu
CDPATH= cd -P "$(dirname "$0")"
parent=${D:-"$PWD/build"}
mkdir -p "$parent"
parent=$(CDPATH= cd -P "$parent" && pwd -P)
D=$(mktemp -d "$parent/run.XXXXXXXX")
export D
echo "Run directory: $D"
mkdir -p "$D/build" "$D/tmp" "$D/home/Library/Caches"
export UV_CACHE_DIR="$D/uv-cache" TMPDIR="$D/tmp" CLANG_MODULE_CACHE_PATH="$D/modules"
export SWIFT_MODULECACHE_PATH="$D/swift-modules"
export UV_PYTHON_INSTALL_DIR="$D/python" PYTHONDONTWRITEBYTECODE=1
if [ -n "${ADAPTIVE_COREAI_VENV:-}" ]; then
    export PATH="$ADAPTIVE_COREAI_VENV/bin:$PATH"
    python -c 'from importlib.metadata import version; assert version("coreai-core") == "1.0.0"'
else
    uv venv --python 3.12 "$D/venv"
    . "$D/venv/bin/activate"
    uv pip install coreai-core==1.0.0 numpy==2.5.5 pybind11==3.1.0 ml_dtypes==0.6.0 pytest==9.2.0 safetensors==0.7.0
fi
export PYTHONPATH="$PWD:$D/build" COREAI_JIT_CACHE_DIR="$D/cache"
export XDG_CACHE_HOME="$D/home/Library/Caches"
export HOME="$D/home" CFFIXED_USER_HOME="$D/home" USE_OS_COREAI=1
unset USE_LOCAL_COREAI
check_only=0
invalidate=0
for flag in "$@"; do
    case "$flag" in
        --check-only) check_only=1 ;;
        --invalidate-ane-cache) invalidate=1 ;;
    esac
done
if [ "$invalidate" = 1 ]; then
    ADAPTIVE_APPLE_ANE_LIBRARY=$(python -m adaptive_apple.ane_cache "$D/build")
    export ADAPTIVE_APPLE_ANE_LIBRARY
fi
python - <<'CHECKS'
import os
import subprocess
import sys
from adaptive_apple.benchmarks.power import exclusive
with exclusive():
    subprocess.run([sys.executable, "-m", "adaptive_apple.coreai.build",
                    os.path.join(os.environ["D"], "build")], check=True)
    subprocess.run([sys.executable, "-m", "adaptive_apple.benchmarks.basic"], check=True)
    # The workload tests take this lock themselves.
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "--ignore=tests/apple/test_workloads.py", "--ignore=tests/apple/test_recovery_device.py", "tests/apple"],
                   check=True)
CHECKS
ADAPTIVE_COREAI_TEST_INVALIDATE="$invalidate" ADAPTIVE_COREAI_TEST_DEVICE=1 \
    python -m pytest -q -p no:cacheprovider tests/apple/test_workloads.py tests/apple/test_recovery_device.py
if [ "$check_only" = 1 ]; then
    exit 0
fi
out="$D/build/results"
python -m adaptive_apple.benchmarks.lifecycle "$out"
python -m adaptive_apple.benchmarks.layouts "$out" 32
python -m adaptive_apple.benchmarks.benchmark all --out "$out" "$@"
python -m adaptive_apple.benchmarks.report "$out"

for flag in "$@"; do
    if [ "$flag" = "--ablate" ]; then
        # Profiling and the backing comparison require the SDK storage API.
        COREAI_JIT_EXECUTOR=python python -m adaptive_apple.benchmarks.probes "$out/probes.json"
        python -m adaptive_apple.benchmarks.boundaries --out "$out"
        COREAI_JIT_EXECUTOR=python python -m adaptive_apple.benchmarks.boundaries --out "$out" --backings
        python -m adaptive_apple.benchmarks.audit "$out"
        break
    fi
done
