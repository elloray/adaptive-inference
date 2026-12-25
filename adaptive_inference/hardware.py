"""Small capability records, with a separate lifetime for live resource readings."""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import plistlib
import re
import statistics
import subprocess
import sys
import tempfile
import time

UNKNOWN = "unknown"
LOCK = Path("/tmp/ane-optimization-benchmark.lock")
SOURCE = Path(__file__).parent

# Only portable capabilities may enter profiles, their fingerprints and the on-disk cache.
METAL_CAPABILITIES = frozenset({
    "available", "name", "architecture", "metal3", "unified_memory",
    "max_threads_x", "max_buffer_bytes", "recommended_working_set_bytes",
})


@contextmanager
def exclusive():
    """Share the device benchmark lock across projects. Never replace or truncate the inode."""
    import fcntl
    with LOCK.open("a") as handle:
        print(f"Waiting for {LOCK}", file=sys.stderr, flush=True)
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def publish(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(data, tmp, indent=2, sort_keys=True, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def command(*args):
    try:
        value = subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
        return value or UNKNOWN
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN


def package(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "missing"


def framework(name):
    path = Path("/System/Library/Frameworks") / (name + ".framework") / "Resources/Info.plist"
    try:
        return plistlib.loads(path.read_bytes()).get("CFBundleVersion", UNKNOWN)
    except (OSError, ValueError, plistlib.InvalidFileException):
        return UNKNOWN


def resources():
    live = dict(sampled_at=datetime.now(timezone.utc).isoformat(),
                available_bytes_estimate=UNKNOWN, system_free_percent=UNKNOWN, pressure=UNKNOWN,
                temperature_c=UNKNOWN, power_w=UNKNOWN, thermal_state=UNKNOWN)
    try:
        import psutil
        live["available_bytes_estimate"] = psutil.virtual_memory().available
    except (ImportError, OSError, RuntimeError):
        pass
    if hasattr(os, "getloadavg"):
        live["load_average"] = list(os.getloadavg())
    if sys.platform == "darwin":
        value = command("memory_pressure", "-Q")
        match = re.search(r"System-wide memory free percentage: (\d+)%", value)
        if match:
            live["system_free_percent"] = int(match[1])
    return live


def build_helper(root):
    binary = root / "probe"
    subprocess.run(["xcrun", "clang", "-O2", "-fobjc-arc", "-DACCELERATE_NEW_LAPACK",
                    str(SOURCE / "apple.m"), "-framework", "Foundation", "-framework", "Metal",
                    "-framework", "CoreML", "-framework", "Accelerate", "-o", str(binary)],
                   check=True, capture_output=True, timeout=45)
    return binary


def diagnostic(exc):
    if isinstance(exc, subprocess.CalledProcessError):
        return f"exit {exc.returncode}: {exc.stderr.decode(errors='replace')[-700:]}"
    return str(exc)[-700:]


def worker(args, **options):
    try:
        run = subprocess.run(args, timeout=90, capture_output=True, check=True, **options)
        result = json.loads(run.stdout)
        if not isinstance(result, dict):
            raise ValueError("invalid worker output")
        return result
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"error": diagnostic(exc)}


class DeviceRegistry:
    def probe(self, root):
        live = resources()
        identity = dict(schema=1, system=platform.system(), os=platform.release(),
                        kernel=platform.version(), arch=platform.machine(), python=platform.python_version(),
                        cpu={"logical": os.cpu_count() or UNKNOWN}, driver=UNKNOWN,
                        metal={"available": UNKNOWN}, ane={"coreml_available": UNKNOWN},
                        packages={n: package(n) for n in ("coreai-core", "mlx", "mlx-lm", "numpy",
                                                         "torch", "transformers", "psutil")},
                        thread_limit=os.getenv("VECLIB_MAXIMUM_THREADS", "default"),
                        probes={src: hashlib.sha256((SOURCE / src).read_bytes()).hexdigest()
                                for src in ("hardware.py", "apple.m", "coreai_probe.py")})
        self.helper = None
        if sys.platform == "darwin":
            identity.update(os=platform.mac_ver()[0], build=command("sw_vers", "-buildVersion"),
                            sdk=command("xcrun", "--show-sdk-version"),
                            clang=command("xcrun", "clang", "--version").splitlines()[0],
                            swift=command("xcrun", "swift", "--version").splitlines()[0],
                            frameworks={k: framework(k) for k in ("Accelerate", "Metal", "CoreML", "CoreAI")})
            for key in ("machdep.cpu.brand_string", "hw.physicalcpu", "hw.optional.neon",
                        "hw.optional.arm.FEAT_DotProd", "hw.optional.arm.FEAT_BF16",
                        "hw.optional.arm.FEAT_FP16", "hw.optional.arm.FEAT_I8MM"):
                value = command("sysctl", "-n", key)
                identity["cpu"][key] = int(value) if value.isdigit() else value
            try:
                self.helper = build_helper(root)
                native = worker([self.helper, "inventory", "0"])
                live["thermal_state"] = native.pop("thermal_state", UNKNOWN)
                identity.update(native)
            except (OSError, subprocess.SubprocessError) as exc:
                identity["error"] = diagnostic(exc)
        return identity, live

    def benchmark(self, root, rounds, identity):
        rows = {"host_copy": measure_copy(rounds)}
        if self.helper:
            for task in ("cpu", "metal16", "metal32"):
                rows[task] = worker([self.helper, task, str(rounds)])
        if sys.platform == "darwin" and identity["packages"]["coreai-core"] != "missing":
            home = root / "home"
            (home / "Library/Caches").mkdir(parents=True)
            env = dict(os.environ, HOME=str(home), CFFIXED_USER_HOME=str(home), USE_OS_COREAI="1")
            env.pop("USE_LOCAL_COREAI", None)
            rows["coreai"] = worker([sys.executable, "-B", SOURCE / "coreai_probe.py",
                                     "smoke", root, str(rounds)], env=env)
        else:
            rows["coreai"] = {"unavailable": "requires macOS and coreai-core in this interpreter"}
        for row in rows.values():
            if "ns" in row:
                times = row["ns"]
                if len(times) != rounds + 1 or not row.get("exact") or not all(
                        math.isfinite(t) and t > 0 for t in times):
                    raise ValueError("invalid benchmark result")
                ns = statistics.median(times[1:])
                row["warm_median_ns"] = ns
                if "flops" in row:
                    row["effective_gflop_s"] = row["flops"] / ns
                if "payload_bytes" in row:
                    row["payload_gb_s"] = row["payload_bytes"] / ns
        return rows


def measure_copy(rounds):
    # Fixed workload, two small buffers. This is payload bandwidth, not DRAM peak.
    src = bytes(range(256)) * 32768
    dst = memoryview(bytearray(len(src)))
    samples = []
    for _ in range(rounds + 1):
        start = time.perf_counter_ns()
        dst[:] = src
        samples.append(time.perf_counter_ns() - start)
    return dict(op="copy", requested="cpu", planned="host", actual="cpu",
                payload_bytes=len(src), ns=samples, exact=dst.obj == src)


class HardwareProfiler:
    def __init__(self, cache_dir=None):
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        self.cache_dir = Path(cache_dir or root / "adaptive-inference")
        self.registry = DeviceRegistry()

    def profile(self, *, benchmark=False, rounds=9, refresh=False):
        if type(rounds) is not int or not 3 <= rounds <= 1000:
            raise ValueError("rounds must be between 3 and 1000")
        with tempfile.TemporaryDirectory(prefix="adaptive-profile-") as work, (
                exclusive() if benchmark else nullcontext()):
            root = Path(work)
            identity, live = self.registry.probe(root)
            metal = identity.get("metal")
            if isinstance(metal, dict):
                identity = {**identity, "metal": {k: v for k, v in metal.items() if k in METAL_CAPABILITIES}}
            key = digest(identity)
            mode = rounds if benchmark else 0
            path = self.cache_dir / f"profile-{mode}.json"
            record = None
            if not refresh and "error" not in identity:
                try:
                    stored = json.loads(path.read_text())
                    body = stored["body"]
                    if (stored["checksum"] == digest(body) and body["identity"] == identity and
                            body["rounds"] == mode and isinstance(body["measurements"], dict)):
                        record = body
                except (KeyError, OSError, TypeError, ValueError):
                    pass
            origin = "disk" if record else "fresh"
            if record is None:
                rows = self.registry.benchmark(root, rounds, identity) if benchmark else {}
                record = dict(identity=identity, rounds=mode, measurements=rows,
                              created_at=datetime.now(timezone.utc).isoformat())
                if "error" in identity or any("error" in row for row in rows.values()):
                    origin = "uncached_failure"
                else:
                    try:
                        publish(path, dict(checksum=digest(record), body=record))
                    except OSError as exc:
                        origin = f"uncached: {exc}"
            return dict(**record, fingerprint=key, cache=origin, live=live)
