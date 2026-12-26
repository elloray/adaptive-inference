"""Measurement host. This optional experiment is never imported by a Swift product."""

import ctypes
import fcntl
import itertools
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import psutil

LOCK = "/tmp/ane-optimization-benchmark.lock"
CHANNELS = ("chip", "cpu", "gpu", "ane")


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def store(path, item):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(item, allow_nan=False, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def pressure():
    value = ctypes.c_int()
    length = ctypes.c_size_t(ctypes.sizeof(value))
    status = ctypes.CDLL(None).sysctlbyname(
        b"kern.memorystatus_vm_pressure_level",
        ctypes.byref(value),
        ctypes.byref(length),
        None,
        0,
    )
    return value.value if not status else -1


def environment():
    def command(*args):
        return subprocess.check_output(args, text=True).strip()

    return {
        "chip": command("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory": psutil.virtual_memory().total,
        "arch": platform.machine(),
        "system": command("sw_vers", "-productVersion"),
        "build": command("sw_vers", "-buildVersion"),
        "swift": command("swift", "--version"),
        "sdk": command("xcrun", "--show-sdk-build-version"),
        "macmon": command("macmon", "--version"),
        "intervalMS": 100,
        "idleSubtracted": False,
        "requestedLock": LOCK,
        "clock": "UTC",
        "warmTrimMS": 300,
        "tailTrimMS": 100,
        "minimumSamples": 10,
        "started": time.time(),
        "load": os.getloadavg(),
    }


def stop(proc):
    if proc.poll() is None:
        # swift test starts a separate testing helper. Finish any children
        # of this invocation before releasing the hardware lock on an abort.
        try:
            children = psutil.Process(proc.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
        if children:
            _, left = psutil.wait_procs(children, timeout=4)
            for child in left:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(left, timeout=4)
    proc.wait()


@contextmanager
def exclusive():
    with open(LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def meter(directory, name):
    with (
        (directory / (name + ".jsonl")).open("xb") as out,
        (directory / (name + ".stderr")).open("xb") as err,
    ):
        proc = subprocess.Popen(["macmon", "pipe", "-i", "100"], stdout=out, stderr=err)
        try:
            time.sleep(0.65)
            if proc.poll() is not None:
                raise RuntimeError("macmon unavailable")
            yield
        finally:
            time.sleep(0.45)
            stop(proc)


def system_reserve(directory, max_swap=1200):
    """Retain the default floor unless the entire workspace is on separate storage."""
    if os.getenv("ADAPTIVE_BENCH_EXTERNAL_CACHE") != "1":
        return 15
    keys = (
        "HOME",
        "CFFIXED_USER_HOME",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "COREAI_JIT_CACHE_DIR",
    )
    if any(not os.getenv(k) for k in keys):
        return 15
    try:
        boot = {Path(p).stat().st_dev for p in ("/", "/private/var", "/Users")}
        folders = [Path(directory), Path.cwd(), *(Path(os.environ[k]) for k in keys)]
        for p in folders:
            if (
                not p.is_absolute()
                or (p if p.exists() else p.parent).stat().st_dev in boot
            ):
                return 15
    except OSError:
        return 15
    # Retain 8 GiB for the OS plus a whole trial's rounded-up swap budget.
    return 8 + math.ceil(max_swap / 1024)


class ResourceLimit(RuntimeError):
    """The host stopped its own worker, distinct from a failing program."""


def run_guarded(
    directory,
    name,
    command,
    seconds=5400,
    *,
    max_swap=4200,
    max_rss=7550,
    env=None,
    capture=False,
):
    """Run while holding exclusive(). Bound the child only, keep a reason for every stop."""
    reserve = system_reserve(directory, max_swap)
    path = directory / (name + "-guard.json")
    if path.exists():
        raise FileExistsError(path)
    samples = []
    reason = None
    used = psutil.swap_memory().used
    start = time.monotonic()
    # Only small private CLI responses use in-memory capture. Long benchmark
    # workers emit diagnostics to disk and never print decoded transcripts.
    output = None
    with (directory / (name + ".log")).open("xb") as log:
        proc = subprocess.Popen(
            command, stdout=subprocess.PIPE if capture else log, stderr=log, env=env
        )
        try:
            local = psutil.Process(proc.pid)
            while proc.poll() is None:
                try:
                    rss = local.memory_info().rss
                except psutil.NoSuchProcess:
                    break
                dt = time.monotonic() - start
                swap = psutil.swap_memory().used
                free = psutil.virtual_memory().available
                level = pressure()
                samples.append([round(dt, 3), rss, swap - used, free, level])
                # Single warning samples are transient on this host. A critical
                # level, low headroom or sustained warning still aborts the child.
                if level not in (1, 2):
                    reason = "OS pressure critical or unavailable"
                elif len(samples) >= 20 and all(row[4] != 1 for row in samples[-20:]):
                    reason = "sustained OS pressure"
                elif free < (1950 << 20):
                    reason = "low memory estimate"
                elif rss > (max_rss << 20):
                    reason = "child resident limit"
                elif swap - used > (max_swap << 20) or swap > (8200 << 20):
                    reason = "swap limit"
                elif shutil.disk_usage("/").free < (reserve << 30) or shutil.disk_usage(
                    directory
                ).free < (2 << 30):
                    reason = "free space limit"
                elif dt > seconds:
                    reason = "timeout"
                if reason:
                    break
                if capture:
                    try:
                        output, _ = proc.communicate(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
                else:
                    time.sleep(0.25)
            if capture and not reason and output is None:
                output, _ = proc.communicate(timeout=4)
        finally:
            stop(proc)
            store(
                path,
                {
                    "rc": proc.returncode,
                    "minimumSystemGiB": reserve,
                    "samples": samples,
                    "reason": reason,
                    "fields": ["seconds", "rss", "swapGrowth", "available", "pressure"],
                },
            )
    if reason in {
        "OS pressure critical or unavailable",
        "sustained OS pressure",
        "low memory estimate",
        "swap limit",
        "free space limit",
    }:
        raise ResourceLimit(reason)
    if proc.returncode or reason:
        raise RuntimeError(f"{name} exited {proc.returncode}, {reason or 'see log'}")
    return output


class Meter:
    def __init__(self, path):
        self.times = []
        self.rows = []
        with Path(path).open() as lines:
            for line in lines:
                item = json.loads(line)
                stamp = datetime.fromisoformat(item["timestamp"])
                if stamp.tzinfo is None:
                    raise ValueError("unqualified meter timestamp")
                row = {ch: item[ch + "_power"] for ch in CHANNELS}
                if not all(math.isfinite(v) and v >= 0 for v in row.values()):
                    raise ValueError("invalid power reading")
                if self.times and stamp.timestamp() <= self.times[-1]:
                    raise ValueError("meter time discontinuity")
                self.times.append(stamp.timestamp())
                self.rows.append(row)

    def range(self, start, end):
        start += 0.3
        end -= 0.1
        left = bisect_left(self.times, start)
        right = bisect_right(self.times, end)
        rows = self.rows[left:right]
        times = [start] + self.times[left:right] + [end]
        gap = max(b - a for a, b in itertools.pairwise(times))
        if len(rows) < 10:
            raise ValueError("power window too sparse")
        if gap > max(0.55, (end - start) * 0.15):
            raise ValueError(f"{gap:.2f} s meter gap")
        means = {key: statistics.fmean(r[key] for r in rows) for key in CHANNELS}
        if means["chip"] <= 0:
            raise ValueError("no usable chip power")
        return {"samples": len(rows), "maxGap": gap, **means}


def measured(window, meter):
    """The denominator is the count of requests, with all bindings and waits inside."""
    trial = window["trial"]
    calls = window["results"]
    if [r["clip"] for r in calls] != trial["clips"] * trial["cycles"]:
        raise ValueError("request sequence changed")
    if window["warmup"] < 12 or window["warmMS"] < 450 or window["ms"] < 2000:
        raise ValueError("short timing window")
    if abs((window["end"] - window["start"]) * 1000 - window["ms"]) > 20:
        raise ValueError("wall and monotonic clock disagree")
    durations = [row["elapsedMS"] for row in calls]
    if not all(math.isfinite(v) and v > 0 for v in durations):
        raise ValueError("invalid duration")
    n = len(durations)
    timing = window["ms"] / n
    values = meter.range(window["start"], window["end"])
    return dict(
        **values,
        ms=timing,
        mj=timing * values["chip"],
        requests=n,
        p95=sorted(durations)[math.ceil(n * 0.95) - 1],
        throughput=1000 / timing,
    )
