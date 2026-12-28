"""Host-only measurement support. Never part of the application or its Swift hot path."""

import hashlib
import os
import shutil
import statistics
import threading
import time
from contextlib import contextmanager

import psutil
from host import (
    ResourceLimit,
    environment,
    exclusive,
    load,
    pressure,
    store,
    system_reserve,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def child_env(root):
    env = {
        k: os.environ[k]
        for k in (
            "TMPDIR",
            "HOME",
            "CFFIXED_USER_HOME",
            "XDG_CACHE_HOME",
            "COREAI_JIT_CACHE_DIR",
        )
        if k in os.environ
    }
    return dict(
        env,
        PATH="/usr/bin:/bin:/usr/sbin:/sbin",
        ADAPTIVE_PLAN_DIRECTORY=str(root / "plans"),
    )


# Only an aggregate load marker leaves the host. A process need not be using a
# particular accelerator to perturb a whole-chip reading.
BUILD_JOBS = {
    "swiftpm-testing-helper",
    "clang",
    "clang++",
    "swift-frontend",
    "rustc",
    "lean",
    "leanchecker",
    "leanexport",
    "lean4lean",
    "nanoda_bin",
    "inference",
    "SequenceLab",
    "xcodebuild",
    "xctest",
    "ld",
    "metal",
}


def busy_jobs():
    count = 0
    for p in psutil.process_iter(("name", "status")):
        if p.info["status"] == psutil.STATUS_ZOMBIE:
            continue
        if p.info["name"] in BUILD_JOBS:
            count += 1
        elif p.info["name"] == "com.apple.Virtualization.VirtualMachine":
            # A parked VM is common. A guest using part of a core changes
            # whole-chip power even when aggregate CPU remains below 25%.
            try:
                count += p.cpu_percent() >= 25
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied:
                count += 1
    return count


# Admission only. The worker's independent memory, pressure and swap guards
# remain in force regardless of this initial estimate.
START_MIB = int(os.environ.get("ADAPTIVE_BENCH_START_MIB", "5000"))
require(START_MIB >= 4608, "preflight requires at least 4608 MiB")


def storage_ready(directory, max_swap=1200):
    # Half a GiB of hysteresis before starting a new process after a stop.
    return shutil.disk_usage("/").free >= (
        system_reserve(directory, max_swap) << 30
    ) + (512 << 20) and shutil.disk_usage(directory.parent).free >= (2560 << 20)


def stable(directory, free=START_MIB):
    return (
        pressure() == 1
        and psutil.virtual_memory().available >= free << 20
        and storage_ready(directory)
        and not busy_jobs()
    )


def await_idle(directory, timeout=7200):
    deadline = time.monotonic() + timeout
    good = 0
    while time.monotonic() < deadline:
        usage = psutil.cpu_percent(interval=2)
        good = good + 1 if usage <= 25 and stable(directory) else 0
        if good >= 6:
            return
    raise TimeoutError("no idle start")


class Interference(RuntimeError):
    pass


@contextmanager
def measurement(root):
    """Lock whole trials, including warmup and the complete metering interval."""
    while True:
        await_idle(root)
        with exclusive():
            if not stable(root):
                continue
            root.mkdir(parents=True, exist_ok=False)
            store(
                root / "environment.json",
                {
                    **environment(),
                    "startMiB": START_MIB,
                    "minimumSystemGiB": system_reserve(root),
                },
            )
            rows = []
            done = threading.Event()

            def watch(done=done, rows=rows):
                psutil.cpu_percent()
                try:
                    while not done.wait(timeout=2):
                        rows.append(
                            {
                                "utc": time.time(),
                                "busy": busy_jobs(),
                                "cpu": psutil.cpu_percent(),
                                "pressure": pressure(),
                            }
                        )
                except (OSError, psutil.Error):
                    rows.append({"invalid": True})

            monitor = threading.Thread(target=watch, daemon=True)
            monitor.start()
            try:
                yield
            finally:
                done.set()
                monitor.join()
                store(root / "background.json", rows)
            # The auditor checks correctness before considering interference.
            break


def check_background(rows):
    require(rows and all("cpu" in r for r in rows), "missing background monitor")
    # Reject an entire trial, independent of any measured speed/energy difference.
    if any(r["busy"] for r in rows):
        raise Interference("other compute job")
    if any(r["pressure"] != 1 for r in rows):
        raise Interference("memory pressure")
    if statistics.median(r["cpu"] for r in rows) > 35:
        raise Interference("busy host")
    if any(min(r["cpu"] for r in rows[i : i + 3]) > 50 for i in range(len(rows) - 2)):
        raise Interference("sustained load")


def verify_host(root, worker):
    status = load(root / (worker + "-guard.json"))
    require(status["rc"] == 0 and not status["reason"], "worker did not complete")
    check_background(load(root / "background.json"))


def record_failure(root, exc):
    reason = type(exc).__name__
    if isinstance(exc, (Interference, ResourceLimit)):
        reason += " (" + str(exc) + ")"
    if root.is_dir():
        store(root / "discarded.json", {"reason": reason})
    print("Discarded", root.name, reason, flush=True)


def attempt(work, label, run, audit, attempts=4):
    # Reuse completed windows only after validating their raw evidence again.
    for i in range(1, attempts + 1):
        root = work / f"{label}-{i:02}"
        if (root / "invalid.json").exists():
            raise ValueError(
                f"{label} failed validation. Investigate before starting a new study"
            )
        if (root / "discarded.json").exists():
            continue
        if (root / "verified.json").exists():
            result = audit(root)
            require(result == load(root / "verified.json"), "changed evidence")
            return root, result
        if root.exists():
            record_failure(root, RuntimeError("interrupted run"))
            continue
        print("Waiting for quiet host", root.name, flush=True)
        try:
            run(root)
            result = audit(root)
        except Interference as exc:
            record_failure(root, exc)
            continue
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            # Never discard a complete output that needs a correctness audit.
            if isinstance(exc, ResourceLimit) and not any(
                (root / f"{stem}.json").exists()
                for stem in ("evaluation", "reference", "probe", "errors")
            ):
                record_failure(root, exc)
                continue
            if root.is_dir():
                store(root / "invalid.json", {"reason": type(exc).__name__})
            raise
        store(root / "verified.json", result)
        print("Checked", root.name, flush=True)
        return root, result
    raise RuntimeError(f"no uncontaminated run for {label}")
