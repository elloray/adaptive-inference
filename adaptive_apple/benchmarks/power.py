from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import time


@contextmanager
def exclusive():
    with open("/tmp/ane-optimization-benchmark.lock", "a") as lock:
        print("Waiting for exclusive ANE benchmark lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def monitor(path):
    with path.open("wb") as stream:
        process = None
        if shutil.which("macmon"):
            process = subprocess.Popen(["macmon", "pipe", "-i", "100"], stdout=stream)
        try:
            yield
        finally:
            if process:
                time.sleep(.2)
                process.terminate()
                try:
                    process.wait(3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


CHANNELS = ("chip", "cpu", "gpu", "ane")


def read_log(path):
    samples = []
    with Path(path).open() as stream:
        for line in stream:
            try:
                raw = json.loads(line)
                stamp = datetime.fromisoformat(raw["timestamp"])
                values = [raw[ch + "_power"] for ch in CHANNELS]
                if (stamp.tzinfo and values[0] > 0 and
                        all(math.isfinite(x) and x >= 0 for x in values)):
                    samples.append((stamp.timestamp(), values))
            except (TypeError, ValueError, KeyError):
                continue
    return samples


def integrate(row, samples):
    values = [v for t, v in samples if row["start"] + .3 <= t <= row["end"] - .1]
    result = {ch + "_w": None for ch in CHANNELS}
    if len(values) >= 10:
        for channel, series in zip(CHANNELS, zip(*values)):
            result[channel + "_w"] = statistics.fmean(series)
    result["samples"] = len(values)
    result["mj"] = result["chip_w"] * row["ms"] if result["chip_w"] else None
    return result
