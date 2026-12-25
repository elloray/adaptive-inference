from contextlib import contextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import time

from adaptive_inference.hardware import exclusive


@contextmanager
def monitor(path):
    with path.open("wb") as stream:
        process = None
        if shutil.which("macmon"):
            process = subprocess.Popen(["macmon", "pipe", "-i", "100"], stdout=stream)
        try:
            yield Path(path) if process else None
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


def read_log(path, *, offset=0):
    samples = []
    with Path(path).open("rb") as stream:
        stream.seek(offset)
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


def usable(samples, start, end):
    return [v for t, v in samples if start + .3 <= t <= end - .1]


MIN_SAMPLES = 10


def integrate(row, samples):
    values = usable(samples, row["start"], row["end"])
    result = {ch + "_w": None for ch in CHANNELS}
    if len(values) >= MIN_SAMPLES:
        for channel, series in zip(CHANNELS, zip(*values)):
            result[channel + "_w"] = statistics.fmean(series)
    result["samples"] = len(values)
    result["mj"] = result["chip_w"] * row["ms"] if result["chip_w"] else None
    return result
