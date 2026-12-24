"""Read-only replay of a historical, untracked M5 Max evidence snapshot."""
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys
import zipfile


EXPECTED = "4ac9931b20a766da69c094221ae1d2ea79144705e9c6a53d69cd6f646d36d75e"
BASE = "examples/coreai/"
KEYS = {"p0": ("length", "name"), "p1": ("length", "policy", "device"),
        "p2": ("length", "phase", "mode"), "ane-kv": ("length", "phase", "kind", "variant"),
        "ane-kv/packed": ("length", "phase", "kind", "variant"),
        "pages": ("experiment", "length", "phase", "kind", "variant")}


def check(flag, why):
    if not flag:
        raise ValueError(why)


def verify(path):
    with path.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == EXPECTED, "unexpected ZIP")
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("evidence-manifest.json"))
        files = manifest.pop("files")
        names = {BASE + r["path"] for r in files}
        check(len(names) == len(files) == len(archive.namelist()) - 1, "duplicate or extra entries")
        for r in files:
            payload = archive.read(BASE + r["path"])
            check(len(payload) == r["bytes"] and hashlib.sha256(payload).hexdigest() == r["sha256"],
                  r["path"])
        return replay(archive, manifest, len(files))


def replay(archive, manifest, count):
    def read(name):
        return archive.read(BASE + "build/results/" + name).decode()

    def rows(name):
        return list(csv.DictReader(io.StringIO(read(name))))

    def raw(path):
        samples = []
        for line in read(path).splitlines():
            item = json.loads(line)
            samples.append((datetime.fromisoformat(item["timestamp"]).timestamp(),
                            [item[unit + "_power"] for unit in ("chip", "cpu", "gpu", "ane")]))
        return samples

    result = dict(archive_sha256=EXPECTED, manifest=manifest, checked_files=count,
                  metadata=json.loads(read("p0/meta.json")), suites={})
    for suite, fields in KEYS.items():
        prefix = suite + ("-" if suite.endswith("packed") else "/")
        trials = rows(prefix + "trials.csv")
        groups, logs, medians = defaultdict(list), {}, {}
        checked = search = 0
        for row in trials:
            ms, mj, error = (float(row[k]) for k in ("mean_ms", "chip_mj", "ref_l2"))
            check(0 < ms < math.inf and 0 <= error < .005 and int(row["samples"]) >= 10, suite)
            check(math.isclose(float(row["chip_w"])*ms, mj), "energy mismatch")
            if row.get("experiment") != "reduce":
                name = "p0/power.jsonl" if suite == "p0" else prefix + "power-" + row["length"] + ".jsonl"
                if name not in logs:
                    logs[name] = raw(name)
                start, stop = float(row["start"]) + .3, float(row["stop"]) - .1
                window = [v for stamp, v in logs[name] if start < stamp < stop]
                check(len(window) == int(row["samples"]), name + " sample count")
                for channel, values in zip(("chip", "cpu", "gpu", "ane"), zip(*window)):
                    watts = fmean(values)
                    check(math.isclose(watts, float(row[channel+"_w"]), abs_tol=1e-8), name + " power")
                    check(math.isclose(watts*ms, float(row[channel+"_mj"]), abs_tol=1e-6), name + " energy")
                checked += 1
            if row.get("phase") == "search":
                search += 1
                continue
            groups[tuple(row[k] for k in fields)].append(row)

        for summary in rows(prefix + "summary.csv"):
            key = tuple(summary[k] for k in fields)
            group = groups.pop(key)
            check(sorted(int(r["trial"]) for r in group) == [1, 2, 3], key)
            values = {k: median(float(r[k]) for r in group) for k in ("mean_ms", "chip_mj")}
            for k, value in values.items():
                check(math.isclose(float(summary[k]), value), key)
            medians["/".join(key)] = values
        check(not groups, "missing summary")
        result["suites"][suite] = dict(windows=len(trials), power_replayed=checked,
                                       search_only=search, medians=medians,
                                       max_ref_l2=max(float(r["ref_l2"]) for r in trials))
    result["fixed_position_note"] = "P2 decode overwrites the same slot. Sequence includes prefill + 16 steps."
    result["missing_raw"] = "pages/reduce power JSONL absent, only CSV energy arithmetic and medians checked"
    trace = json.loads(read("pages/trace-32.json"))["ms"]
    result["continuous_32_excluding_prefill"] = {}
    for kind, chains in trace.items():
        check(len(chains) == 30 and all(len(chain) == 16 for chain in chains), kind)
        result["continuous_32_excluding_prefill"][kind] = dict(
            steps=480, median_ms=median(v for chain in chains for v in chain))
    return result


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
