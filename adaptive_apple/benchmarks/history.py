"""Read-only Phase 0 replay of two specific sets of archived Core AI measurements."""
import csv
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
import argparse

from adaptive_apple.benchmarks.report import audit_plans, summary as recompute


OPT = "c5ce05b4a608a918e687ce49fcae506c89f248f7"


ARCHIVE = Path(__file__).resolve().parents[2] / "docs/measurements"
EXPECTED = {
    "m4-20261224/windows.csv": "1b605f9b577261dcd46dcca0c35cf5fc9d3c8208ad4797964ec432484da3db3d",
    "m4-long-20261224/windows.csv": "56bc207da168127503945d0d035588f12bcfadc5789bb731c313c2692e1ff041",
    "m4-long-20261224/initial.csv": "97ab44f2426a9975364f76ccf63c90ded62d6a9caaf0a3f11d495f857dacd1f0"
}


def replay(verified, measurements=ARCHIVE):
    sources = {}
    groups = defaultdict(list)
    loads = defaultdict(list)

    def committed(path):
        data = (measurements / path).read_bytes()
        sources[path] = hashlib.sha256(data).hexdigest()
        if sources[path] != EXPECTED[path]:
            raise ValueError(f"archived CSV does not match {OPT}: {path}")
        return list(csv.DictReader(io.StringIO(data.decode())))

    def record(series, row):
        ms, mj, watts = (float(row[key]) for key in ("ms", "mj", "chip_w"))
        if not (0 <= float(row["max_error"]) < .005 and 0 < ms < math.inf and
                0 < watts < math.inf and math.isclose(ms * watts, mj) and int(row["samples"]) >= 10):
            raise ValueError(f"invalid window in {series}")
        key = (series, row["phase"], row["candidate"])
        groups[key].append((int(row["round"]), ms, mj))
        if row.get("load_ms"):
            load_ms = float(row["load_ms"])
            if not 0 < load_ms < math.inf:
                raise ValueError(f"invalid load in {series}")
            loads[key].append(load_ms)

    windows = committed("m4-20261224/windows.csv")
    for row in windows:
        record(row["series"] + "/" + row["group"], row)
    isolated = committed("m4-long-20261224/windows.csv")
    for row in isolated:
        record("isolated/" + row["group"], row)
    initial = committed("m4-long-20261224/initial.csv")
    affected = {}
    for preference in ("gpu", "ane"):
        selection = [r for r in initial if r["candidate"].startswith(preference + "/")]
        affected[preference] = dict(candidates=len(selection),
                                    failed=sum(int(r["SDK_function_error"]) for r in selection))

    summary, runs = {}, []
    raw_groups = 0
    for task in ("decoder-2048", "encoder-1024"):
        for mode in ("calibrate", "evaluate"):
            label = mode + "-" + task
            path = verified / (label + ".json")
            data = path.read_bytes()
            sources[path.name] = hashlib.sha256(data).hexdigest()
            run = json.loads(data)
            if not run["complete"] or run["failures"] or run["mode"] != mode:
                raise ValueError(f"incomplete {label}")
            runs.append(run)
            raw_groups += len(list(recompute(run, path)))
            for row in run["rows"]:
                if (row["end"] - row["start"] < 1.99 or row["warm"] < 12 or
                        row["max_error"] != max(run["errors"][row["candidate"]])):
                    raise ValueError(f"invalid timing or error in {label}")
                record("backend/" + label, row)
    with (verified / "summary.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = ("backend/" + "-".join((r["mode"], r["task"], r["length"])), r["phase"], r["candidate"])
            summary[key] = (float(r["ms"]), float(r["mj"]))
    if set(summary) != {key for key in groups if key[0].startswith("backend/")}:
        raise ValueError("summary coverage mismatch")
    results = {}
    for key, rows in sorted(groups.items()):
        rounds, latency, energy = zip(*sorted(rows))
        if rounds != (0, 1, 2):
            raise ValueError(f"incomplete rounds for {key}")
        pair = median(latency), median(energy)
        if key in summary and summary[key] != pair:
            raise ValueError(f"median mismatch for {key}")
        if "evaluate" in key[0] and key[1] in ("request16", "encode"):
            results["/".join(key)] = dict(ms=pair[0], chip_mj=pair[1],
                                           load_ms=median(loads[key]) if len(loads[key]) == 3 else None)
    if raw_groups != len(summary):
        raise ValueError("raw power window coverage mismatch")
    return dict(optimization_commit=OPT, sha256=sources, optimization_windows=len(windows),
                isolated_windows=len(isolated), raw_power_groups=raw_groups, replayed_plans=audit_plans(verified, runs),
                long_context_initial=affected, verified_groups=len(summary),
                total_windows=sum(map(len, groups.values())), evaluation_medians=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path)
    parser.add_argument("--measurements", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    print(json.dumps(replay(args.verified, args.measurements), indent=2))
