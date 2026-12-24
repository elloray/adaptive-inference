"""Recompute the saved M4 experiment statistics without launching a device workload."""
import json
from pathlib import Path
from statistics import median

from .layers import fit


def verify(profile, layers):
    if profile["cache"] != "fresh":
        raise ValueError("expected an uncached measurement")
    for name in ("cpu", "metal16", "metal32", "host_copy", "coreai"):
        r = profile["measurements"][name]
        if (not r["exact"] or len(r["ns"]) != profile["rounds"]+1 or
                r["warm_median_ns"] != median(r["ns"][1:])):
            raise ValueError(f"{name} missing or invalid observations")
        if name.startswith("metal"):
            for elapsed, submit, wait in zip(r["ns"], r["encode_and_commit_ns"], r["wait_ns"], strict=True):
                if elapsed != submit + wait:
                    raise ValueError(f"{name} synchronization interval mismatch")
    if profile["measurements"]["coreai"]["output"] != [0, 2, 4, 6]:
        raise ValueError("SDK smoke output mismatch")
    results = {}
    for preference, trial in layers["results"].items():
        if "error" in trial:
            results[preference] = dict(rejected=trial["error"].strip().splitlines()[-1])
            continue
        if fit(trial["rows"]) != trial["fit"]:
            raise ValueError("fit mismatch")
        pairs = {}
        for row in trial["rows"]:
            a, b = row["separate_ns"], row["fused_ns"]
            if not (len(a) == len(b) == layers["rounds"] and 0 <= row["max_relative_l2"] < .005
                    and min(*a, *b) > 0):
                raise ValueError("unqualified layer observations")
            pairs[row["depth"]] = dict(separate_ms=median(a)/1e6, fused_ms=median(b)/1e6,
                                       pairs_faster=sum(x > y for x, y in zip(a, b)),
                                       relative_l2=row["max_relative_l2"])
        results[preference] = pairs
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "docs/adaptive/evidence"
    print(json.dumps(verify(json.loads((root / "profile.json").read_text()),
                            json.loads((root / "layers.json").read_text())), indent=2))
