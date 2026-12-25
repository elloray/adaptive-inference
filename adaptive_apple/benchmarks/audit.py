"""Audit matched boundary windows independently of plan fitting or device execution."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from .power import integrate, read_log


def verify(data, log):
    if not data["complete"]:
        raise ValueError("unfinished measurement")
    grouped = defaultdict(dict)
    for row in data["rows"]:
        key = (row["seed"], row["candidate"])
        if row["round"] in grouped[key] or row["seed"] not in (71, 907):
            raise ValueError(f"unmatched rounds {key}")
        if row["end"] - row["start"] < 1.99 or row["warm"] < 12 or not row["count"]:
            raise ValueError(f"short timing window {key}")
        if row["candidate"] in ("frozen", "mutable"):
            if not 0 <= row["relative_l2"] < .005:
                raise ValueError(f"numerical check failed {key}")
        elif not row["exact"]:
            raise ValueError(f"layout or reuse mismatch {key}")
        for name, value in integrate(row, log).items():
            if row[name] != value:
                raise ValueError(f"raw log mismatch {key}/{name}")
        grouped[key][row["round"]] = row
    summary = {(r["seed"], r["candidate"]): r for r in data["summary"]}
    if len(summary) != len(data["summary"]):
        raise ValueError("duplicate summary")
    complete = {key for key, group in grouped.items() if sorted(group) == [0, 1, 2]}
    if set(summary) != complete:
        raise ValueError("summary contains missing or incomplete rounds")
    result = []
    for key in sorted(complete):
        rows = [grouped[key][i] for i in range(3)]
        stats = summary[key]
        for name in ("ms", "mj", "p95"):
            values = [r[name] for r in rows]
            expected = median(values) if None not in values else None
            if stats[name] != expected:
                raise ValueError(f"mismatched median {key}/{name}")
        result.append(dict(**stats, samples=min(r["samples"] for r in rows),
                           ms_window=[r["ms"] for r in rows], mj_window=[r["mj"] for r in rows],
                           method=sorted({r["method"] for r in rows if "method" in r}),
                           peak_rss_bytes=median(r["process_peak_rss_bytes"] for r in rows)))
    return result


def audit(out):
    evidence = {}
    for stem in ("boundaries", "backings"):
        path = out / (stem + ".json")
        data = json.loads(path.read_text())
        rows = verify(data, read_log(path.with_suffix(".jsonl")))
        print(f"{stem}: {len(rows)} matched triples, {len(data['failures'])} failed windows")
        evidence[stem] = dict(rows=rows, failures=len(data["failures"]))
    (out / "boundaries-summary.json").write_text(json.dumps(evidence, indent=2, allow_nan=False))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
