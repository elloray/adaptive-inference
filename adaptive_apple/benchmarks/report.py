"""Audit raw windows and produce a self-contained, offline report."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys
import tempfile

from .power import integrate, read_log
from adaptive_apple.routing import Router, cost, verified_errors


class _OriginalRouter(Router):
    """Read-only replay of archived reports. Production always selects the current version."""
    VERSION = 1
    STABLE_ORDER = False
    PAIRED_ENERGY = False


class _PairedRouter(_OriginalRouter):
    VERSION = 2
    PAIRED_ENERGY = True


class _OrderedRouter(_OriginalRouter):
    VERSION = 2
    STABLE_ORDER = True


def _archived_policy(key):
    # The original suite and the ablation suite independently shipped v2.
    if key["version"] == 2:
        return _OrderedRouter if key["context"].get("suite") == 2 else _PairedRouter
    if key["version"] == 1:
        return _OriginalRouter
    if key["version"] == Router.VERSION:
        return Router
    raise ValueError(f"unknown plan version {key['version']}")


def summary(data, path):
    groups = defaultdict(list)
    failed = {f["candidate"] for f in data["failures"]}
    log = read_log(path.with_suffix(".jsonl")) if data["rows"] else []
    for row in data["rows"]:
        if row["end"] - row["start"] < 1.99 or row["warm"] < 12:
            raise ValueError(f"short timing window in {path}")
        for key, value in integrate(row, log).items():
            if row[key] != value:
                raise ValueError(f"raw log mismatch in {path}: {key}")
        # Legacy logs only recorded one error vector for the entire candidate.
        aggregate = data["errors"][row["candidate"]]
        observed = row.get("errors", aggregate)
        if (not verified_errors(row, observed) or len(observed) != len(aggregate)
                or not all(a <= b < .005 for a, b in zip(observed, aggregate))):
            raise ValueError(f"numeric mismatch in {path}")
        groups[row["candidate"], row["phase"]].append(row)
    for (candidate, phase), rows in groups.items():
        if candidate in failed or sorted(r["round"] for r in rows) != [0, 1, 2]:
            continue
        ctx = data["context"]
        result = dict(task=ctx["task"], length=ctx["length"], mode=data["mode"], phase=phase,
                      candidate=candidate, seed=data["seed"], max_error=max(r["max_error"] for r in rows),
                      cache="/".join(r["cache"] for r in rows), samples=min(r["samples"] for r in rows))
        # Older archives predate per-load recovery diagnostics.
        result["recovered_rounds"] = (sum(r["recovered"] for r in rows)
                                      if all("recovered" in r for r in rows) else None)
        tokens = {"encode": ctx["length"], "prefill": ctx["length"], "chain16": 16}.get(phase, 1)
        result["unit"] = "request" if phase.startswith("request") else "token"
        for key in ("ms", "p95", "chip_w", "cpu_w", "gpu_w", "ane_w", "mj", "edp"):
            values = [cost(r["ms"], r["mj"], "balanced") if key == "edp" else r[key] for r in rows]
            for suffix, fn in (("", median), ("_low", min), ("_high", max)):
                result[key + suffix] = None if None in values else fn(values)
        for field in ("setup_ms", "asset_ms", "load_ms", "binding_ms", "first_ms", "first_prefill_ms",
                      "first_decode_ms", "process_peak_rss_bytes", "asset_bytes"):
            vals = [row.get(field) for row in rows]
            result[field] = None if None in vals else median(vals)
        result["per_second"] = tokens * 1000 / result["ms"]
        result["mj_per_unit"] = result["mj"] / tokens if result["mj"] else None
        yield result


def audit_plans(out, runs):
    """Recreate plans without touching live ones and check what evaluation used."""
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        for path in (out / "plans").glob("*.json"):
            saved = json.loads(path.read_text())
            key = json.loads(saved["key"])
            ctx = key["context"].copy()
            phase, steps = ctx.pop("phase"), ctx.pop("steps")
            pair = {d["mode"]: d for d in runs if d["context"] == ctx}
            if "calibrate" not in pair:
                continue
            calibration = pair["calibrate"]
            policy = _archived_policy(key)
            probe = policy(tmp, key["context"], key["candidates"])
            probe.fit(calibration["rows"], phase, steps,
                      {f["candidate"] for f in calibration["failures"]})
            if probe.path.name != path.name or json.loads(probe.path.read_text()) != saved:
                raise ValueError(f"plan does not match measured rounds: {path}")
            count += 1
            if "evaluate" not in pair:
                continue
            evaluation = pair["evaluate"]
            if abs(evaluation["seed"] - calibration["seed"]) < 2:
                raise ValueError("evaluation reused a calibration session seed")
            for selection in evaluation["selection"]:
                if phase != selection["phase"] or "error" in selection:
                    continue
                choice = probe.choose(selection["goal"], selection["device"])
                if choice.candidate != selection["candidate"]:
                    raise ValueError(f"evaluation choice mismatch: {path}")
    return count


def report(out):
    rows, runs = [], []
    for path in sorted(out.glob("*-*-*.json")):
        data = json.loads(path.read_text())
        if not data["complete"]:
            print("Incomplete, skipped", path)
            continue
        rows.extend(summary(data, path))
        runs.append(data)
    if not runs:
        raise ValueError("no finished validation or benchmark groups")
    plans = audit_plans(out, runs)
    if rows:
        with (out / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    failures = [dict(context=d["context"], **f) for d in runs for f in d["failures"]]
    for name, obj in (("summary", rows), ("failures", failures), ("environment", runs[0]["environment"])):
        (out / (name + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False))
    raw = json.dumps(dict(rows=rows, runs=runs), allow_nan=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("report.html").read_text().replace("__DATA__", raw)
    (out / "index.html").write_text(html)
    print(f"Audited {len(rows)} groups, {plans} plans, {len(failures)} failures: {out / 'index.html'}")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
