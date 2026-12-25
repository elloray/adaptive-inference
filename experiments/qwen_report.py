"""Recompute per-window metrics and the offline Qwen2 comparison from evidence."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from adaptive_inference.hardware import publish
from adaptive_inference.planning import CANDIDATES, create_plans, router_for
from adaptive_apple.benchmarks.power import integrate, read_log
from .qwen_check import DEVICES, LENGTHS, LIMIT
from .qwen_measure import PHASES, summary

METRICS = ("ms", "p95", "edp", "tokens_s", "ttft_ms", "itl_ms", "mj", "mj_token", "chip_w", "cpu_w",
           "gpu_w", "ane_w", "model_load_ms", "first_request_ms", "process_peak_rss_bytes")


def read(path):
    return json.loads(path.read_text())


def validation(data, root):
    checks = {}
    required = {d for d in DEVICES}
    if (set(data["lengths"]) != set(LENGTHS) or len(data["lengths"]) != len(LENGTHS)
            or any(k not in CANDIDATES or tuple(pair) != CANDIDATES[k]
                   for k, pair in data["candidates"].items())):
        raise ValueError("unexpected Qwen2 comparison specification")
    oracle = read(root / "cpu-float32.json")
    sequences = {(c["length"], c["seed"]): (c["expected"], c["text"]) for c in oracle["cases"]}
    for label, (device, dtype) in data["candidates"].items():
        target = root / f"{device}-{dtype}.json"
        failed = any(f["candidate"] == label for f in data["failures"])
        if not target.is_file() and failed:
            checks[label] = dict(qualified=False, reason="worker failure")
            continue
        report = read(target)
        if (report["device"], report["dtype"]) != (device, dtype):
            raise ValueError("validation device mismatch")
        cases = report["cases"]
        expected = {(n, seed) for n in data["lengths"] for seed in data["seeds"]}
        if {(c["length"], c["seed"]) for c in cases} != expected or len(cases) != len(expected):
            raise ValueError(f"{label} incomplete validation")
        mismatches = errors = steps = 0
        maxima = {"logits": 0.0, "K": 0.0, "V": 0.0}
        for c in cases:
            if [(x["index"], x["session"]) for x in c["steps"]] != [
                    (i, j) for i in range(16) for j in (0, 1)]:
                raise ValueError("missing step or session")
            reference = [s["target"] for s in c["steps"] if s["session"] == 0]
            if c["expected"] != reference or c["count"] != 16:
                raise ValueError("reference mismatch")
            errors += int(c["generated"] != reference or c.get("first", reference[:1]) != reference[:1]
                          or sequences[c["length"], c["seed"]] != (reference, c["text"]))
            by_field = {}
            for step in c["steps"]:
                steps += 1
                mismatches += int(step["target"] != step["actual"])
                if (set(step["errors"]) != {"logits", "0.K", "1.K", "0.V", "1.V"}
                        or step["past"] != c["length"] + step["index"] or step["dtype"] != dtype
                        or (not failed and step.get("reset_failed"))):
                    raise ValueError("invalid KV or step record")
                for name, value in step["errors"].items():
                    key = name.split(".")[-1]
                    l2 = value["relative_l2"]
                    if not math.isfinite(l2) or l2 < 0 or not 0 <= value["max_abs"] < math.inf:
                        raise ValueError("nonfinite error")
                    maxima[key] = max(maxima[key], l2)
                    by_field[name] = max(by_field.get(name, 0), l2)
            if by_field != c["max_relative_l2"]:
                raise ValueError("incorrect per-case error summary")
        if not failed and (mismatches or errors or max(maxima.values()) >= LIMIT or not report["qualified"]
                           or not all(c["qualified"] for c in cases)):
            raise ValueError("unqualified candidate in performance data")
        checks[label] = dict(qualified=not failed, steps=steps, token_mismatches=mismatches,
                             greedy_mismatches=errors, maximum=maxima)
        if not failed and dtype == "float32":
            required.discard(device)
    if required:
        raise ValueError("incomplete FP32 comparison")
    return checks


def evidence(root, data, checks, require_power):
    if (not data["complete"] or data["rounds"] < 3 or len(set(data["seeds"])) != 2
            or len(data["seeds"]) != 2 or not (2 <= data["seconds"] <= 60)):
        raise ValueError("incomplete or non-independent comparison")
    active = {k for k, v in checks.items() if v["qualified"]}
    errors = {}
    for label in active:
        device, dtype = data["candidates"][label]
        for case in read(root / f"{device}-{dtype}.json")["cases"]:
            errors[label, case["length"], case["seed"]] = max(case["max_relative_l2"].values())
    expected = {(stage, i, name, n, phase) for stage in ("calibrate", "evaluate")
                for i in range(data["rounds"]) for name in active for n in data["lengths"] for phase in PHASES}
    last = -math.inf
    for stage, seed in zip(("calibrate", "evaluate"), data["seeds"], strict=True):
        power = read_log(root / (stage+".jsonl"))
        raw_name = None
        for row in (r for r in data["windows"] if r["stage"] == stage):
            key = stage, row["round"], row["candidate"], row["length"], row["phase"]
            if key not in expected or seed != row["seed"]:
                raise ValueError(f"duplicate or unexpected window {key}")
            expected.remove(key)
            if (row["warm"] < 12 or row["warm_seconds"] < .45 or row["elapsed"] < data["seconds"]
                    or row["start"] < last or row["end"]-row["start"] < 2
                    or abs(row["end"]-row["start"]-row["elapsed"]) > .05
                    or row["max_error"] != errors[row["candidate"], row["length"], seed]
                    or not 0 <= row["max_error"] < LIMIT):
                raise ValueError(f"invalid window {key}")
            last = row["end"]
            if raw_name != row["raw"]:
                raw_name = row["raw"]
                path = root / raw_name
                device, dtype = data["candidates"][row["candidate"]]
                expected_file = f"{stage}-{row['round']}-{device}-{dtype}-{row['length']}.json.gz"
                if raw_name != expected_file or path.is_symlink():
                    raise ValueError("invalid timing file name")
                with gzip.open(path, "rt") as stream:
                    timings = json.load(stream)
                if set(timings) != set(PHASES):
                    raise ValueError("invalid phase list in timing file")
            samples = timings[row["phase"]]
            width = {"decode": 1, "request16": 17, "prefill": 2}[row["phase"]]
            if not samples or any(len(s) != width or s[0] <= 0 or s[1:] != sorted(s[1:])
                                  or (width > 1 and not 0 < s[1] <= s[-1] <= s[0]) for s in samples):
                raise ValueError(f"invalid request trace {key}")
            measured = summary(samples, row["phase"])
            measured.update(integrate(dict(row, ms=measured["ms"]), power))
            if any(row[k] != v for k, v in measured.items()):
                raise ValueError(f"timing or power mismatch {key}")
            if require_power and (row["samples"] < 10 or not row["mj"]):
                raise ValueError(f"missing power {key}")
    if expected:
        raise ValueError(f"missing {len(expected)} windows")


def aggregate(data):
    groups = {}
    for row in data["windows"]:
        key = row["stage"], row["length"], row["phase"], row["candidate"]
        tokens = 16 if row["phase"] == "request16" else 1
        groups.setdefault(key, []).append(dict(row, edp=row["mj"]*row["ms"] if row["mj"] else None,
                                               mj_token=row["mj"]/tokens if row["mj"] else None))
    result = []
    for (stage, n, phase, candidate), rows in groups.items():
        record = dict(stage=stage, length=n, phase=phase, candidate=candidate,
                      count=sum(r["count"] for r in rows), samples=min(r["samples"] for r in rows),
                      error=max(r["max_error"] for r in rows), cache=sorted({r["cache"] or "—" for r in rows}),
                      initial=sorted({r.get("first_request_cache", r["cache"]) or "—" for r in rows}),
                      kv_bytes=max(r["kv_bytes"] for r in rows))
        for name in METRICS:
            values = [r[name] for r in rows]
            if None not in values:
                record[name] = median(values)
                record[name + "_range"] = [min(values), max(values)]
        result.append(record)
    return result


def audit(root, require_power=True, *, plans=None):
    plans = root / "plans" if plans is None else plans
    data = read(root / "results.json")
    checks = validation(data, root)
    evidence(root, data, checks, require_power)
    index = read(plans/"index.json")
    order = [k for k in CANDIDATES if k in data["candidates"]]
    if index["context"] != data["context"] or index["candidates"] != order:
        raise ValueError("wrong plan identity")
    # Refitting in temporary storage detects edits to either the rankings or
    # the selected candidate, including edits made to both copies together.
    ordered = dict(data, candidates={k: data["candidates"][k] for k in order})
    with TemporaryDirectory() as tmp:
        if create_plans(ordered, tmp) != data["choices"]:
            raise ValueError("recorded choices differ from calibration")
        for plan in Path(tmp).glob("*.json"):
            if read(plan) != read(plans / plan.name):
                raise ValueError("stored ranking differs from calibration")
    for name, choices in data["choices"].items():
        length, count = map(int, name.split("/"))
        router = router_for(plans, data["context"], index["candidates"], length, count)
        for goal, original in choices.items():
            current = router.choose(goal)
            if original != vars(current) or not checks[current.candidate]["qualified"]:
                raise ValueError(f"plan changed for {name} {goal}")
    return dict(environment=data["environment"], checks=checks, choices=data["choices"],
                summary=aggregate(data), seeds=data["seeds"], rounds=data["rounds"],
                windows=len(data["windows"]), samples=min(r["samples"] for r in data["windows"]),
                seconds=data["seconds"], failures=data["failures"])


def render(root, require_power=True):
    payload = audit(root, require_power)
    publish(root / "summary.json", payload)
    with (root/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for r in payload["summary"] for k in r}))
        writer.writeheader()
        writer.writerows(payload["summary"])
    template = Path(__file__).with_name("qwen_report.html").read_text()
    content = json.dumps(payload, allow_nan=False, ensure_ascii=False).replace("<", "\\u003c")
    (root/"index.html").write_text(template.replace("__DATA__", content))
    print(f"Audited {payload['windows']} windows, minimum {payload['samples']} valid power samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--allow-no-power", action="store_true")
    args = parser.parse_args()
    render(args.directory, not args.allow_no_power)
