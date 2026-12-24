"""Generate one self-contained view over the saved adaptive evidence and optional run."""
import argparse
import csv
import json
from pathlib import Path

from deep_jit.adaptive.hardware import publish

BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def export_request(request, out):
    steps = request["last_request"]["steps"]
    if not steps:
        raise ValueError("no completed steps")
    with (out / "steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(steps[0]))
        writer.writeheader()
        writer.writerows(steps)
    events = []
    end = steps[-1]["start_ns"] + steps[-1]["duration_ns"]
    for lane, rows in (("Request", steps), ("Compilation", request["compile_events"])):
        for r in rows:
            if r["start_ns"] + r["duration_ns"] < steps[0]["start_ns"] or r["start_ns"] > end:
                continue
            events.append(dict(name=lane, cat="host", ph="X", pid=1, tid=lane,
                               ts=r["start_ns"]/1000, dur=r["duration_ns"]/1000, args=r))
    publish(out / "trace.json", {"traceEvents": events, "displayTimeUnit": "ns"})


def report(evidence, out, *, request=None, layers=None, profile=None):
    out.mkdir(parents=True, exist_ok=True)
    data = {n: read(evidence / (n + ".json")) for n in ("inventory", "audit", "boundaries")}
    if (evidence / "m5-history.json").exists():
        data["m5"] = read(evidence / "m5-history.json")
    for key, path in (("request", request), ("layers", layers), ("profile", profile)):
        if path is None and key != "request" and (evidence / (key + ".json")).exists():
            path = evidence / (key + ".json")
        if path:
            data[key] = read(path)
    if request:
        export_request(data["request"], out)
    with (out / "evaluation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["series", "workload", "phase", "preference", "variant", "ms", "chip_mj", "load_ms"])
        for key, row in data["audit"]["evaluation_medians"].items():
            writer.writerow([*key.split("/"), row["ms"], row["chip_mj"], row.get("load_ms")])
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = (BASE / "report.html").read_text().replace("__DATA__", payload)
    (out / "index.html").write_text(html)
    return out / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, default=BASE.parents[1] / "docs/adaptive/evidence")
    parser.add_argument("--out", type=Path, required=True)
    for name in ("request", "layers", "profile"):
        parser.add_argument("--" + name, type=Path)
    print(report(**vars(parser.parse_args())))
