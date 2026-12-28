"""Independently check the speech encoder numerical gate without recording its outputs."""

import argparse
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from host import exclusive, load, run_guarded, store
from protocol import partition, windows
from recheck import digest, require


def successful(out, name):
    guard = load(out / (name + "-guard.json"))
    require(guard["rc"] == 0 and not guard["reason"] and guard["samples"], f"{name} did not complete")


def vectors(out, split, units, collection):
    successful(out, "embedding-replay")
    data = load(out / "errors.json")
    require(
        len(data) == split["speakers"] and [row["clip"] for row in data] == split["groups"]["evaluation"],
        "incomplete embedding replay",
    )
    by_unit = defaultdict(list)
    for row in data:
        require(
            row["collection"] == collection
            and row["windows"] == windows(split["seconds"][row["clip"]])
            and set(row["errors"]) == {"ane", "gpu", "system", "cpu"},
            "wrong embedding trace",
        )
        for unit, value in row["errors"].items():
            require(0 <= value < float("inf"), "nonfinite encoder output")
            by_unit[unit].append(value)
    summary = {
        name: {"above": sum(x >= 0.005 for x in rows), "count": len(rows), "max": max(rows)}
        for name, rows in sorted(by_unit.items())
    }
    store(out / "numerics.json", summary)
    require(all(summary[u]["max"] < 0.005 for u in units), "unsafe route")
    return summary


def audit(out, primary, extended, study, transfer=None):
    data = load(out / "errors.json")
    allocated = {(row["collection"], row["clip"]): row for row in data}
    splits = {name: load(p / "split.json") for name, p in (("natural", primary), ("joined", extended))}
    if transfer:
        splits["transfer"] = load(transfer / "split.json")
        require(
            digest(study / "plan.json") == digest(transfer / "plan.json"), "different transfer calibration"
        )
    expected = {(name, i) for name, group in splits.items() for i in range(len(group["seconds"]))}
    require(expected == set(allocated) and len(allocated) == len(data), "replay is incomplete")
    table = load(study / "plan.json")["table"]
    baseline = table["baseline"]
    errors = defaultdict(list)
    accepted = {k: set() for k in range(1, 5)}
    for row in table["observations"]:
        if row["route"] not in table["failures"] and row["correct"]:
            accepted[row["request"]["shape"][0]].add(row["route"].split("/")[0])
    deployed, checked = [], 0
    for (tag, i), row in allocated.items():
        split = splits[tag]
        n = windows(split["seconds"][i])
        require(row["windows"] == n, "inconsistent duration")
        require(set(row["errors"]) == {"system", "cpu", "ane", "gpu"}, "missing preference")
        for unit, err in row["errors"].items():
            require(0 <= err < float("inf"), "invalid numerical result")
            part = next(k for k, v in split["groups"].items() if i in v)
            errors[unit, tag, part].append(err)
            if unit in accepted[n]:
                checked += 1
                if err >= 0.005:
                    deployed.append(
                        {"unit": unit, "collection": tag, "clip": i, "part": part, "error": err}
                    )
    result = {
        "plan": digest(study / "plan.json"),
        "baseline": baseline,
        "rows": len(data),
        "checks": 4 * len(data),
        "checked": checked,
        "failures": deployed,
        "summary": [
            {
                "unit": u,
                "collection": tag,
                "split": part,
                "maximum": max(values),
                "above": sum(v >= 0.005 for v in values),
                "count": len(values),
            }
            for (u, tag, part), values in sorted(errors.items())
        ],
    }
    store(out / "audit.json", result)
    for u in ("system", "cpu", "ane", "gpu"):
        rows = [e for (name, _, _), values in errors.items() if u == name for e in values]
        print(u, len(rows), "above threshold", sum(v >= 0.005 for v in rows), "max", max(rows))
    require(not deployed, "an eligible preference failed the independent embedding check")


def run(args):
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    corpus = load(args.manifest)
    require(partition(corpus) == load(args.primary / "split.json"), "corpus changed")
    require(digest(args.study / "plan.json") == load(args.study / "audit.json")["plan"], "plan changed")
    package = load(args.study / "plan.json")["table"]["identity"]["model"]
    require(package == args.pin, "model fingerprint changed")
    sources = [
        ("natural", args.audio, corpus),
        ("joined", args.joined, load(args.extended / "joined.json")),
    ]
    if args.transfer:
        from librispeech import split

        files = load(args.new_audio / "manifest.json")
        require(split(corpus, files) == load(args.transfer / "split.json"), "changed independent set")
        sources.append(("transfer", args.new_audio, files))
    collect(args, sources, out)
    audit(out, args.primary, args.extended, args.study, args.transfer)


def collect(args, sources, out):
    rows = []
    for group, folder, files in sources:
        for i, name in enumerate(sorted(files)):
            p = folder / name
            require(name == Path(name).name and p.is_file() and not p.is_symlink(), "invalid member")
            rows.append({"collection": group, "clip": i, "path": str(p), "sha256": files[name]["sha256"]})
    with tempfile.TemporaryDirectory(dir=args.private) as tmp:
        spec = Path(tmp) / "inputs.json"
        store(spec, rows)
        env = dict(
            os.environ,
            ADAPTIVE_SPEECH_CORPUS=str(spec),
            ADAPTIVE_SPEECH_ERRORS=str(out / "errors.json"),
            ADAPTIVE_SPEECH_MODEL=str(args.model),
            ADAPTIVE_SPEECH_PIN=args.pin,
            ADAPTIVE_SPEECH_FIRST=rows[0]["path"],
            ADAPTIVE_SPEECH_SECOND=rows[1]["path"],
        )
        command = ["swift", "test", "--disable-sandbox", "--scratch-path", args.build]
        if args.cache:
            command.extend(["--cache-path", args.cache])
        command.extend(
            ["-c", "release", "--skip-build", "--no-parallel", "--filter", "interleavedSpeechRequests"]
        )
        run_guarded(out, "embedding-replay", command, env=env)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=lambda s: Path(s).resolve())
    cli.add_argument("--audit", action="store_true")
    for name in (
        "model",
        "primary",
        "extended",
        "manifest",
        "audio",
        "joined",
        "study",
        "private",
        "cache",
    ):
        cli.add_argument(
            "--" + name, required=name in ("primary", "extended", "study"), type=lambda s: Path(s).resolve()
        )
    cli.add_argument("--transfer", type=Path)
    cli.add_argument("--new-audio", type=Path)
    cli.add_argument("--build", type=Path, default=Path(".build"))
    cli.add_argument("--pin")
    args = cli.parse_args()
    if args.audit:
        audit(args.output, args.primary, args.extended, args.study, args.transfer)
    else:
        if not (args.model and args.pin and args.audio and args.manifest and args.joined and args.private):
            cli.error("specify model, pin, audio, manifest, joined and private")
        if args.transfer and not args.new_audio:
            cli.error("specify --new-audio for transfer inputs")
        with exclusive():
            run(args)
