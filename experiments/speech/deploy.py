"""Use the native CLI for enrollment, then evaluate its actual installed plan on the original holdout."""

import argparse
import math
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from costs import analysis, preparation
from host import Meter, environment, exclusive, load, meter, run_guarded, store
from protocol import partition, windows
from recheck import audit, design, digest, require


def selection(primary, extended):
    short, long = [load(path / "split.json") for path in (primary, extended)]
    require(short["inputDigest"] == long["sourceDigest"], "split changed")
    for session in long["sessions"]:
        require(set(session["parts"]) <= set(short["groups"][session["split"]]), "speaker overlap")
    sets = []
    for length in (1, 2, 3, 4):
        groups = {}
        for role, split in (("examples", "calibration"), ("qualification", "qualification")):
            indices = []
            for name, kind in [("natural", short), ("joined", long)]:
                indices.extend(
                    [name, i] for i in kind["groups"][split] if windows(kind["seconds"][i]) == length
                )
            require(indices, "missing group")
            groups[role] = indices
        sets.append(dict(length=length, **groups))
    return {"natural": short["inputDigest"], "joined": digest(extended / "joined.json"), "sets": sets}


def check_enrollment(out, primary, extended):
    table = load(out / "plan.json")["table"]
    baseline = table["baseline"]
    require(
        dict(load(primary / "plan.json")["table"]["identity"], revision="speech-v2") == table["identity"]
        and baseline == load(primary / "plan.json")["table"]["baseline"],
        "new model or baseline",
    )
    require(table["rounds"] == 3 and baseline not in table["failures"], "invalid training")
    samples = selection(primary, extended)
    require(samples == load(out / "selection.json"), "unexpected training inputs")
    status = load(out / "calibration-guard.json")
    require(status["rc"] == 0 and not status["reason"], "worker did not finish")
    readings = Meter(out / "calibration-power.jsonl")
    probes = {
        tag: {
            r["clip"]: r
            for r in load(folder / "probe.json")["rows"]
            if "/".join([r["encoder"], r["decoder"], r["prefill"]]) == baseline
        }
        for tag, folder in (("natural", primary), ("joined", extended))
    }
    by_length = {s["length"]: s for s in samples["sets"]}
    units = {
        n: sum(probes[name][i]["tokens"] for name, i in group["examples"]) / len(group["examples"])
        for n, group in by_length.items()
    }
    last = 0
    count, requests, total_ms, total_mj = 0, 0, 0.0, 0.0
    paired = defaultdict(Counter)
    sequences = {}
    rejected = {(r["request"]["shape"][0], r["route"]) for r in table.get("rejections", [])}
    for row in table["observations"]:
        route = row["route"]
        t, n = row["timing"], row["request"]["shape"][0]
        require(
            row["correct"]
            and row["request"] == {"phase": "speech", "shape": [n], "expectedSteps": 0}
            and row["meanUnits"] == units[n],
            "reference work mismatch",
        )
        require((n, route) not in rejected and route not in table["failures"], "excluded observation")
        require(
            t["warmups"] >= 12 and t["warmMS"] >= 450 and t["start"] > last, "overlapping or unprepared"
        )
        last = t["end"]
        ms = row["ms"] * row["requestCount"]
        require(ms >= 2000 and abs(ms - (last - t["start"]) * 1000) <= 20, "invalid timed window")
        require(row["requestCount"] % len(by_length[n]["examples"]) == 0, "partial cycle")
        measured = readings.range(t["start"], last)
        require(
            measured["samples"] == row["samples"]
            and math.isclose(row["ms"] * measured["chip"], row["mj"], rel_tol=1e-8),
            "recomputed energy differs",
        )
        key = (n, row["round"])
        require(sequences.setdefault(key, row["sequence"]) == row["sequence"], "unpaired order")
        paired[n, route][row["round"]] += 1
        count += row["samples"]
        requests += row["requestCount"]
        total_ms += ms
        total_mj += ms * measured["chip"]
    names = {r["id"] for r in table["identity"]["routes"]}
    for n in by_length:
        for name in names - set(table["failures"]):
            if (n, name) not in rejected:
                require(paired[n, name] == Counter((0, 1, 2)), "missing round")
    result = {
        "preparation": preparation(readings, status, table["observations"]),
        "samples": count,
        "requests": requests,
        "windows": len(table["observations"]),
        "meanUnits": units,
        "ms": total_ms,
        "mj": total_mj,
        "plan": digest(out / "plan.json"),
        "failures": table["failures"],
        "rejections": table.get("rejections", []),
    }
    store(out / "calibration-audit.json", result)
    print(
        "Native calibration", len(paired), "qualified pairs", result["windows"], "windows", count, "samples"
    )


def calibrate(args, env):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    store(out / "calibration-environment.json", environment())
    chosen = selection(args.primary, args.extended)
    store(out / "selection.json", chosen)
    sources = {
        "natural": (args.audio, load(args.manifest)),
        "joined": (args.joined, load(args.extended / "joined.json")),
    }

    def path(source, index):
        folder, manifest = sources[source]
        name = sorted(manifest)[index]
        f = folder / name
        require(
            Path(name).name == name and not f.is_symlink() and digest(f) == manifest[name]["sha256"],
            "bad clip",
        )
        return str(f)

    items = [
        {k: [path(*x) for x in group[k]] for k in ("examples", "qualification")} for group in chosen["sets"]
    ]
    with tempfile.TemporaryDirectory(dir=args.private) as tmp:
        root = Path(tmp)
        spec, plans = root / "samples.json", root / "plans"
        plans.mkdir()
        store(spec, items)
        env = dict(env, ADAPTIVE_PLAN_DIRECTORY=str(plans))
        with meter(out, "calibration-power"):
            run_guarded(
                out,
                "calibration",
                [
                    args.cli,
                    "calibrate",
                    args.model,
                    spec,
                    "--digest",
                    args.pin,
                    "--power-file",
                    out / "calibration-power.jsonl",
                ],
                max_rss=3200,
                max_swap=1200,
                env=env,
            )
        published = list(plans.glob("*.json"))
        require(len(published) == 1, "no installed plan")
        (out / "plan.json").write_bytes(published[0].read_bytes())
    check_enrollment(out, args.primary, args.extended)


def audit_evaluation(args):
    out = args.output
    fit = args.enrollment or out
    if args.enrollment:
        for name in ("plan.json", "selection.json", "protocol.json", "evaluation-schedule.json"):
            require((fit / name).read_bytes() == (out / name).read_bytes(), "changed paired comparison")
        require(
            load(fit / "calibration-audit.json")["plan"] == digest(out / "plan.json"), "unverified plan"
        )
    if args.binary and args.enrollment:
        subprocess.run([args.binary, "decisions", out / "evaluation.json", out / "plan.json"], check=True)
    audit(out, args.primary, args.extended)
    analysis(out, args.primary, fit)


def evaluate(args, env):
    out = args.output
    if args.enrollment:
        out.mkdir(parents=True, exist_ok=False)
        for name in ("plan.json", "selection.json"):
            (out / name).write_bytes((args.enrollment / name).read_bytes())
        require(
            load(args.enrollment / "calibration-audit.json")["plan"] == digest(out / "plan.json"),
            "unverified enrollment",
        )
    else:
        check_enrollment(out, args.primary, args.extended)
    document, schedule = design(args.primary, args.extended, "strict", out)
    table = load(out / "plan.json")["table"]
    require(document["plan"] == digest(out / "plan.json"), "plan changed")
    units = sorted({row["route"].split("/")[0] for row in table["observations"]})
    decoder = document["baseline"].split("/")[1]
    require(all(row["route"].split("/")[1] == decoder for row in table["observations"]), "mixed decoders")
    if args.enrollment:
        require(
            document == load(args.enrollment / "protocol.json")
            and schedule == load(args.enrollment / "evaluation-schedule.json"),
            "prior assignment changed",
        )
    os.chdir(out)
    store(out / "environment.json", environment())
    store(out / "protocol.json", document)
    store(out / "evaluation-schedule.json", schedule)
    with meter(out, "evaluation-power"):
        run_guarded(
            out,
            "evaluation",
            [
                args.binary,
                "batch",
                args.model,
                args.pin,
                args.audio,
                args.manifest,
                out / "evaluation.json",
                decoder,
                ",".join(units),
                out / "evaluation-schedule.json",
            ],
            max_rss=3200,
            max_swap=1200,
            env=env,
        )
    audit_evaluation(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["calibrate", "evaluate", "audit", "all"])
    cli.add_argument("output", type=lambda s: Path(s).resolve())
    for name in ("model", "primary", "extended", "manifest", "audio", "joined", "binary", "cli", "private"):
        cli.add_argument(
            "--" + name, required=name in ("primary", "extended"), type=lambda s: Path(s).resolve()
        )
    cli.add_argument(
        "--enrollment",
        type=lambda s: Path(s).resolve(),
        help="repeat using an immutable earlier native enrollment",
    )
    cli.add_argument("--pin")
    args = cli.parse_args()
    if args.enrollment and args.phase not in ("audit", "evaluate"):
        cli.error("--enrollment applies to evaluate and audit only")
    if args.phase == "audit":
        if not args.enrollment:
            check_enrollment(args.output, args.primary, args.extended)
        audit_evaluation(args)
    else:
        env = dict(os.environ, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
        for key in ("USE_OS_COREAI", "USE_LOCAL_COREAI", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(key, None)
        if not (
            args.model
            and args.pin
            and args.manifest
            and args.audio
            and args.cli
            and args.binary
            and args.private
            and args.joined
        ):
            cli.error("specify model, pin, manifest, audio, cli, binary, private and joined")
        require(partition(load(args.manifest)) == load(args.primary / "split.json"), "corpus changed")
        require(
            load(args.primary / "plan.json")["table"]["identity"]["model"] == args.pin, "wrong fingerprint"
        )
        with exclusive():
            if args.phase in ("all", "calibrate"):
                calibrate(args, env)
            if args.phase in ("all", "evaluate"):
                evaluate(args, env)
