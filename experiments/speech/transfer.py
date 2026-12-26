"""Audit a frozen native policy on previously unseen public readers without changing any costs."""

import argparse
import os
import subprocess
from collections import Counter
from pathlib import Path

from costs import analysis
from embeddings import collect, vectors
from host import environment, exclusive, load, meter, run_guarded, store
from librispeech import (
    CONFIRM_DOMAIN,
    CONFIRM_MD5,
    DOMAIN,
    PUBLISHED,
    SPEAKERS,
    fingerprint,
    split,
)
from protocol import route, schedule, windows
from recheck import design, digest, require, summarize


def freeze(args, cohort):
    source = args.study
    confirm = bool(args.history)
    size = cohort["speakers"]
    enrolled, _ = design(args.primary, args.extended, "strict", source)
    table = load(source / "plan.json")["table"]
    require(
        load(source / "protocol.json") == enrolled
        and enrolled["plan"] == load(source / "audit.json")["plan"],
        "unverified source plan",
    )
    require(
        cohort["prior"] == enrolled["inputDigest"]
        and cohort["archiveMD5"] == (CONFIRM_MD5 if confirm else PUBLISHED)
        and cohort["selection"] == (CONFIRM_DOMAIN if confirm else DOMAIN)
        and (size >= 20 if confirm else size == SPEAKERS)
        and len(set(cohort["priorReaders"])) == SPEAKERS
        and not set(cohort["priorReaders"]).intersection(cohort["identities"])
        and not set(cohort["priorAudio"]).intersection(cohort["audio"])
        and fingerprint("".join(cohort["priorAudio"])) == cohort["prior"]
        and len(set(cohort["audio"])) == len(cohort["seconds"]) == len(set(cohort["identities"])) == size
        and len(cohort["audio"]) == len(cohort["identities"]) == size
        and cohort["inputDigest"] == fingerprint("".join(cohort["audio"]))
        and cohort["groups"] == {"evaluation": list(range(size))},
        "different transfer cohort",
    )
    protocol = dict(
        enrolled,
        scenario="transfer",
        inputDigest=cohort["inputDigest"],
        selection=cohort["selection"],
        training=cohort["prior"],
    )
    if confirm:
        transfer, paired = args.history
        for old in args.history:
            prior = load(old / "split.json")
            require(
                digest(old / "plan.json") == enrolled["plan"]
                and not set(prior["identities"]).intersection(cohort["identities"])
                and not set(prior["audio"]).intersection(cohort["audio"]),
                "previous readers, audio or different costs in confirmation",
            )
        require(load(transfer / "split.json")["archiveMD5"] == PUBLISHED, "wrong development study")
        prior = load(paired / "audit.json")
        require(prior["windows"] == 18 and not prior["mismatches"], "incomplete comparison")
        protocol["confirmation"] = {
            "transfer": digest(transfer / "split.json"),
            "paired": digest(paired / "audit.json"),
            "unanimous": prior["meetsDecisionRule"],
        }
    units = sorted({r["route"].split("/")[0] for r in table["observations"]})
    job = schedule(cohort, enrolled["baseline"], [], enrolled["fixed"], "plan.json")
    job["nativeQualification"] = True
    return table, protocol, job, units


def accuracy(out, cohort, table, units):
    probe = load(out / "probe.json")
    guard = load(out / "probe-guard.json")
    require(
        guard["rc"] == 0 and not guard["reason"] and probe["model"] == table["identity"]["model"],
        "reference process failed",
    )
    rows = {(route(r), r["clip"]): r for r in probe["rows"]}
    reference = table["baseline"]
    names = {r["id"] for r in table["identity"]["routes"] if r["id"].split("/")[0] in units}
    indices = range(cohort["speakers"])
    require(
        len(rows) == len(probe["rows"]) and set(rows) == {(name, i) for i in indices for name in names},
        "incomplete transfer probe",
    )
    truth = {i: rows[reference, i] for i in indices}
    eligible = {(r["route"], r["request"]["shape"][0]) for r in table["observations"]}
    failures = []
    summary = {}
    for name in sorted(names):
        data = [rows[name, i] for i in indices]
        for i, r in enumerate(data):
            require(
                abs(r["seconds"] - cohort["seconds"][i]) <= 0.001
                and r["words"] > 0
                and r["words"] == truth[i]["words"]
                and r["errors"] >= 0,
                "missing or changed reference",
            )
            if r["ids"] != truth[i]["ids"] and (name, windows(r["seconds"])) in eligible:
                failures.append({"clip": i, "route": name})
        summary[name] = {
            "errors": sum(r["errors"] for r in data),
            "words": sum(r["words"] for r in data),
            "mismatches": sum(r["ids"] != truth[i]["ids"] for i, r in enumerate(data)),
        }
    store(
        out / "accuracy.json",
        {"rows": len(rows), "reference": reference, "routes": summary, "failures": failures},
    )
    require(
        not failures, "a frozen candidate failed independent qualification, preserve the counterexample"
    )
    return truth


def audit(args):
    out = args.output
    cohort = load(out / "split.json")
    table, expected, spec, units = freeze(args, cohort)
    require(
        expected == load(out / "protocol.json") and spec == load(out / "evaluation-schedule.json"),
        "transfer protocol changed",
    )
    batch = load(out / "evaluation.json")
    require(
        batch["identity"] == table["identity"]
        and batch["planDigest"] == digest(out / "plan.json") == expected["plan"],
        "wrong transfer policy",
    )
    if args.history:
        vectors(out, cohort, units, "confirmation")
    reference = accuracy(out, cohort, table, units)
    for window in batch["windows"]:
        warm = window["warmResults"]
        trial = window["trial"]
        for row in warm + window["results"]:
            if trial["arm"] in ("frozen", "dynamic"):
                n = windows(cohort["seconds"][row["clip"]])
                require(
                    row["request"] == {"phase": "speech", "shape": [n], "expectedSteps": 0},
                    "wrong automatic decision key",
                )
    if args.binary:
        subprocess.run([args.binary, "decisions", out / "evaluation.json", out / "plan.json"], check=True)
    summarize(out, expected, cohort, table, reference)
    analysis(out, out, args.study)


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    manifest = args.audio / "manifest.json"
    corpus = load(manifest)
    cohort = split(load(args.previous), corpus, confirm=bool(args.history))
    require(cohort == load(args.audio / "split.json"), "new corpus changed")
    table, protocol, job, units = freeze(args, cohort)
    require(args.pin == table["identity"]["model"], "wrong model")
    (out / "plan.json").write_bytes((args.study / "plan.json").read_bytes())
    store(out / "split.json", cohort)
    store(out / "protocol.json", protocol)
    store(out / "evaluation-schedule.json", job)
    store(out / "environment.json", dict(environment(), worker=digest(args.binary)))
    if args.history:
        collect(args, [("confirmation", args.audio, corpus)], out)
        vectors(out, cohort, units, "confirmation")
    os.chdir(out)
    env = dict(os.environ, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
    for key in ("USE_OS_COREAI", "USE_LOCAL_COREAI", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)

    def run_phase(name, operation, *extra):
        run_guarded(
            out,
            name,
            [
                args.binary,
                operation,
                args.model,
                args.pin,
                args.audio,
                manifest,
                out / (name + ".json"),
                table["baseline"].split("/")[1],
                ",".join(units),
                *extra,
            ],
            max_rss=3200,
            max_swap=1200,
            env=env,
        )

    run_phase("probe", "probe")
    accuracy(out, cohort, table, units)
    print("Approved frozen routes, classes", dict(Counter(map(windows, cohort["seconds"]))))
    with meter(out, "evaluation-power"):
        run_phase("evaluation", "batch", out / "evaluation-schedule.json")
    audit(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=lambda s: Path(s).resolve())
    cli.add_argument("--audit", action="store_true")
    for name in ("model", "primary", "extended", "previous", "audio", "binary", "study"):
        cli.add_argument(
            "--" + name, required=name in ("primary", "extended", "study"), type=lambda s: Path(s).resolve()
        )
    cli.add_argument("--pin")
    cli.add_argument(
        "--history", nargs=2, type=lambda s: Path(s).resolve(), metavar=("DEV_CLEAN", "PAIRED")
    )
    for name in ("build", "cache", "private"):
        cli.add_argument("--" + name, type=lambda s: Path(s).resolve())
    args = cli.parse_args()
    if args.audit:
        audit(args)
    else:
        if not (args.model and args.pin and args.previous and args.audio and args.binary):
            cli.error("specify model, pin, previous manifest, audio and binary")
        if args.history and not (args.build and args.private):
            cli.error("specify --build and --private for confirmation")
        with exclusive():
            run(args)
