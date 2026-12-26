"""A prospective, single-class experiment. See the accompanying decision rule."""

import argparse
import csv
import os
import subprocess
from itertools import permutations
from pathlib import Path
from statistics import median

from embeddings import collect, successful, vectors
from host import (
    Meter,
    environment,
    exclusive,
    load,
    measured,
    meter,
    run_guarded,
    store,
)
from librispeech import digest, fingerprint, selected, transcode
from protocol import rotated, windows
from recheck import independently_rank, require
from transfer import accuracy

RELEASE = "fb5a50374b501bb3bac4815ee91d3135"
DOMAIN = "adaptive-paired-1/"
ARMS = ("current", "candidate", "manual")


def cohort(files, readers):
    keys = sorted(files)
    audio = [files[name]["sha256"] for name in keys]
    return {
        "corpus": "LibriSpeech test-other",
        "selection": DOMAIN,
        "archiveMD5": RELEASE,
        "groups": {"evaluation": list(range(len(keys)))},
        "speakers": len(keys),
        "excluded": readers - len(keys),
        "identities": sorted(fingerprint(name.split("-")[1]) for name in keys),
        "audio": audio,
        "inputDigest": fingerprint("".join(audio)),
        "seconds": [files[name]["seconds"] for name in keys],
    }


def distinct(split, earlier):
    n = split["speakers"]
    require(
        n >= 20
        and split["excluded"] >= 0
        and split["selection"] == DOMAIN
        and split["archiveMD5"] == RELEASE
        and len(split["audio"]) == len(set(split["audio"])) == n
        and len(split["identities"]) == len(set(split["identities"])) == n
        and split["inputDigest"] == fingerprint("".join(split["audio"]))
        and split["groups"] == {"evaluation": list(range(n))}
        and len(split["seconds"]) == n
        and all(windows(s) == 2 for s in split["seconds"])
        and not set(split["audio"]).intersection(earlier["priorAudio"] + earlier["audio"])
        and not set(split["identities"]).intersection(earlier["priorReaders"] + earlier["identities"]),
        "ineligible, changed or reused readers",
    )


def prepare(args):
    chosen, readers = selected(
        args.archive,
        subset="test-other",
        release=RELEASE,
        domain=DOMAIN,
        accept=lambda s: windows(s) == 2,
    )
    files = transcode(chosen, args.audio)
    split = cohort(files, readers)
    distinct(split, load(args.transfer / "split.json"))
    store(args.audio / "split.json", split)
    store(
        args.audio / "origin.json",
        {
            "sourceSHA256": digest(args.archive),
            "splitSHA256": digest(args.audio / "split.json"),
        },
    )
    print(len(chosen), "readers", split["excluded"], "excluded", round(sum(split["seconds"]), 3), "s")


def design(args, split):
    earlier = load(args.transfer / "split.json")
    distinct(split, earlier)
    enrolled = load(args.study / "protocol.json")
    plan = digest(args.study / "plan.json")
    require(
        plan
        == digest(args.transfer / "plan.json")
        == enrolled["plan"]
        == load(args.study / "audit.json")["plan"]
        and earlier["prior"] == enrolled["inputDigest"],
        "changed enrollment",
    )
    table = load(args.study / "plan.json")["table"]
    eligible = {
        row["route"]
        for row in table["observations"]
        if row["request"]["shape"] == [2]
        and row["correct"]
        and row["route"] not in table["failures"]
        and not any(
            x["route"] == row["route"] and x["request"] == row["request"]
            for x in table.get("rejections", [])
        )
    }
    manual = enrolled["fixed"]["energy"]
    require(manual in eligible, "fixed route did not qualify")
    routes = {
        arm: independently_rank(table, 2, "energy", eligible, unanimous=arm == "candidate")
        for arm in ARMS[:2]
    }
    routes["manual"] = manual
    protocol = {
        "plan": plan,
        "inputDigest": split["inputDigest"],
        "routes": routes,
        "order": list(map(list, permutations(ARMS))),
        "units": sorted({r.split("/")[0] for r in eligible}),
        "baseline": table["baseline"],
    }
    return table, protocol


def jobs(split, protocol):
    for i, arms in enumerate(protocol["order"]):
        clips = rotated(split["groups"]["evaluation"], i * 5)
        for j, arm in enumerate(arms):
            trial = {
                "arm": "manual" if arm == "manual" else "dynamic",
                "route": protocol["routes"]["manual"] if arm == "manual" else None,
                "goal": "energy",
                "round": i,
                "clips": clips,
                "cycles": 1,
            }
            yield (
                f"case-{i * 3 + j:02}",
                arm,
                {
                    "minimumWarmups": 12,
                    "minimumWarmMS": 450,
                    "baseline": protocol["baseline"],
                    "plan": "plan.json",
                    "nativeQualification": True,
                    "trials": [trial],
                },
            )


def summarize(rows, arm, base, field):
    costs = {(row["arm"], row["round"]): row[field] for row in rows}
    pairs = [1 - costs[arm, i] / costs[base, i] for i in range(6)]
    middle = median(pairs)
    return {
        "reductions": pairs,
        "wins": sum(x > 0 for x in pairs),
        "median": middle,
        "mad": median(abs(v - middle) for v in pairs),
        "min": min(pairs),
        "max": max(pairs),
    }


def audit(args):
    out = args.output
    split = load(out / "split.json")
    table, protocol = design(args, split)
    require(
        load(out / "protocol.json") == protocol and digest(out / "plan.json") == protocol["plan"],
        "changed trial schedule or plan",
    )
    numerics = vectors(out, split, protocol["units"], "paired")
    truth = accuracy(out, split, table, protocol["units"])
    samples = Meter(out / "power.jsonl")
    previous = 0
    sources = set()
    rows = []
    for name, arm, job in jobs(split, protocol):
        successful(out, name)
        batch = load(out / (name + ".json"))
        require(
            job == load(out / (name + "-schedule.json"))
            and batch["identity"] == table["identity"]
            and batch["planDigest"] == protocol["plan"]
            and len(batch["windows"]) == 1,
            "wrong case",
        )
        window = batch["windows"][0]
        trial = dict(job["trials"][0])
        if trial["route"] is None:
            del trial["route"]
        require(trial == window["trial"] and window["start"] > previous, "changed trial or window overlap")
        previous = window["end"]
        for stamp in ("before", "after"):
            sources.add((window[stamp]["powerSource"], window[stamp]["lowPower"]))
        m = measured(window, samples)
        warm = window["warmResults"]
        require(window["warmup"] == len(warm), "incomplete warmup")
        expected = protocol["routes"][arm]
        for j, row in enumerate(warm + window["results"]):
            i = row["clip"]
            if j < len(warm):
                require(trial["clips"][j % len(trial["clips"])] == i, "different warmup")
            require(row["ids"] == truth[i]["ids"] and row["route"] == expected, "changed tokens or route")
            if arm != "manual":
                d = row["decision"]
                require(
                    d["route"] == expected
                    and d["calibrated"]
                    and d["objective"] == d["requested"] == "energy"
                    and "feedbackMS" not in row
                    and row["request"] == {"phase": "speech", "shape": [2], "expectedSteps": 0},
                    "changed automatic decision",
                )
            else:
                require("decision" not in row, "manual arm entered scheduler")
        binary = args.candidate if arm == "candidate" else args.binary
        if arm != "manual" and binary:
            subprocess.run([binary, "decisions", out / (name + ".json"), out / "plan.json"], check=True)
        rows.append(dict(m, case=name, route=expected, arm=arm, round=trial["round"], warmup=len(warm)))
    require(len(sources) == 1, "supply changed")
    with (out / "windows.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    comparisons = {
        base: {field: summarize(rows, "candidate", base, field) for field in ("ms", "mj")}
        for base in ("current", "manual")
    }
    gain = comparisons["current"]["mj"]
    latency = comparisons["current"]["ms"]
    release = gain["wins"] >= 5 and gain["median"] > max(0.03, gain["mad"]) and latency["median"] >= -0.03
    audit = {
        "routes": protocol["routes"],
        "readers": split["speakers"],
        "excluded": split["excluded"],
        "seconds": sum(split["seconds"]),
        "comparisons": comparisons,
        "mismatches": 0,
        "vectors": numerics,
        "supply": list(next(iter(sources))),
        "windows": len(rows),
        "medians": {
            a: {
                f: median(r[f] for r in rows if r["arm"] == a)
                for f in ("ms", "mj", "p95", "chip", "cpu", "gpu", "ane", "throughput")
            }
            for a in ARMS
        },
        "meetsDecisionRule": release,
        **{f: sum(r[f] for r in rows) for f in ("requests", "warmup", "samples")},
    }
    store(out / "audit.json", audit)
    print(
        "Checks passed.",
        audit["requests"],
        "requests,",
        gain["wins"],
        "wins, paired savings",
        round(gain["median"] * 100, 3),
        "% energy,",
        round(latency["median"] * 100, 3),
        "% latency, advance",
        release,
    )


def run(args):
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    split = load(args.audio / "split.json")
    files = load(args.audio / "manifest.json")
    require(split == cohort(files, split["speakers"] + split["excluded"]), "different cohort or order")
    table, protocol = design(args, split)
    require(args.pin == table["identity"]["model"], "different model")
    store(out / "protocol.json", protocol)
    store(out / "split.json", split)
    (out / "plan.json").write_bytes((args.study / "plan.json").read_bytes())
    store(
        out / "environment.json",
        dict(environment(), binaries={"current": digest(args.binary), "candidate": digest(args.candidate)}),
    )
    require(digest(args.binary) != digest(args.candidate), "same binary")
    collect(args, [("paired", args.audio, files)], out)
    vectors(out, split, protocol["units"], "paired")
    os.chdir(out)
    env = dict(os.environ, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
    for key in ("USE_OS_COREAI", "USE_LOCAL_COREAI", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)

    def invoke(arm, name, operation, *extra):
        binary = args.candidate if arm == "candidate" else args.binary
        run_guarded(
            out,
            name,
            [
                binary,
                operation,
                args.model,
                args.pin,
                args.audio,
                args.audio / "manifest.json",
                out / (name + ".json"),
                protocol["baseline"].split("/")[1],
                ",".join(protocol["units"]),
                *extra,
            ],
            max_rss=3200,
            max_swap=1200,
            env=env,
        )

    invoke("current", "probe", "probe")
    accuracy(out, split, table, protocol["units"])
    print("Qualified", split["speakers"], "readers,", protocol["routes"])
    with meter(out, "power"):
        for name, arm, job in jobs(split, protocol):
            schedule = out / (name + "-schedule.json")
            store(schedule, job)
            invoke(arm, name, "batch", schedule)
            print(name, arm, "completed")
    audit(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", nargs="?", type=lambda s: Path(s).resolve())
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--archive", type=Path)
    for name in ("model", "binary", "candidate", "audio", "study", "private", "cache", "build", "transfer"):
        cli.add_argument("--" + name, required=name == "transfer", type=lambda s: Path(s).resolve())
    cli.add_argument("--pin")
    args = cli.parse_args()
    if args.archive:
        if not args.audio:
            cli.error("specify --audio as the private output directory")
        prepare(args)
    elif not (args.output and args.study):
        cli.error("specify output and study")
    elif args.audit:
        audit(args)
    else:
        if not (
            args.private
            and args.model
            and args.pin
            and args.binary
            and args.candidate
            and args.audio
            and args.build
        ):
            cli.error("specify private, model, pin, binary, candidate, audio and build")
        with exclusive():
            run(args)
