"""Resumable calibration from native, isolated Swift trials. Re-audit before plan import."""

import argparse
import math
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from host import Meter, exclusive, load, measured, meter, run_guarded, store
from librispeech import fingerprint
from routing_host import (
    Interference,
    attempt,
    child_env,
    digest,
    measurement,
    require,
    verify_host,
)
from routing_native import (
    BASELINE,
    TILES,
    UNITS,
    arguments,
    audio_set,
    display,
    sources,
    validate,
)

ROUNDS = 3


def request(size):
    return {"phase": "speech", "shape": [int(size)], "expectedSteps": 0}


def refilter(root, split):
    """Derive eligibility from vector and sequence checks, including the reserved inputs."""
    rows = load(root / "inputs.json")
    vectors = load(root / "vectors.json")
    require(len({x["sha256"] for x in rows}) == len(rows), "duplicated qualification set")
    require(
        [(r["collection"], r["clip"]) for r in rows] == [(r["collection"], r["clip"]) for r in vectors],
        "reordered qualification set",
    )
    result = {}
    for item in split["sets"]:
        group = str(item["length"])
        n = len(item["examples"])
        size = n + len(item["qualification"])
        evidence = [r for r in vectors if r["collection"] == group]
        require(
            group not in result and 0 < n < size and [r["clip"] for r in evidence] == list(range(size)),
            "invalid qualification split",
        )
        require(
            all(
                r["windows"] == int(group)
                and set(r["errors"]) == set(UNITS)
                and all(math.isfinite(e) and e >= 0 for e in r["errors"].values())
                for r in evidence
            ),
            "invalid encoder error",
        )
        data = validate(evidence, load(root / f"probes-{group}.json"), size)
        require(
            data == load(root / f"gate-{group}.json") and BASELINE not in data["rejected"],
            "inconsistent qualification",
        )
        hashes = [r["sha256"] for r in rows if r["collection"] == group]
        data.update(examples=n, hashes=hashes)
        result[group] = data
    require(len(rows) == sum(len(v["hashes"]) for v in result.values()), "extra input")
    return result


def trials(gates):
    for group, info in gates.items():
        routes = [f"{u}/ane/{t}" for u in UNITS for t in TILES if f"{u}/ane/{t}" not in info["rejected"]]
        for r in range(ROUNDS):
            offset = r * len(routes) // ROUNDS if len(routes) > ROUNDS else r % len(routes)
            for name in routes[offset:] + routes[:offset]:
                key = f"fit-{group}-{r}-" + name.replace("/", "-")
                trial = {
                    "arm": "fit",
                    "route": name,
                    "goal": "performance",
                    "round": r,
                    "clips": list(range(info["examples"])),
                    "cycles": 1,
                }
                yield group, key, trial


def verify_outputs(w, targets):
    sequence = w["trial"]["clips"]
    require(
        len(w["warmResults"]) == w["warmup"]
        and [r["clip"] for r in w["warmResults"]]
        == [sequence[i % len(sequence)] for i in range(w["warmup"])],
        "unexpected warmup",
    )
    for row in w["warmResults"] + w["results"]:
        target = targets[row["clip"]]
        require(
            all(row[k] == target[k] for k in ("ids", "sequenceDigest", "tokens")),
            "token sequence or termination mismatch",
        )
        require(
            all(
                math.isfinite(row[k]) and row[k] >= 0
                for k in ("elapsedMS", "featureMS", "encoderMS", "prefillMS", "overlapMS", "decodeMS")
            ),
            "invalid timing",
        )
        total = sum(row[k] for k in ("featureMS", "encoderMS", "prefillMS", "decodeMS"))
        require(
            total <= row["elapsedMS"] + 0.1 and row["overlapMS"] <= row["encoderMS"] + 0.1,
            "double counting",
        )
    # A bad answer must not become retryable just because the host was busy.
    for sample in (w["before"], w["after"]):
        if sample["pressure"] != 1 or sample["lowPower"] or sample["thermal"] > 1:
            raise Interference("unexpected resource profile")
    if w["before"]["powerSource"] != w["after"]["powerSource"]:
        raise Interference("changed power source")


def audit(root, group, spec, info, pin):
    batch = load(root / "evaluation.json")
    identity = batch["identity"]
    require(
        identity["model"] == pin and identity["revision"] == "speech-v3", "wrong asset or candidate set"
    )
    require([w["trial"] for w in batch["windows"]] == [spec], "changed trial")
    w = batch["windows"][0]
    verify_outputs(w, info["truth"])
    verify_host(root, "evaluation")
    metric = measured(w, Meter(root / "power.jsonl"))
    require(all(r["route"] == spec["route"] for r in w["results"] + w["warmResults"]), "route changed")
    seq = fingerprint("/".join(info["hashes"]))
    count = info["examples"]
    record = {
        "route": spec["route"],
        "request": request(group),
        "round": spec["round"],
        "sequence": fingerprint(f"{seq}/{count}/{spec['round']}"),
        "correct": True,
        "ms": metric["ms"],
        "mj": metric["mj"],
        "samples": metric["samples"],
        "loadMS": 0,
        "requestCount": metric["requests"],
        "meanUnits": statistics.fmean(r["tokens"] for r in info["truth"][:count]),
        "timing": {"start": w["start"], "end": w["end"], "warmups": w["warmup"], "warmMS": w["warmMS"]},
    }
    return {
        "record": record,
        "batch": digest(root / "evaluation.json"),
        "power": digest(root / "power.jsonl"),
    }


def combine(output, index, selection, pin):
    require(
        index["selection"] == digest(output / "selection.json") and index["pin"] == pin,
        "changed selection or model",
    )
    gates = refilter(output, selection)
    observations = []
    identity = None
    last = 0
    rejections = [
        {"request": request(k), "route": name, "reason": why}
        for k, item in gates.items()
        for name, why in sorted(item["rejected"].items())
    ]
    require(set(index["windows"]) == {key for _, key, _ in trials(gates)}, "incomplete training")
    for group, key, spec in trials(gates):
        entry = index["windows"][key]
        root = output / entry["folder"]
        require(
            root.parent == output
            and root.name.startswith(key + "-")
            and entry["sha256"] == digest(root / "verified.json"),
            "changed source index",
        )
        checked = audit(root, group, spec, gates[group], pin)
        require(checked == load(root / "verified.json"), "changed evidence")
        label = load(root / "evaluation.json")["identity"]
        if identity is None:
            identity = label
        require(
            label == identity and checked["record"]["timing"]["start"] > last, "identity or order changed"
        )
        last = checked["record"]["timing"]["end"]
        observations.append(checked["record"])
    failed = set.intersection(*(set(g["rejected"]) for g in gates.values()))
    return {
        "baseline": BASELINE,
        "rounds": ROUNDS,
        "identity": identity,
        "observations": observations,
        "failures": {k: "failed qualification for every request class" for k in sorted(failed)},
        "rejections": rejections,
    }


def bind(path, value):
    if path.exists():
        require(load(path) == value, f"changed calibration data: {path.name}")
    else:
        store(path, value)


def enroll(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    split = load(args.selection)
    bind(output / "selection.json", split)
    rows = sources(args)
    require(display(rows) == load(args.gates / "inputs.json"), "different examples")
    inputs = defaultdict(list)
    for row in rows:
        inputs[row["collection"]].append(row)
    for name in ["inputs", "vectors"] + [f"{k}-{g}" for g in inputs for k in ("gate", "probes")]:
        bind(output / (name + ".json"), load(args.gates / (name + ".json")))
    gates = refilter(output, split)
    index = {
        "pin": args.pin,
        "binary": digest(args.binary),
        "cli": digest(args.cli),
        "selection": digest(output / "selection.json"),
    }
    bind(output / "design.json", dict(**index, trials=[list(t) for t in trials(gates)], rounds=ROUNDS))
    index["windows"] = {}
    for g, items in inputs.items():
        audio_set(args.private / g, items[: gates[g]["examples"]])

    for group, key, spec in trials(gates):
        info = gates[group]
        folder = args.private / group

        def run(root, folder=folder, key=key, info=info, spec=spec):
            with measurement(root):
                print("Measuring", key, flush=True)
                with tempfile.TemporaryDirectory(dir=args.private) as tmp:
                    schedule = Path(tmp) / "schedule.json"
                    store(
                        schedule,
                        {
                            "nativeQualification": True,
                            "includeOverlap": True,
                            "baseline": BASELINE,
                            "trials": [spec],
                            "minimumWarmups": 12,
                            "minimumWarmMS": 450,
                        },
                    )
                    with meter(root, "power"):
                        run_guarded(
                            root,
                            "evaluation",
                            [
                                args.binary,
                                "batch",
                                args.model,
                                args.pin,
                                folder,
                                folder / "manifest.json",
                                root / "evaluation.json",
                                "ane",
                                ",".join(info["units"]),
                                schedule,
                            ],
                            seconds=1200,
                            max_rss=3600,
                            max_swap=1200,
                            env=child_env(root),
                        )

        def check(root, group=group, spec=spec, info=info):
            return audit(root, group, spec, info, args.pin)

        root, _ = attempt(output, key, run, check, args.attempts)
        index["windows"][key] = {"folder": root.name, "sha256": digest(root / "verified.json")}
    require(index["binary"] == digest(args.binary) and index["cli"] == digest(args.cli), "changed tool")
    bind(output / "sources.json", index)
    table = combine(output, index, split, args.pin)
    bind(output / "observations.json", table)
    if not (output / "plan.json").exists():
        with exclusive():
            subprocess.run(
                [args.cli, "plan", output / "observations.json", "--save", output / "plan.json"],
                env=child_env(output),
                check=True,
                timeout=120,
            )
    require(load(output / "plan.json")["table"] == table, "plan changed during import")
    print(
        "Verified", len(table["observations"]), "measurements and", len(table["rejections"]), "rejections"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument("--cli", required=True, type=Path)
    cli.add_argument("--gates", required=True, type=Path)
    enroll(cli.parse_args())
