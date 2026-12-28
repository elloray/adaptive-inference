"""Independent per-utterance vector and sequence checks, outside any timing window."""

import argparse
import os
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import psutil
from host import exclusive, load, pressure, run_guarded, store
from librispeech import fingerprint
from routing_host import (
    START_MIB,
    attempt,
    busy_jobs,
    child_env,
    digest,
    require,
    storage_ready,
)

UNITS = ("system", "gpu", "ane", "cpu")
TILES = ("greedy", "padded", "overlap")
BASELINE = "system/ane/greedy"


def sources(args):
    groups = {}
    if args.panel:
        index = load(args.audio / "manifest.json")
        names = sorted(index)
        require(
            [index[k]["sha256"] for k in names] == load(args.panel)["audio"],
            "changed corpus",
        )
        groups[args.panel.stem] = [(args.audio / k, index[k]["sha256"]) for k in names]
    else:
        split = load(args.selection)
        refs = {
            "natural": (args.audio, load(args.manifest)),
            "joined": (args.joined, load(args.joined_manifest)),
        }
        manifest = refs["natural"][1]
        require(
            split["natural"]
            == fingerprint("".join(manifest[k]["sha256"] for k in sorted(manifest)))
            and split["joined"] == digest(args.joined_manifest),
            "changed source inventory",
        )
        for item in split["sets"]:
            rows = []
            for source, i in item["examples"] + item["qualification"]:
                folder, index = refs[source]
                require(0 <= i < len(index), "invalid split index")
                name = sorted(index)[i]
                rows.append((folder / name, index[name]["sha256"]))
            groups[str(item["length"])] = rows
    result = []
    for label, inputs in groups.items():
        for i, (path, expected) in enumerate(inputs):
            folder = (
                args.audio
                if args.panel
                else (args.audio if path.parent == args.audio else args.joined)
            )
            require(
                path.parent == folder and path.suffix == ".wav",
                "expected local WAV basenames",
            )
            require(
                not path.is_symlink() and digest(path) == expected, "changed waveform"
            )
            result.append(
                {
                    "collection": label,
                    "clip": i,
                    "path": str(path.absolute()),
                    "sha256": expected,
                }
            )
    require(len({x["sha256"] for x in result}) == len(result), "duplicated waveform")
    return result


def display(rows):
    return [{k: v for k, v in r.items() if k != "path"} for r in rows]


def audio_set(root, rows):
    import wave

    root.mkdir(exist_ok=True, parents=True)
    records = {}
    for i, item in enumerate(rows):
        name = f"clip-{i:04}.wav"
        out = root / name
        if not out.exists():
            shutil.copyfile(item["path"], out)
        require(digest(out) == item["sha256"], "changed copy")
        with wave.open(str(out)) as f:
            seconds = f.getnframes() / f.getframerate()
        records[name] = {"seconds": seconds, "sha256": item["sha256"]}
    store(root / "manifest.json", records)


def room(required=8200):
    # Correctness has no latency or power claim. Keep the same memory and
    # storage protection. One unrelated CPU job is permissible only with
    # ample memory during correctness checks. Never use these times in a plan.
    free = 0
    for _ in range(7200):
        jobs = busy_jobs()
        available = psutil.virtual_memory().available >> 20
        idle = not jobs and available >= START_MIB
        spare = (
            jobs == 1
            and available >= required
            and not any(
                p.info["name"] in ("swiftpm-testing-helper", "inference", "xctest")
                for p in psutil.process_iter(("name",))
            )
        )
        if (
            pressure() == 1
            and (idle or spare)
            and storage_ready(Path.cwd(), max_swap=1500)
        ):
            free += 1
            if free >= (3 if idle else 6):
                return
        else:
            free = 0
        time.sleep(2)
    raise TimeoutError("insufficient headroom")


def vectors(args, rows):
    require(len(rows) >= 2, "need two independent examples")
    all_rows = []
    for index in range(0, len(rows), 16):
        batch = rows[index : index + 16]

        second = batch[1] if len(batch) > 1 else rows[0]

        def run(root, batch=batch, second=second):
            room()
            with exclusive(), tempfile.TemporaryDirectory(dir=args.private) as tmp:
                root.mkdir(parents=True)
                spec = Path(tmp) / "samples.json"
                store(spec, batch)
                store(root / "inputs.json", display(batch))
                env = {
                    k: v for k, v in os.environ.items() if not k.startswith("ADAPTIVE_")
                }
                env.update(
                    ADAPTIVE_SPEECH_CORPUS=str(spec),
                    ADAPTIVE_SPEECH_ERRORS=str(root / "errors.json"),
                    ADAPTIVE_SPEECH_MODEL=str(args.model),
                    ADAPTIVE_SPEECH_PIN=args.pin,
                    ADAPTIVE_SPEECH_FIRST=batch[0]["path"],
                    ADAPTIVE_SPEECH_SECOND=second["path"],
                )
                cmd = [
                    "swift",
                    "test",
                    "--disable-sandbox",
                    "--scratch-path",
                    args.build,
                ]
                if args.cache:
                    cmd += ["--cache-path", args.cache]
                cmd += [
                    "-c",
                    "release",
                    "--skip-build",
                    "--no-parallel",
                    "--filter",
                    "interleavedSpeechRequests",
                ]
                run_guarded(root, "vectors", cmd, seconds=900, env=env, max_swap=1500)

        def audit(root, batch=batch):
            require(load(root / "inputs.json") == display(batch), "changed input order")
            entries = load(root / "errors.json")
            require(len(entries) == len(batch), "missing vector results")
            for sample, result in zip(batch, entries):
                require(
                    all(sample[k] == result[k] for k in ("collection", "clip"))
                    and set(result["errors"]) == set(UNITS)
                    and result["errors"]["system"] < 0.005,
                    "incomplete embedding check",
                )
            return {"results": digest(root / "errors.json"), "rows": len(entries)}

        root, _ = attempt(args.output, f"vectors-{index:03}", run, audit, args.attempts)
        all_rows += load(root / "errors.json")
    return all_rows


def predictions(args, group, examples, units):
    results = []
    # Keep a bounded replay cost if the OS interrupts a long-utterance probe.
    # This never changes the input order or the timing distribution.
    count = 2 if int(group) >= 3 else 6
    for start in range(0, len(examples), count):
        part = examples[start : start + count]
        folder = args.private / f"probe-{group}-{start}"
        audio_set(folder, part)

        def run(root, part=part, folder=folder):
            room(required=5800)
            with exclusive():
                root.mkdir(parents=True)
                store(root / "inputs.json", display(part))
                run_guarded(
                    root,
                    "probe",
                    [
                        args.binary,
                        "probe-all",
                        args.model,
                        args.pin,
                        folder,
                        folder / "manifest.json",
                        root / "probe.json",
                        "ane",
                        ",".join(units),
                    ],
                    env=child_env(root),
                    seconds=800,
                    max_rss=3600,
                    max_swap=1400,
                )

        def audit(root, part=part):
            doc = load(root / "probe.json")
            require(
                doc["model"] == args.pin
                and load(root / "inputs.json") == display(part),
                "changed case",
            )
            observed = {(r["clip"], r["encoder"], r["prefill"]) for r in doc["rows"]}
            expected = {
                (i, u, t) for i in range(len(part)) for u in units for t in TILES
            }
            require(
                len(observed) == len(doc["rows"]) and observed == expected,
                "incomplete probe",
            )
            return {"results": digest(root / "probe.json"), "rows": len(observed)}

        root, _ = attempt(
            args.output, f"probe-{group}-{start:02}", run, audit, args.attempts
        )
        for record in load(root / "probe.json")["rows"]:
            results.append(dict(record, clip=record["clip"] + start))
    return results


def validate(vector_rows, observed, length):
    allowed = []
    rejected = {}
    for name in UNITS:
        maximum = max(r["errors"][name] for r in vector_rows)
        if maximum < 0.005:
            allowed.append(name)
        else:
            for tile in TILES:
                rejected[f"{name}/ane/{tile}"] = (
                    f"encoder relative L2 {maximum:.9g} >= 0.005"
                )
    if observed is None:
        return allowed
    truth = {}
    signatures = {}
    for row in observed:
        route = f"{row['encoder']}/{row['decoder']}/{row['prefill']}"
        require(
            row["encoder"] in allowed
            and row["decoder"] == "ane"
            and row["prefill"] in TILES
            and 0 <= row["clip"] < length
            and row["tokens"] > 0,
            "unexpected probe",
        )
        key = (row["clip"], route)
        require(
            key not in signatures
            and len(row["ids"]) == len(row["sequenceDigest"]) == 64,
            "missing or duplicated output",
        )
        signatures[key] = (row["ids"], row["sequenceDigest"], row["tokens"])
        if route == BASELINE:
            truth[row["clip"]] = row
    require(
        set(truth) == set(range(length))
        and len(signatures) == length * len(allowed) * len(TILES),
        "missing reference or candidate inputs",
    )
    for encoder in allowed:
        for tile in TILES:
            route = f"{encoder}/ane/{tile}"
            if any(signatures[i, route] != signatures[i, BASELINE] for i in truth):
                rejected[route] = "sequence including termination differs"
    require(
        sum(len(r["errors"]) for r in vector_rows) == length * len(UNITS),
        "missing vectors",
    )
    return {
        "rejected": rejected,
        "units": allowed,
        "truth": [truth[i] for i in range(length)],
    }


def screen(args):
    args.private.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = sources(args)
    comparison = vectors(args, rows)
    store(args.output / "vectors.json", comparison)
    store(args.output / "inputs.json", display(rows))
    if args.panel:
        return
    assignments = defaultdict(list)
    for row in rows:
        assignments[row["collection"]].append(row)
    for label, values in assignments.items():
        checks = [r for r in comparison if r["collection"] == label]
        units = validate(checks, None, len(values))
        observations = predictions(args, label, values, units)
        store(args.output / f"probes-{label}.json", observations)
        evidence = validate(checks, observations, len(values))
        store(args.output / f"gate-{label}.json", evidence)
        print(
            "Gate",
            label,
            "tested",
            len(observations),
            "rejected",
            sorted(evidence["rejected"]),
        )


def arguments(parser):
    for name in ("model", "binary", "audio", "output", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in (
        "selection",
        "joined",
        "manifest",
        "joined-manifest",
        "panel",
        "cache",
        "build",
    ):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--attempts", type=int, default=6)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    screen(cli.parse_args())
