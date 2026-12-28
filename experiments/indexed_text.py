"""Calibrate and reopen a synthetic two-layer package through the public native command."""

import argparse
import csv
import hashlib
import math
import os
import random
import shutil
import statistics
import struct
import tempfile
from pathlib import Path

from speech.host import Meter, environment, exclusive, load, meter, run_guarded, store

LENGTHS = (8, 32)
UNITS = ("cpu", "system", "gpu", "ane")
GOALS = ("performance", "energy", "balanced")
COUNT = 16


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def routes(n):
    return ["cpu/paged", "cpu/full", "cpu/fused", "mps/paged"] + [
        f"coreai/{unit}/{n}/{n + 16}/f32" for unit in UNITS
    ]


def cases():
    def samples(n, seed):
        rng = random.Random(seed)
        return [{"tokens": [rng.randint(1, 31) for _ in range(n)], "maximum": COUNT} for _ in range(2)]

    return [{"examples": samples(n, 2601), "qualification": samples(n, 2602)} for n in LENGTHS]


def assemble(source, fixtures, model):
    # This experiment is intentionally confined to the miniature, synthetic fixture.
    cfg = load(source / "config.json")
    require(cfg["num_hidden_layers"] == 2 and cfg["vocab_size"] == 32, "wrong test model")
    programs = model / "programs"
    programs.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        file = source / name
        require(
            file.is_file() and not file.is_symlink() and file.stat().st_size < 1 << 20, "invalid fixture"
        )
        shutil.copyfile(file, model / name)
    index = []
    for n in LENGTHS:
        name = f"dense-{n}"
        target = programs / name
        shutil.copytree(fixtures / name, target)
        metadata = target / "program.json"
        index.extend({"name": name, "preference": unit, "digest": digest(metadata)} for unit in UNITS)
    store(programs / "index.json", index)
    return load(programs / "dense-8/program.json")["weights"], digest(programs / "index.json")


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    store(out / "environment.json", dict(environment(), worker=digest(args.binary)))
    store(out / "samples.json", cases())
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        model = Path(tmp) / "model"
        pin, index = assemble(args.model or args.fixtures / "tiny", args.fixtures, model)
        trusted = ["--digest", pin, "--program-index-digest", index]
        env = dict(
            os.environ,
            ADAPTIVE_PLAN_DIRECTORY=str(Path(tmp) / "preferences"),
            PATH="/usr/bin:/bin:/usr/sbin:/sbin",
        )
        for key in ("PYTHONPATH", "PYTHONHOME", "USE_OS_COREAI", "USE_LOCAL_COREAI", "VIRTUAL_ENV"):
            env.pop(key, None)

        def invoke(name, command, *args_):
            return run_guarded(
                out,
                name,
                [args.binary, command, model, *args_, *trusted],
                seconds=480,
                max_swap=1200,
                max_rss=2400,
                env=env,
                capture=True,
            )

        with meter(out, "power"):
            invoke(
                "calibration",
                "calibrate",
                out / "samples.json",
                "--save",
                out / "plan.json",
                "--power-file",
                out / "power.jsonl",
            )
        vocab = {v: k for k, v in load(model / "tokenizer.json")["model"]["vocab"].items()}
        truth = {}
        for n, data in zip(LENGTHS, cases()):
            oracle = next(
                row
                for row in load(args.fixtures / "oracle.json")
                if row["prompt"] == n and row["seed"] == 71
            )
            tokens, answer = oracle["tokens"][:n], oracle["tokens"][n:]
            require(
                len(answer) == COUNT
                and all(tokens != row["tokens"] for part in data.values() for row in part),
                "holdout overlaps",
            )
            truth[str(n)] = hashlib.sha256(struct.pack("<16i", *answer)).hexdigest()
            prompt = " ".join(vocab[t] for t in tokens)
            for i, member in enumerate(routes(n) + list(GOALS)):
                fixed = member not in GOALS
                tag = f"n{n}-{i}"
                invoke(
                    tag,
                    "generate",
                    prompt,
                    "--max",
                    str(COUNT),
                    "--route" if fixed else "--goal",
                    member,
                    "--plan",
                    out / "plan.json",
                    "--report",
                    out / (tag + ".json"),
                    "--token-fingerprint",
                )
        store(
            out / "indexed.json",
            {"pin": pin, "programIndex": index, "reference": truth, "plan": digest(out / "plan.json")},
        )
    audit(out)


def check_choice(table, measurements, goal, decision):
    """Recompute the first decision of a fresh resident engine using round pairs."""
    median = statistics.median

    def costs(route):
        def score(ms, mj):
            return {"performance": ms, "energy": mj, "balanced": ms * mj}[goal]

        return [score(*pair) for pair in measurements[route]]

    baseline = table["baseline"]
    require(baseline == "cpu/paged", "unexpected reference")
    control = costs(baseline)
    admitted = {}
    for entry in table["identity"]["routes"]:
        name = entry["id"]
        if name not in measurements or name == baseline:
            continue
        candidate = costs(name)
        savings = [(a - b) / a for a, b in zip(control, candidate, strict=True)]
        effect = median(savings)
        noise = median(abs(s - effect) for s in savings)
        if (
            median(candidate) < median(control) * 0.97
            and effect > max(0.03, noise)
            and sum(s > 0 for s in savings) > len(savings) // 2
        ):
            admitted[name] = median(candidate)
    expected = min(admitted, key=admitted.get, default=baseline)
    latency, energy = zip(*measurements[expected])
    require(
        decision["requested"] == goal
        and not decision["switched"]
        and decision["route"] == expected
        and math.isclose(decision["estimatedMS"], median(latency), rel_tol=1e-10)
        and math.isclose(decision["estimatedMJ"], median(energy), rel_tol=1e-10),
        "reloaded choice differs from paired calibration",
    )


def audit(out):
    def success(name):
        guard = load(out / (name + "-guard.json"))
        require(guard["rc"] == 0 and not guard["reason"], "worker failed")

    success("calibration")
    proof = load(out / "indexed.json")
    table = load(out / "plan.json")["table"]
    rows = table["observations"]
    expected = [(n, r, name) for n in LENGTHS for r in range(3) for name in (routes(n)[r:] + routes(n)[:r])]
    require(
        digest(out / "plan.json") == proof["plan"]
        and table["identity"]["model"] == proof["pin"]
        and table["rounds"] == 3
        and not table["failures"]
        and not table.get("rejections")
        and len(expected) == len(rows)
        and load(out / "samples.json") == cases(),
        "changed enrollment",
    )
    power = Meter(out / "power.jsonl")
    samples, warmed, calls, checks = 0, 0, 0, 0
    curves, selected, report = {}, {}, []
    sequences = {}
    for (n, r, name), row in zip(expected, rows):
        t = row["timing"]
        total = row["ms"] * row["requestCount"]
        require(
            row["request"] == {"phase": "generation", "shape": [n], "expectedSteps": COUNT - 1}
            and row["route"] == name
            and row["round"] == r
            and row["correct"]
            and t["warmMS"] >= 450
            and t["warmups"] >= 12
            and total >= 2000
            and row["requestCount"] % 2 == 0
            and abs(total - 1000 * (t["end"] - t["start"])) <= 20
            and row["sequence"] == sequences.setdefault((n, r), row["sequence"]),
            "bad request window",
        )
        segment = power.range(t["start"], t["end"])
        require(
            segment["samples"] == row["samples"]
            and math.isclose(segment["chip"] * row["ms"], row["mj"], rel_tol=1e-8),
            "power mismatch",
        )
        samples += row["samples"]
        calls += row["requestCount"]
        warmed += t["warmups"]
        curves.setdefault(n, {}).setdefault(name, []).append((row["ms"], row["mj"]))
        report.append(
            {
                "length": n,
                "round": r,
                "route": name,
                "requests": row["requestCount"],
                "ms": row["ms"],
                "mj": row["mj"],
                **segment,
            }
        )
    for n in LENGTHS:
        selected[n] = {}
        for i, member in enumerate(routes(n) + list(GOALS)):
            tag = f"n{n}-{i}"
            success(tag)
            actual = load(out / (tag + ".json"))
            decision = actual["receipt"]["decision"]
            require(
                actual["model"] == proof["pin"]
                and actual["tokenDigest"] == proof["reference"][str(n)]
                and actual["tokens"] == COUNT
                and actual["route"] == decision["route"]
                and actual["route"] in routes(n)
                and actual["receipt"]["request"]
                == {"phase": "generation", "shape": [n], "expectedSteps": COUNT - 1},
                "different token sequence or request",
            )
            if member in GOALS:
                require(decision["calibrated"] and decision["objective"] == member, "incorrect objective")
                check_choice(table, curves[n], member, decision)
                selected[n][member] = actual["route"]
            else:
                require(actual["route"] == member and not decision["calibrated"], "unrequested route")
            checks += 1
        curves[n] = {
            key: {"ms": statistics.median(t), "mj": statistics.median(j)}
            for key, series in curves[n].items()
            for t, j in [zip(*series)]
        }
    with (out / "windows.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    store(
        out / "audit.json",
        {
            "windows": len(rows),
            "calibration": calls,
            "warmups": warmed,
            "samples": samples,
            "checks": checks,
            "choices": selected,
            "medians": curves,
        },
    )
    print("Validated", checks, "held-out requests and", len(rows), "calibration windows", selected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    for arg in ("binary", "fixtures", "work", "model"):
        cli.add_argument("--" + arg, type=Path)
    cli.add_argument("--audit", action="store_true")
    options = cli.parse_args()
    if options.audit:
        audit(options.output)
    else:
        if not (options.binary and options.fixtures and options.work):
            cli.error("specify --binary, --fixtures and --work")
        with exclusive():
            run(options)
