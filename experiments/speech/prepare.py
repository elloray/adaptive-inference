"""Smoke-test native one-time calibration and plan discovery. Not a new five-arm comparison."""

import argparse
import math
import os
import tempfile
from hashlib import sha256
from pathlib import Path

from host import Meter, environment, exclusive, load, meter, run_guarded, store
from protocol import partition, windows


def validate(out):
    table = load(out / "plan.json")["table"]
    rows = table["observations"]
    samples = Meter(out / "power.jsonl")
    count = 0
    for row in rows:
        t = row["timing"]
        if (
            t["warmMS"] < 450
            or t["warmups"] < 12
            or row["ms"] * row["requestCount"] < 2000
            or not row["correct"]
        ):
            raise ValueError("short window or failed candidate")
        segment = samples.range(t["start"], t["end"])
        if segment["samples"] != row["samples"] or not math.isclose(
            segment["chip"] * row["ms"], row["mj"], rel_tol=1e-8
        ):
            raise ValueError("power mismatch")
        if abs(row["ms"] * row["requestCount"] - (t["end"] - t["start"]) * 1000) > 20:
            raise ValueError("clock mismatch")
        count += row["samples"]
    if table["rounds"] != 3 or table["baseline"] in table["failures"]:
        raise ValueError("bad baseline")
    reference = load(out / "direct.json")
    evidence = load(out / "validation.json")
    for mode in ("performance", "energy"):
        r = load(out / f"{mode}.json")
        d = r["receipt"]["decision"]
        accepted = [x for x in rows if x["route"] == d["route"]]
        if (
            not d["calibrated"]
            or d["objective"] != mode
            or d["route"] in table["failures"]
            or len(accepted) != 3
            or r["tokens"] != reference["tokens"]
            or not evidence["same"][mode]
            or len(reference["tokenDigest"]) != 64
            or r["tokenDigest"] != reference["tokenDigest"]
        ):
            raise ValueError("automatic load did not reproduce a qualified decision")
    result = {
        "samples": count,
        "windows": len(rows),
        "calls": sum(r["requestCount"] for r in rows),
        "performance": load(out / "performance.json")["route"],
        "energy": load(out / "energy.json")["route"],
    }
    store(out / "audit.json", result)
    print(result)


def main(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    store(out / "environment.json", environment())
    files = load(args.manifest)
    split = partition(files)
    # Choose only by duration and group membership. Does not read transcripts.
    order = {
        k: sorted(
            (i for i in v if windows(split["seconds"][i]) == 1), key=lambda i: (split["seconds"][i], i)
        )
        for k, v in split["groups"].items()
    }
    selected = {"examples": order["calibration"], "qualification": order["qualification"]}
    if args.replay_small:
        # Reproduce the original under-coverage without looking at outcomes.
        # This plan stays in a disposable store and must never be shipped.
        selected = {k: v[:2] for k, v in selected.items()}
    heldout = order["evaluation"][0]

    def path(i):
        name = sorted(files)[i]
        p = args.audio.resolve() / name
        if (
            Path(name).name != name
            or p.is_symlink()
            or sha256(p.read_bytes()).hexdigest() != files[name]["sha256"]
        ):
            raise ValueError("invalid test recording")
        return str(p)

    cfg = {key: [path(i) for i in indices] for key, indices in selected.items()}
    store(
        out / "selection.json", {"groups": selected, "heldOut": heldout, "inventory": split["inputDigest"]}
    )
    # Use an empty, isolated plan store. Reuse the normal verified Core AI
    # specializations. No user plans are installed, replaced or purged.
    with tempfile.TemporaryDirectory(dir=args.private) as tmp:
        home = Path(tmp).resolve()
        caches = home / "AdaptiveInference/plans"
        caches.mkdir(parents=True)
        choices = home / "samples.json"
        store(choices, [cfg])
        env = dict(os.environ, ADAPTIVE_PLAN_DIRECTORY=str(caches), PATH="/usr/bin:/bin:/usr/sbin:/sbin")
        for key in ("USE_OS_COREAI", "USE_LOCAL_COREAI", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(key, None)

        def run(name, *tail, capture=False):
            return run_guarded(
                out, name, [args.binary, *tail], env=env, capture=capture, max_rss=3200, max_swap=1200
            )

        with meter(out, "power"):
            run(
                "calibration",
                "calibrate",
                args.model,
                choices,
                "--digest",
                args.pin,
                "--power-file",
                out / "power.jsonl",
            )
        plans = list(caches.glob("*.json"))
        if len(plans) != 1:
            raise ValueError("expected exactly one auto-installed plan")
        (out / "plan.json").write_bytes(plans[0].read_bytes())
        cfg = load(out / "plan.json")["table"]
        decoder = cfg["baseline"].split("/")[1]
        common = ("transcribe", args.model, path(heldout), "--token-fingerprint")
        expected = run(
            "direct",
            *common,
            "--decoder",
            decoder,
            "--mode",
            "direct",
            "--digest",
            args.pin,
            "--report",
            out / "direct.json",
            capture=True,
        )
        if not expected.strip():
            raise ValueError("no text")
        same = {}
        for goal in ("performance", "energy"):
            value = run(goal, *common, "--goal", goal, "--report", out / f"{goal}.json", capture=True)
            same[goal] = value == expected
        store(
            out / "validation.json",
            {"same": same, "model": cfg["identity"]["model"], "suppliedPlanFlag": False},
        )
    validate(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--audit", action="store_true")
    cli.add_argument(
        "--replay-small", action="store_true", help="replay the four-item failure case in isolation"
    )
    for key in ("binary", "audio", "manifest", "model", "private"):
        cli.add_argument("--" + key, type=Path)
    cli.add_argument("--pin")
    args = cli.parse_args()
    if args.audit:
        validate(args.output)
    else:
        if not all([args.binary, args.model, args.audio, args.manifest, args.private, args.pin]):
            cli.error("specify --binary --audio --manifest --model --pin --private")
        with exclusive():
            main(args)
