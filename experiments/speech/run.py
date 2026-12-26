"""Run the optional speech experiment from a release build, under a single host lock."""

import argparse
import os
import subprocess
from pathlib import Path

from host import environment, exclusive, load, meter, run_guarded, store
from protocol import checked_windows, fit, partition, qualify, schedule


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("probe", "training", "evaluation", "all"))
    cli.add_argument("--binary", required=True, type=Path)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--audio", required=True, type=Path)
    cli.add_argument("--manifest", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--decoder", choices=("system", "ane", "gpu", "cpu"), required=True)
    args = cli.parse_args()
    for name in ("binary", "model", "audio", "manifest", "output"):
        setattr(args, name, getattr(args, name).resolve())
    return args


def run(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    os.chdir(out)
    info = environment()
    store(out / (args.phase + "-environment.json"), info)
    split = partition(load(args.manifest))
    if (out / "split.json").exists() and split != load(out / "split.json"):
        raise ValueError("input set changed")
    store(out / "split.json", split)
    baseline = f"system/{args.decoder}/greedy"

    def worker(phase, devices, spec=None):
        command = [
            args.binary,
            "batch" if spec else "probe",
            args.model,
            args.pin,
            args.audio,
            args.manifest,
            out / f"{phase}.json",
            args.decoder,
            ",".join(devices),
        ]
        if spec is not None:
            filename = out / (phase + "-schedule.json")
            store(filename, spec)
            command.append(filename)
        print(f"Starting {phase} with {len(devices)} encoders", flush=True)
        if spec is None:
            run_guarded(out, phase, command)
        else:
            with meter(out, phase + "-power"):
                run_guarded(
                    out,
                    phase,
                    command,
                    max_rss=3200 if args.decoder == "ane" else 7550,
                    max_swap=1200 if args.decoder == "ane" else 4200,
                )
        print(f"Finished {phase}", flush=True)

    if args.phase in ("probe", "all"):
        worker("probe", ["ane", "system", "gpu", "cpu"])
    probe = load(out / "probe.json")
    guard = load(out / "probe-guard.json")
    if probe["model"] != args.pin or guard["rc"] != 0 or guard["reason"]:
        raise ValueError("incorrect model or aborted qualification")
    eligible, failures, reference = qualify(probe, split, baseline)
    store(out / "qualification.json", {"eligible": eligible, "failures": failures, "baseline": baseline})
    encoders = sorted({k.partition("/")[0] for k in eligible})

    if args.phase in ("training", "all"):
        worker("training", encoders, schedule(split, baseline, eligible))
        manual = fit(out, split, baseline, dict(failures), reference)
        with (out / "fit.log").open("xb") as log:
            subprocess.run(
                [args.binary, "fit", out / "observations.json", out / "plan.json"],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print((out / "fit.log").read_text(), flush=True)
    if args.phase in ("evaluation", "all"):
        manual = load(out / "fixed.json")["choices"]
        spec = schedule(split, baseline, eligible, manual, "plan.json")
        worker("evaluation", encoders, spec)
        import hashlib

        evaluation = load(out / "evaluation.json")
        if evaluation["planDigest"] != hashlib.sha256((out / "plan.json").read_bytes()).hexdigest():
            raise ValueError("not using the measured plan")
        checked = list(checked_windows(out, "evaluation", reference))
        mismatch = sum(len(bad) for _, _, bad in checked)
        print(f"{len(checked)} paired windows, {mismatch} different outputs")
        if mismatch:
            raise ValueError("independent accuracy gate failed, retain raw measurements")


if __name__ == "__main__":
    with exclusive():
        run(parse())
