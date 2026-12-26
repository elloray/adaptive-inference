"""Exercise unqualified graphs in one Swift Testing child per preference and attempt."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from fixtures import asset_hash


def run_case(args, selector, attempt):
    kind, device = selector.split(":")
    if not kind.isalnum() and kind not in ("split_heads", "split_channels"):
        raise ValueError("invalid or prohibited variant")
    if device not in ("gpu", "ane", "cpu", "system") or (kind == "slice" and device != "gpu"):
        raise ValueError("native dynamic slice updates require GPU preference")
    asset = args.fixtures / (kind + ".aimodel")
    try:
        digest = asset_hash(asset)
    except (ValueError, OSError) as exc:
        record = {
            "kind": kind,
            "device": device,
            "attempt": attempt,
            "length": args.length,
            "status": "invalid asset",
            "reason": str(exc),
            "exitCode": None,
        }
        with (args.out / "attempts.jsonl").open("a") as out:
            out.write(json.dumps(record, sort_keys=True) + "\n")
        print(record, flush=True)
        return False
    prefix = args.out / f"{kind}-{device}-{attempt}"
    path = prefix.with_suffix(".json")
    if path.exists():
        raise FileExistsError(path)
    env = dict(
        os.environ,
        ADAPTIVE_VARIANT=kind,
        ADAPTIVE_VARIANT_DEVICE=device,
        ADAPTIVE_VARIANT_DIR=str(args.fixtures.resolve()),
        ADAPTIVE_VARIANT_LENGTH=str(args.length),
        ADAPTIVE_VARIANT_REPORT=str(path.resolve()),
    )
    env.pop("ADAPTIVE_PRIME", None)
    if args.prime:
        env["ADAPTIVE_PRIME"] = str(args.prime.resolve())
    command = [
        "swift",
        "test",
        "--disable-sandbox",
        "-c",
        "release",
        "--skip-build",
        "--no-parallel",
        "--scratch-path",
        str(args.build),
        "--filter",
        "isolatedVariant",
    ]
    if args.cache:
        command += ["--cache-path", str(args.cache)]
    log = prefix.with_suffix(".log")
    with log.open("xb") as f:
        start = time.monotonic()
        child = subprocess.Popen(
            command, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            rc = child.wait(timeout=args.timeout)
            outcome = "passed" if rc == 0 and path.is_file() else ("signal" if rc < 0 else "failed")
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                rc = child.wait(3)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                rc = child.wait()
            outcome = "timeout"
        elapsed = time.monotonic() - start
    row = {
        "kind": kind,
        "device": device,
        "attempt": attempt,
        "status": outcome,
        "seconds": elapsed,
        "exitCode": rc,
        "length": args.length,
        "repair": bool(args.prime),
        "asset": digest,
    }
    if outcome == "passed" and digest != asset_hash(asset):
        row["status"] = outcome = "asset changed"
    if outcome == "passed":
        data = json.loads(path.read_text())
        if not (data["name"] == kind and data["preference"] == device and data["length"] == args.length):
            raise ValueError("worker identity mismatch")
        row.update(
            worst=max(data["errors"] + data["cacheErrors"]),
            loadMS=data["loadMS"],
            checks=len(data["errors"]),
            source=data["specialization"],
            recovered=data["recovered"],
        )
    with (args.out / "attempts.jsonl").open("a") as out:
        out.write(json.dumps(row, sort_keys=True) + "\n")
    print(row, flush=True)
    return outcome == "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("length", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("cases", nargs="+", help="e.g. original:ane heads:gpu gated:ane slice:gpu")
    parser.add_argument("--build", type=Path, default=Path(".build"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--prime", type=Path, help="trusted adaptive-inference executable")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.repeat < 1:
        raise ValueError("positive repeat count required")
    with open("/tmp/ane-optimization-benchmark.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        passed = [run_case(args, case, i) for i in range(args.repeat) for case in args.cases]
    if not all(passed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
