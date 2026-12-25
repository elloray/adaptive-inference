"""Reopen the same verified asset in isolated processes, with and without a used SDK home."""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .benchmark import write
from .power import exclusive


def worker(path, device, reverse):
    from coreai import runtime as rt
    from adaptive_apple.coreai import specialization_options, verify_asset

    info = verify_asset(path)
    options = specialization_options(device)
    result = dict(entries=[], pid=os.getpid(), device=device)
    with (path / ".committed").open("rb") as marker:
        fcntl.flock(marker, fcntl.LOCK_EX)
        begin = time.monotonic()
        try:
            model = asyncio.run(rt.AIModel.load(path / "model.aimodel", options))
        except Exception as exc:
            return dict(**result, model_error=str(exc))
        result["open_ms"] = 1000*(time.monotonic()-begin)
        loaded = []
        for name in sorted(info["entries"], reverse=reverse):
            start = time.monotonic()
            data = dict(name=name)
            try:
                loaded.append(model.load_function(name))
            except Exception as exc:
                data.update(error=str(exc), exception=type(exc).__name__)
            data["ms"] = 1000*(time.monotonic()-start)
            result["entries"].append(data)
    return result


def events(pid):
    # Only the probe's own process, only messages concerning runtime loading failures.
    predicate = (f"processID == {int(pid)} AND (eventMessage CONTAINS[c] 'error' OR "
                 "eventMessage CONTAINS[c] 'failed' OR eventMessage CONTAINS[c] 'memory')")
    try:
        log = subprocess.run(["/usr/bin/log", "show", "--last", "20s", "--style", "compact",
                              "--predicate", predicate], capture_output=True, text=True, timeout=12)
        return (log.stdout or log.stderr)[-3500:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def attempt(path, out, i, label, home, device, reverse=False):
    if min(shutil.disk_usage(x).free for x in (out, "/")) < 2*1024**3:
        raise RuntimeError("low disk space")
    env = dict(os.environ, HOME=str(home), CFFIXED_USER_HOME=str(home),
               XDG_CACHE_HOME=str(home / ".cache"))
    cmd = [sys.executable, "-m", "adaptive_apple.benchmarks.load_probe", str(path),
           "--worker", device]
    if reverse:
        cmd.append("--reverse")
    row = dict(round=i, home=label, device=device, timestamp=time.time())
    row["swap"] = subprocess.getoutput("sysctl -n vm.swapusage")
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=75)
        row["exit_code"] = p.returncode
        if p.returncode:
            row["failure"] = p.stderr[-1200:]
        else:
            row.update(json.loads(p.stdout.splitlines()[-1]))
            if row.get("model_error") or any("error" in r for r in row["entries"]):
                row["local_log"] = events(row["pid"])
    except (subprocess.TimeoutExpired, IndexError, ValueError) as exc:
        row["failure"] = str(exc)
    return row


def compare(paths, used, out):
    """Separate an ordinary reopen, an unrelated model and a matching specialization."""
    out.mkdir(parents=True, exist_ok=False)
    data = dict(rows=[])
    with exclusive():
        for i, path in enumerate(paths):
            # Never compile a later test asset in advance during its control phase.
            controls = [("original", path, used), ("repeat", path, used),
                        ("unrelated", paths[-1], out / f"control-{i}"),
                        ("after-unrelated", path, used), ("fresh", path, out / f"fresh-{i}"),
                        ("reopen", path, used), ("confirm", path, used)]
            if path == paths[-1]:
                break
            for label, asset, home in controls:
                if home != used:
                    (home / "Library/Caches").mkdir(parents=True)
                row = attempt(asset, out, i, label, home, "ane")
                row["asset"] = asset.name
                print(i, label, row.get("entries", row.get("failure")), flush=True)
                data["rows"].append(row)
                write(out / "load.json", data)


def probe(path, used, out):
    out.mkdir(parents=True, exist_ok=False)
    fresh = out / "new-home"
    (fresh / "Library/Caches").mkdir(parents=True)
    data = dict(asset=path.name, rows=[])
    with exclusive():
        for i in range(3):
            order = [("used", used), ("new", fresh)]
            if i % 2:
                order.reverse()
            for device in ("ane", "gpu", "default"):
                for label, home in order:
                    row = attempt(path, out, i, label, home, device, reverse=i % 2)
                    print(i, device, label, row.get("entries", row.get("failure")), flush=True)
                    data["rows"].append(row)
                    write(out / "load.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", type=Path)
    p.add_argument("--used-home", type=Path)
    p.add_argument("--controls", type=Path, nargs="+", help="more test assets, last is unrelated control")
    p.add_argument("--out", type=Path)
    p.add_argument("--worker", choices=("ane", "gpu", "cpu", "default"))
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.worker:
        print(json.dumps(worker(args.asset, args.worker, args.reverse)))
    elif args.used_home and args.used_home.is_dir() and args.out:
        if args.controls:
            paths = [args.asset.resolve()] + [x.resolve() for x in args.controls]
            if len(set(paths)) != len(paths):
                p.error("provide distinct assets")
            compare(paths, args.used_home.resolve(), args.out.resolve())
        else:
            probe(args.asset.resolve(), args.used_home.resolve(), args.out.resolve())
    else:
        p.error("provide an existing experiment --used-home and a new --out")
