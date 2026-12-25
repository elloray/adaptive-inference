"""Check recovery on existing experiment assets without issuing a request until load succeeds."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .benchmark import write
from .power import exclusive


def _missing_asset(*_):
    raise RuntimeError("expected a previously committed experiment asset")


async def check_one(kind, length, scratch, via_compile, *, invalidate_ane_cache=False):
    if kind == "slice":
        raise ValueError("unsafe ANE preference for slice_update")
    from adaptive_apple.runtime import Runtime
    from .graphs import graph, options, entry_name, ENCODERS
    from .session import Decoder
    from .validate import check

    base = Runtime(device="ane")
    spec = graph(length, kind)
    spec.builder = _missing_asset  # A diagnostic must not turn a miss into a fresh build.
    g, flags = spec.freeze(), options(kind, long_context=True)
    asset, source = await base.compile_without_load(g, options=flags)
    info = dict(kind=kind, source=source, mode="compile" if via_compile else "load")
    if source != "disk":
        raise RuntimeError("expected a previously committed experiment asset")
    try:
        await base.load(asset)
    except RuntimeError as err:
        info["before"] = str(err)
    else:
        info["before"] = "ok"
    policy = dict(invalidate_ane_cache=True) if invalidate_ane_cache else dict(recovery_dir=scratch)
    j = Runtime(device="ane", **policy)
    start = time.monotonic()
    if via_compile:
        k, info["compile_source"] = await j.compile(g, options=flags)
    else:
        k = await j.load(asset)
    info["open_ms"] = 1000*(time.monotonic()-start)
    info["recovery"] = j.load_recovery(k)
    if kind in ENCODERS:
        entry = entry_name(length, kind)
        j.require(k, entry)

        async def run(x):
            return (await j.launch(k, {"x": x}, entry=entry))["y"]
        model = run
    else:
        j.require(k, "prefill", "decode")
        model = Decoder(j, k, length, kind, host_steps=True)
    errors = await check(model, length, 1234)
    info.update(max_error=max(errors), checks=len(errors))
    return info


def main(args):
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    data = []
    with exclusive():
        for i, kind in enumerate(args.variants):
            if min(shutil.disk_usage(x).free for x in (out.parent, "/")) < 2*1024**3:
                raise RuntimeError("low disk space")
            cmd = [sys.executable, "-m", "adaptive_apple.benchmarks.recovery_check", str(out), str(args.length),
                   kind, "--worker"]
            if i % 2:
                cmd.append("--compile")
            if args.invalidate_ane_cache:
                cmd.append("--invalidate-ane-cache")
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=145)
                row = (json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else
                       dict(kind=kind, exit=p.returncode, error=p.stderr[-1900:]))
            except (subprocess.TimeoutExpired, ValueError, IndexError) as err:
                row = dict(kind=kind, error=str(err))
            print(row, flush=True)
            data.append(row)
            write(out, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("length", type=int)
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--invalidate-ane-cache", action="store_true")
    args = parser.parse_args()
    if args.worker:
        row = asyncio.run(check_one(args.variants[0], args.length, args.out.parent, args.compile,
                                    invalidate_ane_cache=args.invalidate_ane_cache))
        print(json.dumps(row))
    else:
        main(args)
