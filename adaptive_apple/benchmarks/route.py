"""One real request using the plan for this host and prompt shape."""
import argparse
import asyncio
import json
from pathlib import Path

from adaptive_apple.routing import Router, GOALS, DEVICES, valid
from .benchmark import candidates, check_evaluation_seed, context, environment
from .graphs import graph, entry_name, options
from .reference import error, forward, inputs
from .session import Decoder
from .validate import vectors


def verified(out, ctx, phase):
    """Use evaluation only as a veto, never re-rank by its measurements."""
    path = out / f"evaluate-{ctx['task']}-{ctx['length']}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data["context"] != ctx or not data["complete"] or data["mode"] != "evaluate":
        raise RuntimeError("evaluation incomplete or stale, use matching results")
    check_evaluation_seed(out, ctx, data["seed"])
    failed = {x["candidate"] for x in data["failures"]}
    return {name for name, errors in data["errors"].items()
            if name not in failed and errors and all(0 <= x < .005 for x in errors)
            and valid([row for row in data["rows"] if row["candidate"] == name], phase)}


async def run(args):
    n = args.length
    steps = args.steps if args.task == "decoder" else 0
    phase = f"request{steps}" if steps else "encode"
    ctx = context(environment(), args.task, n, args.ablate, args.long_context, args.fresh_workers,
                  args.invalidate_ane_cache)
    key = dict(**ctx, phase=phase, steps=steps)
    router = Router(args.out / "plans", key, candidates(args.task, args.ablate, args.long_context))

    def factory(kind):
        return graph(n, kind), options(kind, args.long_context)

    eligible = verified(args.out, ctx, phase) if router.path.exists() else None
    policy = {"invalidate_ane_cache": True} if args.invalidate_ane_cache else {}
    choice, jit, kernel, origin = await router.compile(
        factory, goal=args.goal, device=args.device, eligible=eligible,
        required=lambda c: ("prefill", "decode") if steps else (entry_name(n, c.variant),),
        **policy)
    if not steps:
        x = inputs(n, 1234)
        y = (await jit.launch(kernel, {"x": x}, entry=entry_name(n, choice.variant)))["y"]
        ref = forward(x)
    else:
        import numpy as np
        prompt, tokens = vectors(n, 1234)
        session = Decoder(jit, kernel, n, choice.variant, host_steps=args.ablate).session()
        y = await session.request(prompt, tokens[:steps])
        ref = forward(np.concatenate([prompt, *tokens[:steps]], axis=3), causal=True)[..., -1:]
    print(json.dumps(dict(**vars(choice), phase=phase, cache=origin,
                          recovered=jit.load_recovery(kernel) is not None, relative_l2=error(y, ref))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("encoder", "decoder"))
    parser.add_argument("length", type=int)
    parser.add_argument("--steps", type=int, default=16, choices=range(1, 17))
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--long-context", action="store_true")
    parser.add_argument("--fresh-workers", action="store_true",
                        help="use plans from isolated workers and open in a private SDK home")
    parser.add_argument("--invalidate-ane-cache", action="store_true",
                        help="use plans calibrated with targeted ANE re-specialization enabled")
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--goal", default="latency", choices=GOALS)
    parser.add_argument("--out", type=Path, default=Path("build/coreai/results"))
    from .power import exclusive
    args = parser.parse_args()
    args.ablate |= args.long_context
    with exclusive():
        if args.fresh_workers:
            # Imports above may already have initialized the runtime in this interpreter.
            import subprocess
            import sys
            import tempfile
            from .benchmark import home_env
            args.out.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.out, prefix="replay-") as home:
                subprocess.run([sys.executable, "-m", "adaptive_apple.benchmarks.replay",
                                json.dumps(vars(args), default=str)], env=home_env(home), check=True)
        else:
            asyncio.run(run(args))
