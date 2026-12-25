"""One child per device/graph/round. The parent holds the system-wide lock."""
import asyncio
import json
import math
import os
import resource
import statistics
import sys
import time

from .validate import check, prepare, vectors
from .reference import inputs


async def window(call):
    start = time.perf_counter()
    warm = 0
    while warm < 12 or time.perf_counter() - start < .45:
        await call()
        warm += 1
    latency = []
    wall = time.time()
    start = time.perf_counter()
    while time.perf_counter() - start < 2:
        t = time.perf_counter()
        await call()
        latency.append((time.perf_counter() - t) * 1000)
    end = time.time()
    return dict(start=wall, end=end, count=len(latency), warm=warm, ms=statistics.fmean(latency),
                p95=sorted(latency)[math.ceil(.95 * len(latency)) - 1])


async def calls(model, n, seed, phases):
    if "encode" in phases:
        x = inputs(n, seed)
        yield "encode", lambda: model(x)
        return
    prompt, tokens = vectors(n, seed)
    session = model.session()

    async def sequence(count):
        # Rewind logical length. All suffix slots are masked until overwritten.
        session.position = 0
        for token in tokens[:count]:
            await session.decode(token)

    for phase in phases:
        if phase == "prefill":
            yield phase, lambda: session.prefill(prompt)
        elif phase in ("decode", "chain16"):
            await session.prefill(prompt)
            yield phase, lambda: sequence(1 if phase == "decode" else 16)
        else:
            steps = int(phase.removeprefix("request"))
            yield phase, lambda: model.session().request(prompt, tokens[:steps])


async def run(job):
    n, seed = job["length"], job["seed"]
    device, kind = job["candidate"].split("/")
    timing = {} if job.get("ablate") else None
    model, origin, recovered = await prepare(n, kind, device, timing,
                                             long_context=job.get("long_context", False),
                                             invalidate_ane_cache=job.get("invalidate_ane_cache", False))
    # Each worker reopens the model. Check its own outputs before timing.
    errors = await check(model, n, seed)
    rows = []
    if job["mode"] != "validate":
        async for phase, call in calls(model, n, seed, job["phases"]):
            rows.append(dict(phase=phase, load_avg=os.getloadavg()[0], **await window(call)))
    if timing is not None:
        for row in rows:
            row.update(timing, process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return dict(errors=errors, cache=origin, recovered=recovered, rows=rows)


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run(json.loads(sys.argv[1])))), flush=True)
