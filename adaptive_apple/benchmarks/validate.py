"""Run each variant in a separate worker, never probe ANE slice_update."""
import argparse
import asyncio
import json
import time

import numpy as np

from adaptive_apple.runtime import Runtime
from .graphs import graph, ENCODERS, entry_name, options
from .reference import inputs, forward, error, projected_cache, cache_error
from .session import Decoder


async def prepare(n, kind, device, timing=None, *, long_context=False, invalidate_ane_cache=False):
    if kind == "slice" and device != "gpu":
        raise ValueError("unsafe preference for slice_update")
    policy = {"invalidate_ane_cache": True} if invalidate_ane_cache else {}
    jit = Runtime(device=device, **policy)
    if timing is None:
        kernel, origin = await jit.compile(graph(n, kind), options=options(kind, long_context))
    else:
        start = time.perf_counter()
        g = graph(n, kind).freeze()
        frozen = time.perf_counter()
        path, origin = await jit.compile_without_load(g, options=options(kind, long_context))
        written = time.perf_counter()
        kernel = await jit.load(path)
        loaded = time.perf_counter()
        timing.update(setup_ms=(frozen-start)*1000, asset_ms=(written-frozen)*1000,
                      load_ms=(loaded-written)*1000, entry_errors=jit.entry_errors(kernel),
                      asset_bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()))
        if kind in ENCODERS:
            host = inputs(n, 172)
            t = time.perf_counter()
            binding = jit.bind(kernel, {"x": host}, entry=entry_name(n, kind))["x"]
            bound = time.perf_counter()
            await jit.launch(kernel, {"x": binding.value}, entry=entry_name(n, kind))
            timing.update(binding_ms=(bound-t)*1000, first_ms=(time.perf_counter()-bound)*1000)
        else:
            decoder = Decoder(jit, kernel, n, kind, host_steps=True)
            prompt, tokens = vectors(n, 172)
            session = decoder.session()
            t = time.perf_counter()
            await session.prefill(prompt)
            mid = time.perf_counter()
            await session.decode(tokens[0])
            timing.update(first_prefill_ms=(mid-t)*1000, first_decode_ms=(time.perf_counter()-mid)*1000)
    recovered = jit.load_recovery(kernel) is not None
    if kind in ENCODERS:
        async def run(x):
            return (await jit.launch(kernel, {"x": x}, entry=entry_name(n, kind)))["y"]
        return run, origin, recovered
    return Decoder(jit, kernel, n, kind, host_steps=timing is not None), origin, recovered


def vectors(n, seed):
    data = inputs(n + 16, seed)
    return np.ascontiguousarray(data[..., :n]), [
        np.ascontiguousarray(data[..., i:i+1]) for i in range(n, n + 16)]


async def check(model, n, seed):
    if not isinstance(model, Decoder):
        x = inputs(n, seed)
        return [error(await model(x), forward(x))]
    a, b = model.session(), model.session()
    p, t = vectors(n, seed)
    other, u = vectors(n, seed + 1)
    ref = forward(np.concatenate([p, *t], axis=3), causal=True)
    ref_b = forward(np.concatenate([other, *u[:2]], axis=3), causal=True)
    errors = [error(await a.prefill(p), ref[..., :n]), error(await b.prefill(other), ref_b[..., :n])]
    pa = projected_cache(np.concatenate([p, *t], axis=3))
    pb = projected_cache(np.concatenate([other, *u[:2]], axis=3))
    errors[0] = max(errors[0], cache_error(a, pa, n))
    errors[1] = max(errors[1], cache_error(b, pb, n))
    for i, x in enumerate(t):
        pos = n + i
        errors.append(error(await a.decode(x), ref[..., pos:pos+1]))
        errors[-1] = max(errors[-1], cache_error(a, pa, pos+1))
        if i < 2:
            errors.append(error(await b.decode(u[i]), ref_b[..., pos:pos+1]))
            errors[-1] = max(errors[-1], cache_error(b, pb, pos+1))
    for bad in (a.decode(t[0]), a.prefill(p.astype(np.float32)), a.prefill(t[0]), a.request(p, []),
                a.request(p, t + t)):
        try:
            await bad
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    a.reset()
    try:
        await a.decode(t[0])
    except ValueError:
        pass
    else:
        raise AssertionError("decode without prefill")
    await b.prefill(p)
    errors.append(error(await b.decode(t[0]), ref[..., n:n+1]))
    errors[-1] = max(errors[-1], cache_error(b, pa, n+1))
    return errors


async def main(n, kind, device, seed, *, invalidate_ane_cache=False):
    model, origin, recovered = await prepare(n, kind, device, invalidate_ane_cache=invalidate_ane_cache)
    errors = await check(model, n, seed)
    print(json.dumps(dict(device=device, variant=kind, length=n, cache=origin,
                          recovered=recovered, seed=seed, errors=errors, max_error=max(errors))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("kind")
    parser.add_argument("device", choices=("auto", "default", "cpu", "gpu", "ane"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--invalidate-ane-cache", action="store_true")
    asyncio.run(main(**vars(parser.parse_args())))
