"""Experimental native KV layouts. Each trial is validated in its own process."""
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from coreai import authoring as ai
import numpy as np

from adaptive_apple.coreai import Runtime
from .graphs import F16, capacity, causal, finish, graph, project, shape, state_compat, tensor
from .power import exclusive
from .session import Decoder, Session, validate
from .validate import check


def build(spec, w, flags):
    n = spec["inputs"]["x"]["shape"][-1]
    cap = capacity(n)
    layout = flags["layout"]
    dims = (12, 64, cap) if layout == "heads" else shape(cap)
    cache = tensor(dims)
    k_out, v_out = tensor(dims, "next_k"), tensor(dims, "next_v")

    def initialize(old, projected):
        tail = ai.slice_(ai.reshape(old, list(shape(cap))), [0, 0, 0, n],
                         list(shape(cap)), [1] * 4)
        return ai.reshape(ai.concat(3, [projected, tail]), list(dims))

    with ai.Module.create() as module:
        @ai.graph
        def prefill(x: tensor(shape(n)), k: cache, v: cache
                    ) -> tuple[tensor(shape(n), "y"), k_out, v_out]:
            y, new_k, new_v = causal(x, w, n)
            return y, initialize(k, new_k), initialize(v, new_v)

        @ai.graph
        def decode(x: tensor(shape(1)), k: cache, v: cache, mask: tensor((1, cap+1, 1)),
                   slot: tensor((1, 1, 1, cap))) -> tuple[tensor(shape(1), "y"), k_out, v_out]:
            q, current_k, current_v = project(x, w)

            def append(old, current):
                return ai.concat(2, [ai.reshape(old, [12, 64, cap]), ai.reshape(current, [12, 64, 1])])

            def update(old, current):
                by_channel = ai.reshape(old, list(shape(cap)))
                keep = ai.broadcasting_mul(by_channel, ai.broadcasting_sub(F16(1), slot))
                return ai.reshape(ai.add(keep, ai.broadcasting_mul(current, slot)), list(dims))

            query = ai.broadcasting_mul(ai.reshape(q, [12, 64, 1]), F16(1/8))
            scores = ai.reduce_sum(ai.broadcasting_mul(append(k, current_k), query), [1])
            probs = ai.softmax(ai.broadcasting_add(scores, ai.reshape(mask, [1, 1, cap+1])), 2)
            result = ai.reduce_sum(ai.broadcasting_mul(append(v, current_v), probs), [2])
            y = finish(x, ai.reshape(result, list(shape(1))), w)
            return y, update(k, current_k), update(v, current_v)

        for fn in (prefill, decode):
            state_compat.bind(fn, 1, "next_k")
            state_compat.bind(fn, 2, "next_v")
    return module


class SplitSession(Session):
    async def _prefill(self, prompt):
        validate(prompt, self.model.n)
        self.position = None
        self.kv = {k: self.model.jit.tensor(np.zeros(self.model.dims, F16)) for k in ("k", "v")}
        y = await self._call("prefill", {"x": prompt})
        self.position = 0
        return y

    async def _call(self, entry, args):
        return (await self.model.jit.launch(self.model.kernel, args, entry=entry, state=self.kv))["y"]


class SplitDecoder(Decoder):
    def session(self):
        return SplitSession(self)


async def probe(layout, n):
    g = graph(n, "gated")
    g.builder = build
    g.dependencies["layouts"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dims = (12, 64, capacity(n)) if layout == "heads" else shape(capacity(n))
    g.entries = {e: {key: ["float16", *dims] for key in ("k", "v")} for e in g.entries}
    jit = Runtime(device="ane")
    kernel, _ = await jit.compile(g, options=dict(layout=layout))
    model = SplitDecoder(jit, kernel, n, "gated")
    model.dims = dims
    return await check(model, n, 907)


def run_trials(out, n):
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with exclusive():
        for layout in ("heads", "channels"):
            cmd = [sys.executable, "-m", "adaptive_apple.benchmarks.layouts", layout, str(n)]
            record = dict(layout=layout, length=n, device="ane")
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=150)
                record.update(exit_code=p.returncode, stderr=p.stderr[-2000:])
                if p.returncode == 0:
                    record["errors"] = json.loads(p.stdout)
            except subprocess.TimeoutExpired:
                record.update(exit_code=None, stderr="timeout")
            records.append(record)
            (out / "layouts.json").write_text(json.dumps(records, indent=2))
    print(records)


if __name__ == "__main__":
    if sys.argv[1] in ("heads", "channels"):
        print(json.dumps(asyncio.run(probe(sys.argv[1], int(sys.argv[2])))))
    else:
        run_trials(Path(sys.argv[1]), int(sys.argv[2]))
