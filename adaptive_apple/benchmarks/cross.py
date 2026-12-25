"""Cross-attention with source projections shared only inside one explicit request."""
from pathlib import Path
import hashlib

import numpy as np

from adaptive_apple.coreai import Graph, Runtime
from adaptive_apple import attention, reuse
from . import graphs
from .reference import error


def build(spec, weights, flags):
    from coreai import authoring as ai
    plan = attention.AttentionPlan(**flags)
    tensor = graphs.tensor
    dims = (plan.batch, plan.heads * plan.dim, 1, plan.keys)
    qdims = (*dims[:3], plan.queries)
    with ai.Module.create() as module:
        @ai.graph
        def project(source: tensor(dims)) -> tuple[tensor(dims, "k"), tensor(dims, "v")]:
            return graphs.conv(source, weights["k"]), graphs.conv(source, weights["v"])

        @ai.graph
        def attend(query: tensor(qdims), k: tensor(dims), v: tensor(dims),
                   mask: tensor((plan.batch, plan.keys, plan.queries))) -> tensor(qdims, "y"):
            return plan.build(query, k, v, mask=mask)
    return module


def reference(q, x, mask, weights, plan):
    def heads(a):
        return a.reshape(plan.batch, -1, plan.heads, plan.dim).transpose(0, 2, 1, 3)

    x = x[:, :, 0].transpose(0, 2, 1).astype(np.float32)
    k, v = [heads(x @ weights[key].astype(np.float32).T) for key in ("k", "v")]
    query = heads(q[:, :, 0].transpose(0, 2, 1).astype(np.float32))
    scores = query @ k.swapaxes(-1, -2) / np.sqrt(np.float32(plan.dim))
    scores += mask.transpose(0, 2, 1)[:, None]
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return ((p / p.sum(axis=-1, keepdims=True)) @ v).transpose(0, 1, 3, 2).reshape(q.shape)


async def check():
    rng = np.random.default_rng(907)
    plan = attention.AttentionPlan(2, 3, 16, 129, 97, 128)
    channels = plan.heads * plan.dim
    dims = (plan.batch, channels, 1, plan.keys)
    weights = {key: (rng.standard_normal((channels, channels)) / np.sqrt(channels)).astype(np.float16)
               for key in ("k", "v")}
    deps = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path(graphs.__file__), Path(attention.__file__)]}
    g = Graph("cross", build, deps, {"source": dict(shape=dims, dtype="float16")},
              {"project": {}, "attend": {}}, weights).freeze()
    j = Runtime(device="ane")
    k, _ = await j.compile(g, options=vars(plan))
    revision = str(k.path) + k.device
    scopes = [reuse.RequestScope(), reuse.RequestScope()]
    sources = {}
    calls, errors = 0, []

    async def project(args):
        nonlocal calls
        calls += 1
        return await j.launch(k, args, entry="project")

    for i, index in enumerate((0, 1, 0, 1, 0, 1, 0)):
        scope = scopes[index]
        if i in (0, 1, 4):
            sources[index] = rng.standard_normal(dims).astype(np.float16)
            scope.bind("source", sources[index])
        features = await scope.pure("project", revision, ["source"], project)
        q = rng.standard_normal((*dims[:3], plan.queries)).astype(np.float16)
        mask = rng.integers(0, 5, (plan.batch, plan.keys, plan.queries)) == 1
        mask[:, 0] = False
        mask = np.where(mask, -1e4, 0).astype(np.float16)
        out = await j.launch(k, dict(query=q, mask=mask, **features), entry="attend")
        errors.append(error(out["y"], reference(q, sources[index], mask, weights, plan)))
    if calls != 3:
        raise AssertionError(f"expected three projections, saw {calls}")
    return dict(plan=vars(plan), projections=calls, errors=errors, max_error=max(errors))
