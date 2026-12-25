"""Model-free concurrency checks for the benchmark session protocol."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest


def test_request_cannot_be_interleaved_with_another_prompt():
    pytest.importorskip("adaptive_apple.coreai")
    pytest.importorskip("coreai")
    from adaptive_apple.benchmarks.session import Decoder, shape

    async def check():
        trace = []

        class Fake:
            async def launch(self, kernel, args, *, entry, state):
                x = args["x"]
                trace.append((entry, int(x.flat[0])))
                await asyncio.sleep(0)
                return {"y": SimpleNamespace(numpy=lambda: x)}

        session = Decoder(Fake(), None, 2, "full").session()
        prompts = [np.full(shape(2), n, np.float16) for n in (1, 2)]
        tokens = [np.zeros(shape(1), np.float16)] * 2
        await asyncio.gather(*(session.request(p, tokens) for p in prompts))
        assert trace == [(phase, n) for n in (1, 2) for phase in ("prefill", "decode", "decode")]
        assert session.position == 2

    asyncio.run(asyncio.wait_for(check(), timeout=5))


def test_worker_checks_each_load_even_if_a_previous_error_was_supplied(monkeypatch):
    pytest.importorskip("adaptive_apple.coreai")
    pytest.importorskip("coreai")
    from adaptive_apple.benchmarks import measure

    async def prepare(*args, **kwargs):
        return object(), "disk", False

    async def check(*args):
        raise ValueError("invalid reloaded output")

    monkeypatch.setattr(measure, "prepare", prepare)
    monkeypatch.setattr(measure, "check", check)
    with pytest.raises(ValueError, match="invalid reloaded output"):
        asyncio.run(measure.run(dict(length=32, seed=7, candidate="ane/original",
                                     mode="validate", errors=[.001])))
