"""One session owns one model preference and one prompt's mutable buffers."""
import asyncio

import numpy as np

from .graphs import capacity, shape, FIXED, EXPLICIT, split_dims


def validate(x, length):
    if not isinstance(x, np.ndarray) or x.shape != shape(length) or x.dtype != np.float16:
        raise ValueError(f"expected FP16 {shape(length)}")


def controls(n, kind, tensor):
    cap = capacity(n)
    out = []
    for pos in range(n, n + 16):
        mask = np.zeros((1, cap if kind in FIXED else cap + 1, 1), np.float16)
        mask[:, pos + int(kind in FIXED):cap] = -1e4
        args = dict(mask=tensor(mask))
        if kind == "slice":
            args.update(start=tensor(np.int32([0, 0, 0, pos])),
                        end=tensor(np.int32([1, 1536, 1, pos+1])))
        else:
            slot = np.zeros((1, 1, 1, cap), np.float16)
            slot[..., pos] = 1
            args["slot"] = tensor(slot)
        out.append(args)
    return out


class Decoder:
    def __init__(self, jit, kernel, n, kind, *, host_steps=False):
        if kind == "slice" and kernel.device != "gpu":
            raise ValueError("dynamic native slice_update only tested with GPU preference")
        self.jit, self.kernel, self.n, self.kind = jit, kernel, n, kind
        self.host_steps = host_steps
        self.controls = controls(n, kind, jit.tensor) if kind != "full" else None

    def session(self):
        return Session(self)


class Session:
    def __init__(self, decoder):
        self.model = decoder
        self.lock = asyncio.Lock()
        self.reset()

    def reset(self):
        if self.lock.locked():
            raise RuntimeError("session in use")
        self.position = None
        self.history = self.kv = None

    async def prefill(self, prompt):
        async with self.lock:
            return await self._prefill(prompt)

    async def _prefill(self, prompt):
        m = self.model
        validate(prompt, m.n)
        self.position = None
        if m.kind == "full":
            self.history = np.zeros(shape(m.n+16), np.float16)
            self.history[..., :m.n] = prompt
        elif m.kind in ("split_channels", "split_heads"):
            self.kv = {k: m.jit.tensor(np.zeros(split_dims(m.n, m.kind), np.float16))
                       for k in ("k", "v")}
        else:
            self.kv = m.jit.tensor(np.zeros((1, 1536, 1, capacity(m.n)), np.float16))
        result = await self._call("prefill", {"x": prompt})
        self.position = 0
        return result

    async def _call(self, entry, args):
        state = None
        if isinstance(self.kv, dict):
            args.update(self.kv)
        elif self.model.kind in EXPLICIT:
            args["kv"] = self.kv
        elif self.kv is not None:
            state = {"kv": self.kv}
        out = await self.model.jit.launch(self.model.kernel, args, entry=entry, state=state)
        if isinstance(self.kv, dict):
            self.kv = {k: out["next_" + k] for k in self.kv}
        elif self.model.kind in EXPLICIT:
            self.kv = out["next_kv"]
        return out["y"]

    async def decode(self, token):
        async with self.lock:
            return await self._decode(token)

    async def _decode(self, token):
        validate(token, 1)
        i = self.position
        if i is None or i >= 16:
            raise ValueError("prefill required or decode limit reached")
        # A failed or cancelled write invalidates this session.
        self.position = None
        if self.model.kind == "full":
            p = self.model.n + i
            self.history[..., p:p+1] = token
            y = await self._call("decode", {"x": self.history})
            y = y.numpy()[..., p:p+1].copy()
        else:
            y = await self._call("decode", dict(x=token, **self.model.controls[i]))
            if self.model.host_steps:
                y = y.numpy().copy()
        self.position = i + 1
        return y

    async def request(self, prompt, tokens):
        if not 1 <= len(tokens) <= 16:
            raise ValueError("expected 1 to 16 decode steps")
        # A concurrent prefill must not replace the prompt between decode calls.
        async with self.lock:
            await self._prefill(prompt)
            for token in tokens:
                y = await self._decode(token)
            return y
