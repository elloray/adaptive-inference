"""One fixed-capacity Core AI session. A request never changes executor."""
from threading import Lock
from time import perf_counter_ns as now
import weakref

import numpy as np
from adaptive_apple.qwen2 import rotary


class CoreSession:
    def __init__(self, engine, batch):
        if batch != 1:
            raise ValueError("Core AI Qwen2 requires batch=1")
        self.engine = engine
        self.model = engine.model
        self.lock = Lock()
        self._release = self.kernel = self.kv = None
        self.used = self.capacity = self._requested = self.allocated_bytes = 0
        self.trace = []
        self.failed = False

    def _active(self):
        if self.failed or self.model is None or self.engine.model is not self.model:
            raise RuntimeError("session is invalid")

    def check_length(self, length):
        self._active()
        if length < 1 or length > self.model.dims.limit:
            raise ValueError("model context exceeded")
        if self.capacity and length > self.capacity:
            raise ValueError("session capacity exceeded")
        if not self.capacity:
            self._requested = max(length, self._requested)

    def _prepare(self, width):
        model = self.model
        g = model.dims
        requested = max(self._requested, width)
        cap = min(g.limit, (requested + 31) // 32 * 32)
        size = int(np.prod(g.kv_shape(cap))) * model.dtype.itemsize
        # A functional update briefly retains both the previous and next KV.
        budget = self.engine.kv_budget
        budget.claim(2 * size)
        try:
            self.kernel, self.origin = model.prepare(width, cap)
            self.cos, self.sin = rotary(g, cap, model.dtype)
            self.positions = np.arange(cap)
        except BaseException:
            budget.release(2 * size)
            raise
        self._release = weakref.finalize(self, budget.release, 2 * size)
        self.capacity, self.allocated_bytes = cap, size

    def forward(self, token_ids):
        ids = np.asarray(token_ids)
        if (ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1] or ids.dtype.kind not in "iu"):
            raise ValueError("expected integer [1, incoming] token ids")
        with self.lock:
            self._active()
            width = ids.shape[1]
            if self.used and width != 1:
                raise ValueError("Core AI decode takes one token per call")
            if ids.min() < 0 or ids.max() >= self.model.dims.vocab:
                raise ValueError("input outside vocabulary")
            start = now()
            self.check_length(self.used + width)
            if not self.used:
                self._prepare(width)
            ready = now()
            inputs = {"ids": np.ascontiguousarray(ids.reshape(-1, 1), dtype=np.int32)}
            i = self.used
            if i:
                dtype = self.model.dtype
                inputs.update(kv=self.kv, cos_pos=self.cos[:, i:i+1], sin_pos=self.sin[:, i:i+1],
                              mask=np.where(self.positions <= i, 0, -1e4).astype(dtype)[None, None],
                              slot=(self.positions == i).astype(dtype)[None, :, None])
            bound = now()
            try:
                result = self.model.runtime.launch_sync(
                    self.kernel, inputs, entry="decode" if i else "prefill")
                logits = result["logits"].numpy()
                if logits.shape != (1, 1, self.model.dims.vocab) or not np.isfinite(logits).all():
                    raise RuntimeError("invalid Core AI logits")
                self.kv = result["next_kv"]
                self.used += width
            except BaseException:
                self.failed = True
                raise
            self.trace.append(dict(start_ns=start, incoming=width, past=i, visible=self.used,
                                   kv_capacity=self.capacity, graph_capacity=self.capacity,
                                   switched=False, cache="resident" if i else self.origin,
                                   reserve_ns=ready-start, select_ns=bound-ready, duration_ns=now()-start))
            return logits

    def snapshot(self):
        """Diagnostics only. Shape matches [layer, K/V, batch, KV heads, tokens, dim]."""
        with self.lock:
            self._active()
            if self.kv is None:
                raise RuntimeError("prefill required")
            g = self.model.dims
            data = self.kv.numpy().reshape(g.layers, 2, 1, g.kv_heads, self.capacity, g.dim)
            if np.any(data[..., self.used:, :] != 0):
                raise RuntimeError("nonzero unused KV slots")
            return data[..., :self.used, :]

    def _clear(self):
        self.kv = self.kernel = self.cos = self.sin = self.positions = None
        if self._release:
            self._release()
        self._release = None
        self.used = self.capacity = self.allocated_bytes = self._requested = 0

    def reset(self):
        with self.lock:
            self._active()
            self._clear()
            self.trace = []

    def close(self):
        with self.lock:
            self._clear()
            self.failed = True
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
