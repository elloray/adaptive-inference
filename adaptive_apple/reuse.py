"""Explicit, request-local reuse for deterministic, stateless entries only."""
import asyncio


class RequestScope:
    """One result per named entry. Bind again when any source changes.

    A producer must depend only on named values and the supplied immutable revision
    (including weights, implementation and specialization). Consume values read-only.
    No global cache and no cross-request state transfer.
    """
    def __init__(self):
        self._lock = asyncio.Lock()
        self._inputs = {}
        self._memo = {}

    def bind(self, name, value):
        if self._lock.locked():
            raise RuntimeError("request in use")
        # A fresh identity invalidates all dependents, even on storage reuse.
        self._inputs[name] = (object(), value)

    def clear(self):
        if self._lock.locked():
            raise RuntimeError("request in use")
        self._inputs.clear()
        self._memo.clear()

    async def pure(self, name, revision, dependencies, producer):
        if not isinstance(revision, str) or not revision or not dependencies:
            raise ValueError("declare a revision and dependencies")
        async with self._lock:
            deps = {key: self._inputs[key] for key in dependencies}
            signature = (revision, tuple((key, dep[0]) for key, dep in deps.items()))
            cached = self._memo.get(name)
            if cached is None or cached[0] != signature:
                value = await producer({key: dep[1] for key, dep in deps.items()})
                self._memo[name] = (signature, value)
            return self._memo[name][1]


def replace_slot(old, update, one_hot):
    """Functional fixed-capacity update of finite tensors. Last axis is the slot."""
    from coreai import authoring as ai
    import numpy as np
    retained = ai.broadcasting_mul(old, ai.broadcasting_sub(np.float16(1), one_hot))
    return ai.add(retained, ai.broadcasting_mul(update, one_hot))
