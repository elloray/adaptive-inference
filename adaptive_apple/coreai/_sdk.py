"""Explicit compatibility adapter for callers owning Python SDK mutable state."""
import asyncio
from collections import OrderedDict
from concurrent.futures import Future
import fcntl
from pathlib import Path
import sys
import threading
import time

from coreai import runtime as rt
import numpy as np

from . import FunctionLoadError, specialization_options
from ._bridge import verify


def _function(model, name):
    try:
        return model.load_function(name)
    except RuntimeError as err:
        raise FunctionLoadError(str(err)) from err


def _matches_input(desc, spec):
    dtype, shape = spec.get("dtype"), spec.get("shape")
    if dtype is not None and dtype != desc.dtype:
        declared = np.dtype(dtype)
        if not declared.isnative or declared.name != desc.dtype:
            return False
    return shape is None or (len(desc.shape) == len(shape) and all(
        n in (None, -1) or n == actual for n, actual in zip(shape, desc.shape)))


class Executable:
    def __init__(self, model, graph, device):
        self.model = model
        self._guard = threading.Lock()
        self._queue = OrderedDict()
        self.device = device
        self.functions = {}
        self.errors = {}
        lookup_only = True
        shapes = {f"{entry}_{tag}": config
                  for entry, configs in graph.get("static_shapes", {}).items()
                  for tag, config in configs.items()}
        for name, states in graph["entries"].items():
            try:
                fn = _function(model, name)
                for key, shape in shapes.get(name, {}).items():
                    spec = dict(graph["inputs"][key], shape=shape)
                    if key not in fn.desc.input_names or not _matches_input(fn.desc.input_descriptor(key), spec):
                        raise ValueError(f"{name} input {key} does not match {spec}")
                if set(fn.desc.state_names) != set(states):
                    raise ValueError(f"{name} state descriptor mismatch: {fn.desc.state_names} vs {states}")
                for key, schema in states.items():
                    desc = fn.desc.state_descriptor(key)
                    if [desc.dtype, *desc.shape] != schema:
                        raise ValueError(f"{name}/{key} state type mismatch")
                self.functions[name] = fn
            except (RuntimeError, ValueError, KeyError) as exc:
                # A partially successful shape family can still serve its other lengths.
                if not graph.get("static_shapes"):
                    raise
                lookup_only &= isinstance(exc, FunctionLoadError)
                self.errors[name] = str(exc)
        if not self.functions:
            error = FunctionLoadError if lookup_only and self.errors else RuntimeError
            raise error(f"no usable entries: {self.errors}")
        # A graph declares a subset of the program's inputs. Functions may
        # reuse a name at different shapes or require additional controls.
        for key, spec in graph["inputs"].items():
            if not any(key in fn.desc.input_names and _matches_input(fn.desc.input_descriptor(key), spec)
                       for fn in self.functions.values()):
                raise ValueError(f"no loaded function matches input {key}: {spec}")

    def function(self, entry):
        if entry in self.errors:
            raise RuntimeError(f"failed to load {entry}: {self.errors[entry]}")
        return self.functions[entry]

    async def invoke(self, entry, inputs, state):
        fn = self.function(entry)
        bound = {k: rt.NDArray(np.require(v, requirements=["C", "A"])) if isinstance(v, np.ndarray) else v for k, v in inputs.items()}
        # Match the native per-model guard. Callers can own different event
        # loops, so use a thread-safe completion signal without blocking a loop.
        ready = Future()
        with self._guard:
            if not self._queue:
                ready.set_result(None)
            self._queue[ready] = None

        def leave():
            with self._guard:
                active = next(iter(self._queue)) is ready
                del self._queue[ready]
                if active and self._queue:
                    next(iter(self._queue)).set_result(None)

        if not ready.done():
            try:
                await asyncio.shield(asyncio.wrap_future(ready))
            except BaseException:
                # Unlink a cancelled waiter directly. Chaining callbacks
                # here can exhaust the stack on a burst of cancellations.
                leave()
                ready.cancel()
                raise

        async def run():
            try:
                return await fn(bound, state=state)
            finally:
                leave()

        return await asyncio.shield(run())


def _lock_marker(marker, timeout_ms):
    if not timeout_ms:
        fcntl.flock(marker, fcntl.LOCK_EX)
        return
    deadline = time.monotonic() + timeout_ms / 1000
    while True:
        try:
            fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Core AI cache lock timed out after {timeout_ms} ms: {marker.name}") from None
            time.sleep(min(remaining, 0.01))


def load(directory, device, toolchain, debug, timeout_ms):
    # The async Python facade already offloads this call. A synchronous
    # extension may also call Runtime::compile from a running event loop.
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as worker:
            return worker.submit(_load, directory, device, toolchain, debug, timeout_ms).result()
    return _load(directory, device, toolchain, debug, timeout_ms)


def _load(directory, device, toolchain, debug, timeout_ms):
    graph = verify(directory, toolchain)
    start = time.perf_counter()
    options = specialization_options(device)
    # macOS 27.0 can race when two callers concurrently publish the same
    # specialization in Apple's cache. Lock the shared, immutable marker
    # only while opening the model. Inference requires no filesystem lock.
    with (Path(directory) / ".committed").open("rb") as marker:
        _lock_marker(marker, timeout_ms)
        model = asyncio.run(rt.AIModel.load(Path(directory) / "model.aimodel", options))
        result = Executable(model, graph, device)
    if debug:
        print("Core AI loaded", directory, device, time.perf_counter() - start, "s", file=sys.stderr)
    return result
