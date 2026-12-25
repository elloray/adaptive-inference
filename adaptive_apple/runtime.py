"""Opt-in recovery around the public, unmodified Adaptive Core AI runtime."""
import asyncio
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import time
from weakref import WeakKeyDictionary

from adaptive_apple.coreai import Graph, Runtime as CoreRuntime

from . import recovery


def _no_rebuild(*_):
    raise RuntimeError("the failed asset is no longer available for recovery")


class Runtime(CoreRuntime):
    """Keep normal Adaptive kernels, caches and launches. Only explicit ANE loads can retry."""

    def __init__(self, *, device=None, invalidate_ane_cache=False, recovery_dir=None, **options):
        if not isinstance(invalidate_ane_cache, bool):
            raise TypeError("invalidate_ane_cache must be a bool")
        if invalidate_ane_cache and recovery_dir is not None:
            raise ValueError("choose either invalidate_ane_cache or recovery_dir")
        self._invalidate = self._scratch = None
        if device == "ane" and invalidate_ane_cache:
            from .ane_cache import invalidator
            self._invalidate = invalidator()
        if device == "ane" and recovery_dir is not None:
            self._scratch = Path(recovery_dir).resolve()
            if not self._scratch.is_dir():
                raise ValueError("recovery_dir must be an existing directory")
        self._enabled = self._invalidate is not None or self._scratch is not None
        # A compiled kernel lives until its runtime is released. Explicit loads
        # can die independently, so their diagnostics must not keep them alive.
        self._compiled_recoveries = {}
        self._explicit_recoveries = WeakKeyDictionary()
        super().__init__(device=device, **options)

    def load_recovery(self, kernel):
        """Return the load diagnostic even on a later memory hit."""
        if kernel is None or not self._enabled:
            return None
        record = self._compiled_recoveries.get(kernel) or self._explicit_recoveries.get(kernel)
        return dict(record) if record is not None else None

    async def _retry(self, message, *, directory=None, graph=None, options=None, extra_meta=None):
        start = time.monotonic()
        try:
            if graph is not None:
                # A failed compile has no public path. Ask Adaptive for the same
                # verified artifact without running the builder a second time.
                graph = replace(graph, builder=_no_rebuild)
                directory, _ = await super().compile_without_load(graph, options=options)
            record = await asyncio.to_thread(
                recovery.repair, directory, invalidate=self._invalidate,
                scratch=self._scratch, verify=self.verify_asset)
            # The worker has released the marker before either backend call.
            if graph is None:
                result = await super().load(directory)
                self._explicit_recoveries[result] = record
            else:
                result = await super().compile(graph, options=options, extra_meta=extra_meta)
                self._compiled_recoveries.setdefault(result[0], record)
        except Exception as err:
            raise RuntimeError(f"{message}, ANE recovery failed: {err}") from err
        record.update(original_error=message, recovery_ms=1000 * (time.monotonic() - start))
        print(f"Recovered ANE specialization via {record['method']} after {message}", file=sys.stderr)
        return result

    async def compile(self, graph, *, options=None, extra_meta=None):
        if not self._enabled:
            return await super().compile(graph, options=options, extra_meta=extra_meta)

        # A retry must identify the same asset even if a caller reuses the options.
        options = deepcopy(options)
        frozen = await asyncio.to_thread(graph.freeze) if isinstance(graph, Graph) else graph
        built = False

        def build(*args):
            nonlocal built
            module = frozen.builder(*args)
            built = True
            return module

        try:
            return await super().compile(replace(frozen, builder=build),
                                         options=options, extra_meta=extra_meta)
        except RuntimeError as err:
            if not recovery.lookup_failure(err):
                raise
            message = str(err)

        kernel, source = await self._retry(message, graph=frozen, options=options, extra_meta=extra_meta)
        return kernel, "build" if built else source

    async def load(self, directory):
        try:
            return await super().load(directory)
        except RuntimeError as err:
            if not self._enabled or not recovery.lookup_failure(err):
                raise
            message = str(err)

        return await self._retry(message, directory=directory)
