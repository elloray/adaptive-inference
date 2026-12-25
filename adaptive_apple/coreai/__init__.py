"""Graph authoring and Python bindings. Importing this module does not load the SDK."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from types import MappingProxyType


class FunctionLoadError(RuntimeError):
    """Core AI failed to open an entry of an already loaded model."""


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_flags(raw):
    flags = json.loads(raw)
    if not isinstance(flags, dict):
        raise ValueError("JIT_GRAPH_OPTIONS must be a JSON object")
    return canonical(flags)


@dataclass
class Graph:
    """Builder(spec, weights, flags) returns an ai.Module or an ai.AIProgram."""
    id: str
    builder: object
    dependencies: dict
    inputs: dict
    entries: dict
    weights: dict
    constraints: dict | None = None
    static_shapes: dict | None = None

    def snapshot(self):
        return self.freeze().snapshot()

    def freeze(self):
        """Freeze content once. Builders must still declare versions for external code."""
        import numpy as np
        if not self.id or not self.entries or not self.dependencies:
            raise ValueError("provide stable graph ID, entry schemas and builder dependencies")
        # Both executors and the builder see the same scalar names, including
        # on cache hits. Never mutate the caller's declarations in place.
        def scalar(name, dtype):
            if dtype == "bfloat16":
                return dtype
            declared = np.dtype(dtype)
            if not declared.isnative:
                raise ValueError(f"{name} requires native byte order, got {dtype}")
            return declared.name

        inputs = {name: dict(spec) for name, spec in self.inputs.items()}
        for name, descriptor in inputs.items():
            if descriptor.get("dtype") is not None:
                descriptor["dtype"] = scalar(f"input {name}", descriptor["dtype"])
        entries = {
            entry: {k: [scalar(f"state {k}", dtype), *shape] for k, (dtype, *shape) in states.items()}
            for entry, states in self.entries.items()
        }
        tensors, manifest = [], {}
        for name, value in self.weights.items():
            if not isinstance(name, str) or not name:
                raise ValueError("weight names must be nonempty strings")
            a = np.asarray(value)
            if a.dtype.metadata is not None:
                raise TypeError("weight dtype metadata is not supported, pass it in graph options")
            if (a.dtype.hasobject or a.dtype.fields is not None or not a.dtype.itemsize
                    or a.dtype.type.__module__ not in ("numpy", "ml_dtypes")):
                raise TypeError("weights need plain NumPy or ml_dtypes scalars")
            data = a.tobytes(order="C")
            tensors.append((name, data, a.dtype, a.shape))
            # dtype.str describes storage, not necessarily its interpretation.
            # For example, complex32 and bcomplex32 both use <W4.
            manifest[name] = dict(shape=a.shape, dtype=a.dtype.str,
                                  scalar=a.dtype.name,
                                  type=f"{a.dtype.type.__module__}.{a.dtype.type.__qualname__}",
                                  sha256=hashlib.sha256(data).hexdigest())
        # Builders receive a mapping in insertion order. Canonical JSON sorts
        # object keys, so keep that observable order explicitly in the signature.
        spec = dict(id=self.id, dependencies=self.dependencies, inputs=inputs,
                    entries=entries, weights=manifest, weight_order=list(manifest))
        if self.constraints:
            spec["constraints"] = self.constraints
        if self.static_shapes:
            spec["static_shapes"] = self.static_shapes
            spec["entries"] = specialized_entries(entries, inputs, self.static_shapes)
        return FrozenGraph(canonical(spec), self.builder, tuple(tensors))


@dataclass(frozen=True, repr=False)
class FrozenGraph:
    """Immutable bytes and canonical signature, cheap fresh views on each compile."""
    source: str
    builder: object
    _tensors: tuple

    def snapshot(self):
        import numpy as np
        return self.source, MappingProxyType({
            k: np.frombuffer(data, dtype=dtype).reshape(shape)
            for k, data, dtype, shape in self._tensors
        })


def specialized_entries(entries, inputs, configs):
    result = dict(entries)
    schemas = {}
    for entry, shapes in configs.items():
        if entry not in entries or not shapes:
            raise ValueError(f"unknown or empty specialization {entry}")
        schemas[entry] = result.pop(entry)
    for entry, shapes in configs.items():
        names = set(next(iter(shapes.values())))
        for tag, args in shapes.items():
            name = f"{entry}_{tag}"
            if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", tag) or name in entries or name in result:
                raise ValueError(f"bad or duplicate entry {name}")
            if not args or set(args) != names:
                raise ValueError("supply the same inputs to every shape")
            for key, dims in args.items():
                expected = inputs.get(key, {}).get("shape")
                if expected is None or len(dims) != len(expected) or any(
                        type(d) is not int or d < 1 or e not in (-1, None, d)
                        for d, e in zip(dims, expected)):
                    raise ValueError(f"incompatible specialization of {key}")
            result[name] = schemas[entry]
    return result


def executor(*, prefix="COREAI"):
    """Read the configured execution path without loading a model."""
    value = os.getenv(f"{prefix}_JIT_EXECUTOR", os.getenv("ADAPTIVE_JIT_EXECUTOR", "native"))
    if value not in ("native", "python"):
        raise ValueError("expected JIT_EXECUTOR=native or python")
    return value


def _toolchain(prefix):
    from . import _bridge
    return _bridge.compiler_info(executor(prefix=prefix) == "python")


def specialization_options(device):
    """Match the native bridge when using the optional SDK executor or profiler."""
    from coreai import runtime as rt
    if device in ("auto", "default"):
        # Passing None selects a different SDK load path. On 1.0.0 it fails
        # to open some FP16 functions that load with explicit default options.
        return rt.SpecializationOptions.default() if rt.SpecializationOptions.is_supported() else None
    if device not in ("cpu", "ane", "gpu"):
        raise ValueError(f"unknown preference {device}")
    if not rt.SpecializationOptions.is_supported():
        raise RuntimeError("device preferences require USE_OS_COREAI=1 before importing coreai")
    if device == "cpu":
        return rt.SpecializationOptions.cpu_only()
    kind = rt.ComputeUnitKind.neural_engine if device == "ane" else rt.ComputeUnitKind.gpu
    return rt.SpecializationOptions.from_preferred_compute_unit_kind(kind())


def compiler_info(*, prefix="COREAI"):
    """Read the current executor using the runtime prefix and fallback rules."""
    return json.loads(_toolchain(prefix))


def verify_asset(directory, *, prefix="COREAI"):
    """Check a committed program against the currently configured toolchain."""
    from . import _bridge
    return _bridge.verify(directory, _toolchain(prefix))


class Runtime:
    """An isolated model pool per preference with shared immutable graph storage."""
    def __init__(self, *, prefix="COREAI", extra_signature="", device=None):
        from ._host import Host
        self._runtime = Host(prefix, extra_signature, device)
        self._lock = threading.Lock()
        self.compiler_info = json.loads(self._native.compiler_info)
        self.executor = self._native.executor

    def verify_asset(self, directory):
        """Use this instance's toolchain even if the environment changed."""
        from . import _bridge
        return _bridge.verify(directory, self._native.compiler_info)

    @property
    def _native(self):
        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("Core AI runtime is closed")
        return runtime

    def close(self):
        """Drain queued builds and release the runtime's references. Idempotent."""
        with self._lock:
            host, self._runtime = self._runtime, None
        if host is not None:
            host.close()

    def _compile(self, graph, options, extra_meta, load):
        source, weights = graph.snapshot()
        built = False
        builder = graph.builder

        def build(spec, flags):
            nonlocal built
            built = True
            if not callable(builder):
                raise TypeError("a registered graph builder is needed on a cache miss")
            return builder(spec, weights, flags)

        with self._lock:
            result, hit = self._native.compile(source, build,
                                               None if options is None else canonical(options),
                                               load, None if extra_meta is None else canonical(extra_meta))
        origin = "queued" if result is None else "memory" if hit else "build" if built else "disk"
        return result if load else Path(result), origin

    def compile_sync(self, graph, *, options=None, extra_meta=None):
        """For synchronous model frontends. Async clients should use compile()."""
        return self._compile(graph, options, extra_meta, True)

    def launch_sync(self, kernel, inputs, *, entry=None, state=None):
        """Wait for a native launch, including device completion."""
        if self.executor != "native":
            raise ValueError("synchronous inference requires the native executor")
        return self._native.launch(kernel, entry, inputs, state)

    async def compile(self, graph, *, options=None, extra_meta=None):
        return await asyncio.to_thread(self._compile, graph, options, extra_meta, True)

    async def compile_without_load(self, graph, *, options=None, extra_meta=None):
        return await asyncio.to_thread(self._compile, graph, options, extra_meta, False)

    async def load(self, directory):
        return await asyncio.to_thread(self._native.load, str(directory))

    def load_prebuilt_sync(self, asset):
        """Open an independently verified, trusted .aimodel in place on the native executor.

        For Adaptive cache entries use load() so the runtime can verify the manifest.
        No graph author or Adaptive cache entry is created for a prebuilt model.
        """
        host = self._native
        if host.executor != "native":
            raise ValueError("prebuilt models require the native executor")
        path = Path(asset).resolve(strict=True)
        if path.suffix != ".aimodel" or not (path.is_dir() or path.is_file()):
            raise ValueError("expected an .aimodel asset")
        if any((path.parent / name).exists() for name in (".committed", "meta.sha256", "meta.json")):
            raise ValueError("use load() on the verified cache directory")
        import _adaptive_apple_coreai as native
        return native.open_prebuilt(str(path), host.device, host.timeout)

    async def load_prebuilt(self, asset):
        """Asynchronous version of load_prebuilt_sync()."""
        return await asyncio.to_thread(self.load_prebuilt_sync, asset)

    def describe(self, kernel):
        """Return native input, output and mutable-state shapes by entry name."""
        if self.executor != "native" or kernel.executor != "native" or kernel.device != self._native.device:
            raise ValueError("expected a compatible native kernel")
        return kernel._description

    def make_state(self, kernel, entry):
        """Allocate zeroed native state using the function's actual storage layout."""
        self.require(kernel, entry)
        names = self.describe(kernel)["states"][entry]
        return {name: kernel.make_state(entry, name) for name in names}

    def require(self, kernel, *entries):
        """Check the whole operation before allocating mutable request state."""
        if kernel.executor == "native":
            desc = kernel._description
            for entry in entries:
                if entry in desc["errors"]:
                    raise RuntimeError(f"failed to load {entry}: {desc['errors'][entry]}")
                if entry not in desc["inputs"]:
                    raise RuntimeError(f"missing required entry {entry}")
            return
        for entry in entries:
            try:
                kernel._executable.function(entry)
            except KeyError as exc:
                raise RuntimeError(f"missing required entry {entry}") from exc

    def entry_errors(self, kernel):
        if kernel.executor == "native":
            return kernel._description["errors"]
        return dict(kernel._executable.errors)

    def tensor(self, value):
        """Create resident storage for this executor, including mutable session state."""
        if self.executor == "python":
            from coreai import runtime as rt
            return rt.NDArray(value)
        from _adaptive_apple_coreai import Tensor
        return Tensor(value)

    def bind(self, kernel, inputs, *, entry=None, mode="bytes"):
        """Return named Binding records. Pass their values to launch for repeated inputs."""
        from .layout import bind, bind_native
        name = self._native.resolve_entry(entry)
        if kernel.executor == "native":
            self.require(kernel, name)
            desc = kernel._description["inputs"][name]
            return {k: bind_native(v, desc[k], mode) for k, v in inputs.items()}
        desc = kernel._executable.function(name).desc
        return {k: bind(v, desc.input_descriptor(k), mode=mode) for k, v in inputs.items()}

    def launch(self, kernel, inputs, *, entry=None, state=None):
        launch = self._native.launch
        if kernel is not None and kernel.executor == "native":
            return asyncio.to_thread(launch, kernel, entry, inputs, state)
        result = launch(kernel, entry, inputs, state)
        # Dry runs publish the graph without inference.
        return _skipped_launch() if result is None else result


async def _skipped_launch():
    return None
