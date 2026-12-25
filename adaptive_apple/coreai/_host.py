"""One executor and bounded resident model set per device preference."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path

from . import _bridge, _canonical_flags, canonical, executor


@dataclass(eq=False)
class SDKKernel:
    path: str
    device: str
    _executable: object
    executor: str = "python"


class Host:
    def __init__(self, prefix, signature, device):
        if not prefix:
            raise ValueError("environment variable prefix must not be empty")

        def get(name, default):
            return os.getenv(f"{prefix}_JIT_{name}", os.getenv(f"ADAPTIVE_JIT_{name}", default))

        self.executor = executor(prefix=prefix)
        self.device = get("DEVICE", "auto") if device is None else device
        if self.device not in ("auto", "default", "cpu", "ane", "gpu"):
            raise ValueError("invalid device preference")
        self.compiler_info = _bridge.compiler_info(self.executor == "python")
        self.config = canonical(dict(extra_signature=signature))
        self.entry = get("ENTRY", "main")
        self.options = _canonical_flags(get("GRAPH_OPTIONS", "{}"))
        self.timeout = int(get("TIMEOUT_MS", "30000"))
        self.debug = get("DEBUG", "0") == "1"
        self.limit = int(get("MAX_MODELS", "16"))
        if self.timeout < 0 or self.limit < 1:
            raise ValueError("invalid timeout or resident model limit")
        location = get("CACHE_DIR", str(Path.home() / ".cache/adaptive"))
        self.roots = [str(Path(p).expanduser().resolve()) for p in location.split(os.pathsep) if p]
        if not self.roots:
            raise ValueError("empty cache directory")
        if get("DISABLE_CACHE_FALLBACK", "0") == "1":
            self.roots = self.roots[:1]
        self.resident = OrderedDict()
        self.pending = {}
        self.pool = None
        if get("DRY_RUN", "0") == "1":
            self.pool = ThreadPoolExecutor(int(get("COMPILE_THREADS", "1")), "adaptive-author")

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)
            for future in self.pending.values():
                future.result()
        self.resident.clear()

    def resolve_entry(self, entry):
        return self.entry if entry is None else entry

    def load(self, path):
        if self.executor == "native":
            import _adaptive_apple_coreai as native
            return native.open_model(path, self.device, self.compiler_info, self.timeout)
        from . import _sdk
        return SDKKernel(path, self.device, _sdk.load(path, self.device, self.compiler_info,
                                                       self.debug, self.timeout))

    def _publish(self, key, build, extra, load):
        import _adaptive_apple_coreai as native
        source, options = key
        author_started = False

        def author(destination):
            nonlocal author_started
            author_started = True
            _bridge.save(destination, source, build, options)

        # Visit already published recipes in preference order before creating a
        # new one. An invalid or busy entry is never silently overwritten.
        digest = native.key(source, self.config, self.compiler_info, options)
        roots = [r for r in self.roots if
                 (Path(r) / "cache_v2/coreai" / digest[:2] / digest).exists() or
                 (Path(r) / "cache" / ("coreai." + digest)).exists()]
        for root in roots or self.roots:
            try:
                path = native.publish(root, source, self.config, self.compiler_info,
                                      options, extra or "", self.timeout, author)
                return self.load(path) if load else path
            except (OSError, ValueError, RuntimeError):
                if author_started or root == (roots or self.roots)[-1]:
                    raise

    def compile(self, source, build, flags, load, extra):
        key = (source, self.options if flags is None else _canonical_flags(flags))
        if load and self.pool:
            if key not in self.pending:
                self.pending[key] = self.pool.submit(self._publish, key, build, extra, False)
            return None, False
        if load and key in self.resident:
            self.resident.move_to_end(key)
            return self.resident[key], True
        value = self._publish(key, build, extra, load)
        if load:
            self.resident[key] = value
            if len(self.resident) > self.limit:
                self.resident.popitem(last=False)
        return value, False

    def launch(self, kernel, entry, inputs, state):
        if kernel is None and self.pool:
            return None
        if kernel.device != self.device or kernel.executor != self.executor:
            raise ValueError("incompatible executor or device")
        name = self.resolve_entry(entry)
        if kernel.executor == "native":
            return kernel.launch(name, inputs, state)
        return kernel._executable.invoke(name, inputs, state)
