"""Request-level selection. Each choice pins a single engine for its whole session."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess

from .hardware import publish

# Separate the execution provider from a Core AI specialization preference.
CANDIDATES = {
    "cpu/paged": ("cpu", "float32"),
    "gpu/torch-mps": ("mps", "float32"),
    "default/coreai": ("coreai", "float32"),
    "gpu/coreai": ("coreai-gpu", "float32"),
    "ane/coreai": ("coreai-ane", "float32"),
    "gpu/coreai-f16": ("coreai-gpu", "float16"),
    "ane/coreai-f16": ("coreai-ane", "float16"),
}


def identity(model):
    """Fingerprint model contents and execution environment without host identifiers."""
    import adaptive_apple
    root = Path(model)

    def sha(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    def command(*args):
        return subprocess.check_output(args, timeout=10, text=True).splitlines()[0]

    names = {"config.json", "model.safetensors.index.json", "tokenizer.json",
             "tokenizer_config.json", "generation_config.json"}
    files = sorted(p for p in root.iterdir() if p.name in names or p.suffix == ".safetensors")
    here = Path(__file__).parent
    apple = Path(adaptive_apple.__file__).parent
    sources = [here / f for f in ("attention.py", "budget.py", "engine.py", "coreai_session.py", "planning.py")]
    sources += [apple / f for f in ("qwen2.py", "routing.py")]
    sources += sorted(p for p in (apple / "coreai").rglob("*")
                      if p.suffix in {".swift", ".hpp", ".cpp", ".py"})
    options = os.getenv("COREAI_JIT_GRAPH_OPTIONS", os.getenv("ADAPTIVE_JIT_GRAPH_OPTIONS", "{}"))
    return dict(schema=1, files={p.name: sha(p) for p in files}, implementation=[sha(p) for p in sources],
                hardware=command("sysctl", "-n", "machdep.cpu.brand_string"),
                memory=command("sysctl", "-n", "hw.memsize"), system=platform.mac_ver()[0],
                build=command("sw_vers", "-buildVersion"), supply=command("pmset", "-g", "batt"),
                python=platform.python_version(), sdk=command("xcrun", "--show-sdk-version"),
                executor=os.getenv("COREAI_JIT_EXECUTOR", os.getenv("ADAPTIVE_JIT_EXECUTOR", "native")),
                graph_options=hashlib.sha256(options.encode()).hexdigest(),
                threads={k: os.getenv(k) for k in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")},
                packages={p: version(p) for p in ("torch", "transformers", "coreai-core",
                                                  "numpy", "safetensors", "tokenizers")})


def router_for(directory, context, candidates, length, count):
    from adaptive_apple.routing import Router
    return Router(directory, dict(context, prompt=length, generated=count, decode_steps=count-1),
                  candidates)


def create_plans(data, directory):
    """Fit once, strictly from calibration data. The first token comes from prefill."""
    directory = Path(directory)
    candidates = list(data["candidates"])
    failed = {f["candidate"] for f in data["failures"]}
    choices = {}
    for length in data["lengths"]:
        rows = [r for r in data["windows"] if r["stage"] == "calibrate" and r["length"] == length]
        for count, phase in [(1, "prefill"), (16, "request16")]:
            router = router_for(directory, data["context"], candidates, length, count)
            router.fit(rows, phase, steps=count-1, failed=failed)
            choices[f"{length}/{count}"] = {
                goal: vars(router.choose(goal)) for goal in ("latency", "energy", "balanced")}
    publish(directory / "index.json", dict(candidates=candidates, context=data["context"]))
    return choices


def select(model, directory, length, count, goal):
    from adaptive_apple.routing import Choice
    if goal not in ("latency", "energy", "balanced"):
        raise ValueError("invalid optimization goal")
    try:
        index = json.loads((Path(directory) / "index.json").read_text())
        candidates = index["candidates"]
        if (not isinstance(candidates, list) or not candidates or candidates[0] != "cpu/paged"
                or any(c not in CANDIDATES for c in candidates) or index["context"] != identity(model)):
            raise ValueError("incompatible calibration")
        return router_for(directory, index["context"], candidates, length, count).choose(goal)
    except (ImportError, OSError, KeyError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError):
        return Choice("cpu/paged", "uncalibrated: missing or incompatible plan", False)
