"""Graph authoring only. The native backend never imports a cached callable."""
from copy import deepcopy
from functools import cache
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess


@cache
def compiler_info(use_sdk=False):
    import numpy as np
    # Keep the existing system-authoring identity. Executor selection is a
    # load-time decision, independent of serialized graph content.
    runtime = "_coreai_runtime_os"
    if use_sdk:
        from coreai import runtime as rt
        runtime = rt.ComputeUnitKind.__module__
    return json.dumps(dict(
        bridge=5, coreai=version("coreai-core"), numpy=np.__version__,
        runtime=runtime, system=platform.mac_ver()[0],
        build=platform.version(), arch=platform.machine(),
        sdk=subprocess.check_output(["xcrun", "--show-sdk-version"], text=True).strip(),
    ), sort_keys=True)


def verify(directory, toolchain):
    import _adaptive_apple_coreai
    return json.loads(_adaptive_apple_coreai.verify(str(directory), toolchain))["graph"]


def save(path, source, builder, flags):
    from coreai import authoring as ai
    path = Path(path)
    spec = json.loads(source)
    flags = json.loads(flags)
    if not isinstance(flags, dict):
        raise ValueError("JIT_GRAPH_OPTIONS must be a JSON object")
    program = builder(deepcopy(spec), flags)
    if isinstance(program, ai.Module):
        program = ai.AIProgram(program)
    if not isinstance(program, ai.AIProgram):
        raise TypeError("builder must return an authoring.Module or AIProgram")
    for entry, shapes in spec.get("static_shapes", {}).items():
        program.set_static_shape_config(entry, {
            tag: {name: tuple(dims) for name, dims in cfg.items()}
            for tag, cfg in shapes.items()
        })
    if spec.get("constraints"):
        from .layout import constrain
        for entry, tensors in spec["constraints"].items():
            if entry not in spec["entries"]:
                raise ValueError(f"unknown constrained function {entry}")
            constrain(program, entry, tensors)
    program.save_asset(path)
    if spec.get("constraints"):
        # The authoring API silently ignores misspelled I/O names. Check
        # the generated entry points before publishing, without loading a device.
        summary = ai.AIModelAsset.load(path).summary(include_statistics=False)
        if summary is None:
            raise ValueError("cannot verify Core AI hardware constraints")
        for entry, tensors in spec["constraints"].items():
            arguments = (summary.function_inputs(entry) + summary.function_outputs(entry)
                         + summary.function_states(entry))
            unknown = set(tensors) - {name for name, _ in arguments}
            if unknown:
                raise ValueError(f"unknown constrained tensors for {entry}: {sorted(unknown)}")
