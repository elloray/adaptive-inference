"""Core AI input bindings and graph I/O constraints."""
from typing import NamedTuple


class Binding(NamedTuple):
    value: object
    method: str
    packed: bool


def bind_native(value, spec, mode):
    import numpy as np
    from _adaptive_apple_coreai import Tensor

    if mode not in ("bytes", "descriptor"):
        raise ValueError(f"{mode} binding requires COREAI_JIT_EXECUTOR=python")
    if not isinstance(value, (Tensor, np.ndarray)):
        raise TypeError("expected native Tensor or NumPy input")
    expected = spec["shape"]
    if len(expected) != len(value.shape) or any(
            n not in (None, -1) and n != m for n, m in zip(expected, value.shape)):
        raise ValueError(f"shape {value.shape} does not match {expected}")
    if str(value.dtype) != spec["dtype"]:
        raise TypeError(f"dtype {value.dtype} does not match {spec['dtype']}")
    if isinstance(value, Tensor):
        return Binding(value, "resident", False)
    packed = not value.flags.c_contiguous or not value.flags.aligned
    return Binding(Tensor(value), "bytes-fallback" if mode == "descriptor" else "bytes", packed)


def bind(value, descriptor=None, *, mode="bytes"):
    """Keep SDK arrays resident. Normalize NumPy views before handing them to the SDK."""
    import numpy as np
    from coreai import runtime as rt
    if mode not in ("bytes", "io_surface", "metal", "descriptor"):
        raise ValueError(f"unknown binding {mode}")
    if not isinstance(value, (rt.NDArray, np.ndarray)):
        raise TypeError("expected NDArray or NumPy input")
    if descriptor is not None:
        expected = descriptor.shape
        if len(expected) != len(value.shape) or any(
                n not in (None, -1) and n != m for n, m in zip(expected, value.shape)):
            raise ValueError(f"shape {value.shape} does not match {expected}")
        if str(value.dtype) != descriptor.dtype:
            raise TypeError(f"dtype {value.dtype} does not match {descriptor.dtype}")
    if isinstance(value, rt.NDArray):
        return Binding(value, "resident", False)
    packed = not value.flags.c_contiguous or not value.flags.aligned
    host = np.require(value, requirements=["C", "A"]) if packed else value
    if mode == "descriptor":
        if descriptor is None or any(n in (None, -1) for n in descriptor.shape):
            raise ValueError("descriptor binding needs a concrete input")
        target = rt.NDArray.from_descriptor(descriptor)
        view = target.numpy()
        # A writable DLPack export need not alias the SDK's storage. A second
        # export on macOS 27 can show all zeros even after a successful copy.
        if (view.flags.writeable and not view.flags.owndata and
                np.shares_memory(view, target.numpy())):
            np.copyto(view, host, casting="no")
            if np.array_equal(target.numpy(), host):
                return Binding(target, mode, packed)
        return Binding(rt.NDArray(host), "bytes-fallback", packed)
    return Binding(rt.NDArray(host, backing=rt.StorageKind(mode)), mode, packed)


def constrain(program, entry, tensors):
    """Apply named I/O constraints, whose canonical values belong in the graph key."""
    from coreai import authoring as ai
    constraints = {}
    for name, cfg in tensors.items():
        alignment, interleave = tuple(cfg["alignments"]), tuple(cfg["interleave"])
        if len(alignment) != len(interleave)+1:
            raise ValueError("Core AI requires rank+1 alignment factors and rank interleave factors")
        if not alignment or any(type(i) is not int or i <= 0 for i in alignment + interleave):
            raise ValueError("expected positive hardware layout factors")
        constraints[name] = ai.HardwareConstraints(ai.AllocationType(cfg["allocation"]),
                                                   alignment, interleave)
    program.set_hardware_constraints(entry, constraints)
