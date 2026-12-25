"""Explicit layout choices for Core AI graph authors. No SDK import on inspection."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Layout:
    shape: tuple
    dtype: str
    strides: tuple | None  # elements when exposed by the executor
    element_bytes: int

    @classmethod
    def inspect(cls, x):
        import numpy as np
        if isinstance(x, np.ndarray):
            size = x.itemsize
            if any(s % size for s in x.strides):
                raise ValueError("stride is not an integral number of elements")
            return cls(x.shape, str(x.dtype), tuple(s // size for s in x.strides), size)
        # Only use this for ordinary, byte-addressable scalar types.
        dtype = np.dtype(x.dtype)
        if str(dtype) in {"int2", "uint2", "int4", "uint4", "float4_e2m1fn"}:
            raise ValueError("sub-byte packing needs a separate cost model")
        # Native storage is opaque. A host export could repack the array.
        strides = getattr(x, "strides", None)
        return cls(tuple(x.shape), str(dtype), None if strides is None else tuple(strides), dtype.itemsize)

    def estimate_bytes(self, alignment=64, axis=-1):
        """Heuristic cost of a candidate with axis contiguous. Never a physical counter."""
        if alignment <= 0 or not self.shape or min(self.shape) <= 0:
            raise ValueError("cost requires a concrete, nonempty tensor")
        n = self.shape[axis]
        return math.prod(self.shape) // n * math.ceil(n * self.element_bytes / alignment) * alignment


def windows_nhwc(x, shape, window, *, reverse=False):
    """B,H,W,C <-> (B*Nh*Nw),h,w,C with at most rank five, without implicit padding."""
    import numpy as np
    from coreai import authoring as ai
    b, height, width, c = shape
    h, w = window
    if min(b, height, width, c, h, w) <= 0 or height % h or width % w:
        raise ValueError("window must tile the valid region exactly")
    rows, cols = b * (height // h), width // w
    order = np.uint32([0, 2, 1, 3, 4])
    if reverse:
        y = ai.transpose(ai.reshape(x, [rows, cols, h, w, c]), order)
        return ai.reshape(y, [b, height, width, c])
    y = ai.transpose(ai.reshape(x, [rows, h, cols, w, c]), order)
    return ai.reshape(y, [rows * cols, h, w, c])
