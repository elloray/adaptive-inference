#!/usr/bin/env python3
"""An external graph author for Adaptive's native cache client, invoked only on a miss."""
import json
from pathlib import Path
import sys
from typing import Annotated

from coreai import authoring as ai
import numpy as np


def write(destination, spec, options):
    vector = spec["inputs"]["x"]
    shape, dtype = tuple(vector["shape"]), np.dtype(vector["dtype"])
    bias = np.full(shape, options["bias"], dtype)
    with ai.Module.create() as module:
        @ai.graph
        def main(x: Annotated[ai.Value, ai.TensorType(shape, dtype)]
                 ) -> Annotated[ai.Value, ai.TensorType(shape, dtype, name="y")]:
            return ai.add(x, bias)

    ai.AIProgram(module).save_asset(destination)


if __name__ == "__main__":
    write(Path(sys.argv[1]), json.loads(sys.argv[2]), json.loads(sys.argv[3]))
