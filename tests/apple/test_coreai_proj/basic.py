"""Dynamic graphs used by integration tests."""
import hashlib
from pathlib import Path
from typing import Annotated

from coreai import authoring as ai
import numpy as np

from adaptive_apple.coreai import Graph


def dynamic_graph(shapes):
    """Use a tiny graph to exercise partial shape families without a model."""
    def twice(spec, weights, flags):
        with ai.Module.create() as module:
            @ai.graph
            def main(x: Annotated[ai.Value, ai.TensorType((1, 32, 1, -1), np.float16)]
                     ) -> Annotated[ai.Value, ai.TensorType((1, 32, 1, -1), np.float16, name="y")]:
                return ai.add(x, x)
        return module

    return Graph("twice", twice, {"source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                 {"x": {"shape": [1, 32, 1, -1], "dtype": "float16"}}, {"main": {}}, {},
                 static_shapes={"main": shapes})
