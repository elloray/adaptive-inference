"""Small stateful fixture for the coreai-core 1.0.0 SDK integration test."""
from typing import Annotated

from coreai import authoring as ai
import numpy as np


def build(spec, weights, flags):
    # 1.0.0 exposes state at runtime but has no public mutation decorator.
    # Keep the version-specific authoring detail entirely inside this test.
    from importlib.metadata import version
    if version("coreai-core") != "1.0.0":
        raise RuntimeError("mutation fixture requires coreai-core 1.0.0")
    from coreai._compiler.ir import ArrayAttr, DictAttr, StringAttr

    vector = Annotated[ai.Value, ai.TensorType((4,), np.float32)]
    output = Annotated[ai.Value, ai.TensorType((4,), np.float32, name="y")]
    update = Annotated[ai.Value, ai.TensorType((4,), np.float32, name="next_total")]
    with ai.Module.create() as module:
        @ai.graph
        def add(x: vector, total: vector) -> tuple[output, update]:
            value = ai.add(x, total)
            return ai.add(value, value), value

        @ai.graph
        def subtract(x: vector, total: vector) -> tuple[output, update]:
            value = ai.sub(total, x)
            return ai.add(value, value), value

        def mutate(fn, index, name):
            attrs = list(fn._callable.arg_attrs)
            fields = {a.name: a.attr for a in attrs[index]}
            fields["MutableBuffers.buffer_mutation"] = StringAttr.get(name)
            attrs[index] = DictAttr.get(fields)
            fn._callable.arg_attrs = ArrayAttr.get(attrs)

        for fn in (add, subtract):
            mutate(fn, 1, "next_total")
        if flags.get("pair"):
            second = Annotated[ai.Value, ai.TensorType((4,), np.float32, name="next_balance")]

            @ai.graph
            def pair(x: vector, total: vector, balance: vector) -> tuple[output, update, second]:
                a, b = ai.add(x, total), ai.sub(balance, x)
                return ai.sub(a, b), a, b

            mutate(pair, 1, "next_total")
            mutate(pair, 2, "next_balance")
    return module
