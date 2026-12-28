"""Unsupported authoring seam for coreai-core 1.0.0 only."""

from importlib.metadata import version


def bind(graph, argument, output):
    if version("coreai-core") != "1.0.0":
        raise RuntimeError("native mutation authoring requires coreai-core 1.0.0")
    from coreai._compiler.ir import ArrayAttr, DictAttr, StringAttr

    op = graph._callable
    attrs = list(op.arg_attrs)
    fields = {a.name: a.attr for a in attrs[argument]}
    fields["MutableBuffers.buffer_mutation"] = StringAttr.get(output)
    attrs[argument] = DictAttr.get(fields)
    op.arg_attrs = ArrayAttr.get(attrs)
