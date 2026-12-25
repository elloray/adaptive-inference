"""Opt-in observations. Keep callbacks and extra function loads out of timed requests."""
from collections import Counter
from pathlib import Path

from .coreai import specialization_options


async def inspect_entry(kernel, inputs, entry="main"):
    """Profile one stateless invocation, with no inference about undocumented event fields."""
    from coreai import authoring as ai, runtime as rt
    from adaptive_apple.coreai import verify_asset
    from .layout import Layout
    import numpy as np
    # Open a separate SDK handle in this diagnostic worker. Never change the
    # runtime's cached functions or depend on its private executable object.
    graph = verify_asset(kernel.path)
    if graph["entries"][entry]:
        raise ValueError("use a stateless entry for standalone profiling")
    path = Path(kernel.path) / "model.aimodel"
    asset = ai.AIModelAsset.load(path)
    summary = asset.summary(include_statistics=True)
    data = dict(preference=kernel.device, actual_placement=None,
                operations=summary.operation_distribution if summary else None,
                storage=summary.storage_types if summary else None,
                compute=summary.compute_types if summary else None)
    events = Counter()
    samples = []
    payloads = {}

    def record(event):
        events[str(event.event_id)] += 1
        if event.event_id not in payloads and len(payloads) < 32:
            # One bounded sample per event, only in explicitly requested diagnostics.
            encoded = event.encoded_data
            if encoded:
                payloads[str(event.event_id)] = encoded[:1024].decode(errors="replace")
        if len(samples) < 32:
            samples.append(dict(event=str(event.event_id), phase=event.phase, time=event.timestamp,
                                metadata=dict(event.metadata)))

    def begin(event):
        record(event)
        return event.timestamp

    profiler = rt.Profiler(on_log_event=record, on_log_event_begin=begin,
                           on_log_event_end=lambda event, _: record(event))
    model = await rt.AIModel.load(path, specialization_options(kernel.device))
    traced = model.load_function(entry, profiler=profiler)
    if traced.desc.state_names:
        raise ValueError("use a stateless entry for standalone profiling")
    bound = {k: rt.NDArray(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v
             for k, v in inputs.items()}
    result = await traced(bound)
    data.update(events=dict(events), samples=samples, payloads=payloads,
                layouts={k: vars(Layout.inspect(x)) for k, x in bound.items()})
    return result, data
