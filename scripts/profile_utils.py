"""Module ranges and compact, shareable profiler summaries."""
from contextlib import contextmanager


@contextmanager
def ffn_ranges(model):
    import torch
    handles = []
    active = {}

    def start(index):
        def hook(_module, _inputs):
            context = torch.profiler.record_function(f"bert.layer.{index}.ffn")
            context.__enter__()
            active[index] = context
        return hook

    def end(index):
        def hook(_module, _inputs, _output):
            context = active.pop(index, None)
            if context:
                context.__exit__(None, None, None)
        return hook

    try:
        for index, layer in enumerate(model.encoder.layer):
            handles.append(layer.intermediate.register_forward_pre_hook(start(index)))
            handles.append(layer.output.register_forward_hook(end(index), always_call=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
        for context in reversed(list(active.values())):
            context.__exit__(None, None, None)


def operator_summary(profiler):
    result = []
    for event in profiler.key_averages():
        result.append({"name": event.key, "calls": event.count,
                       "cpu_total_us": event.cpu_time_total,
                       "self_cpu_us": event.self_cpu_time_total,
                       "device_total_us": getattr(event, "device_time_total", 0),
                       "self_device_us": getattr(event, "self_device_time_total", 0),
                       "self_device_memory_bytes": getattr(event, "self_device_memory_usage", 0)})
    return {"units": "microseconds; inclusive ranges overlap and must not be summed",
            "operators": sorted(result, key=lambda row: row["self_device_us"], reverse=True)}
