"""Module ranges and compact, shareable profiler summaries."""
from contextlib import contextmanager
from collections import defaultdict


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
                       "device_type": str(event.device_type),
                       "cpu_total_us": event.cpu_time_total,
                       "self_cpu_us": event.self_cpu_time_total,
                       "device_total_us": getattr(event, "device_time_total", 0),
                       "self_device_us": getattr(event, "self_device_time_total", 0),
                       "self_device_memory_bytes": getattr(event, "self_device_memory_usage", 0)})
    return {"units": "microseconds; inclusive ranges overlap and must not be summed",
            "operators": sorted(result, key=lambda row: row["self_device_us"], reverse=True)}


def kernel_summary(trace):
    groups = defaultdict(lambda: {"calls": 0, "total_us": 0.0})
    for event in trace.get("traceEvents", []):
        if event.get("cat") != "kernel" or event.get("ph") != "X":
            continue
        row = groups[event["name"]]
        row["calls"] += 1
        row["total_us"] += float(event["dur"])
    return {"units": "microseconds of kernel events; overlaps are not removed",
            "total_kernel_us": sum(row["total_us"] for row in groups.values()),
            "kernels": sorted([dict(name=name, **row) for name, row in groups.items()],
                              key=lambda row: row["total_us"], reverse=True)}
