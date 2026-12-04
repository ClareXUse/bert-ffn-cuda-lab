"""Stage boundaries for the controlled RTX 3090 retest."""

from contextlib import contextmanager
import time

PROTOCOL = "p00-controlled-v1"
CASES = ("encoder-b1-s128-fp16", "ffn-b8-s512")


@contextmanager
def stage(metadata, name, **details):
    record = {"name": name, "started_unix": time.time(), **details}
    metadata.setdefault("stages", []).append(record)
    start = time.perf_counter()
    try:
        yield
    except BaseException:
        record["status"] = "failed"
        raise
    else:
        record["status"] = "completed"
    finally:
        record["elapsed_seconds"] = time.perf_counter() - start
        record["finished_unix"] = time.time()


def measure(metadata, prepare_mode, synchronize, sample, check_output, write_rows,
            *, mode, warmup, samples):
    rows = []
    try:
        with stage(metadata, "mode_setup", graph_captures=int(mode == "graph"),
                   validation_invocations=1):
            invoke = prepare_mode()
        with stage(metadata, "formal_warmup", invocations=warmup, mode=mode):
            for _ in range(warmup):
                invoke()
            synchronize()
        with stage(metadata, "sampling", requested=samples):
            for trial in range(samples):
                gpu_ms, wall_ms = sample(invoke)
                rows.append((trial, gpu_ms, wall_ms))
        with stage(metadata, "post_measurement_check", invocations=1):
            metadata["post_measurement_check"] = check_output(invoke())
    finally:
        with stage(metadata, "write_csv", rows=len(rows)):
            write_rows(rows)
