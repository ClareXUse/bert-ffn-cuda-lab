"""Actual CUDA baseline for pretrained BERT-base FFN and encoder inference."""
import argparse
import csv
import datetime
import hashlib
import json
import subprocess
import time
from pathlib import Path
from environment import collect
from profile_utils import ffn_ranges, operator_summary, kernel_summary


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="google-bert/bert-base-uncased")
    p.add_argument("--revision", default="main")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    p.add_argument("--lengths", type=int, nargs="+", default=[32, 128, 512])
    p.add_argument("--scopes", nargs="+", choices=["ffn", "encoder"], default=["ffn", "encoder"])
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--attention", choices=["eager", "sdpa"], default="eager")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--require-gpu-name", help="Fail if the active GPU name does not contain this text")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if min(args.batches + args.lengths + [args.samples, args.rounds]) < 1 or args.warmup < 1:
        p.error("Shapes, samples, rounds and warmup must be positive")
    if args.layer < 0:
        p.error("Layer must be non-negative")
    return args


def run(args):
    import torch
    from transformers import BertModel
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Install CUDA-enabled PyTorch and verify the GPU driver.")
    if args.require_gpu_name and args.require_gpu_name.lower() not in torch.cuda.get_device_name().lower():
        raise SystemExit("Active GPU does not match --require-gpu-name")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit("Output directory is not empty; choose a new run directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = getattr(torch, args.dtype)
    model = BertModel.from_pretrained(args.model, revision=args.revision,
                                     local_files_only=args.local_files_only,
                                     attn_implementation=args.attention,
                                     add_pooling_layer=False).eval().to(device="cuda", dtype=dtype)
    if args.layer >= len(model.encoder.layer):
        raise SystemExit("Layer exceeds model depth")
    if max(args.lengths) > model.config.max_position_embeddings:
        raise SystemExit("Sequence exceeds model position limit")
    layer = model.encoder.layer[args.layer]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                           cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    local_source_path = Path(args.model) / "SOURCE.json"
    local_source = json.loads(local_source_path.read_text(encoding="utf-8")) if local_source_path.is_file() else {}
    metadata = {"status": "running", "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "source_commit": commit, "source_dirty": bool(dirty),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "model_commit": getattr(model.config, "_commit_hash", None) or local_source.get("revision"),
                "model_source": local_source.get("model", args.model),
                "model_config": model.config.to_dict(), "environment": collect(),
                "timing": "CUDA event stream elapsed (may include host submission gaps) + synchronized wall time; no profiler during samples",
                "input": "fixed-seed synthetic token IDs, full valid attention mask; FFN captures actual model activations",
                "tf32": False,
                "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                "correctness": "repeat stability only; candidate equivalence is not implemented"}

    def save_meta():
        (args.out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    save_meta()
    fields = ["scope", "dtype", "batch", "sequence", "round", "trial", "gpu_ms", "wall_ms", "repeat_max_abs"]
    try:
        with (args.out / "raw.csv").open("w", encoding="utf-8", newline="") as stream, torch.inference_mode():
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for batch in args.batches:
                for sequence in args.lengths:
                    ids = torch.randint(0, model.config.vocab_size, (batch, sequence), device="cuda")
                    mask = torch.ones_like(ids)
                    captured = []

                    def capture(_module, inputs):
                        captured.append(inputs[0].detach())

                    handle = layer.intermediate.register_forward_pre_hook(capture)
                    try:
                        model(input_ids=ids, attention_mask=mask)
                    finally:
                        handle.remove()
                    hidden = captured.pop()

                    def ffn():
                        return layer.output(layer.intermediate(hidden), hidden)

                    def encoder():
                        return model(input_ids=ids, attention_mask=mask).last_hidden_state

                    for scope in args.scopes:
                        fn = ffn if scope == "ffn" else encoder
                        ref = fn().clone()
                        repeated = fn()
                        if not torch.isfinite(ref).all().item() or not torch.isfinite(repeated).all().item():
                            raise RuntimeError("Non-finite baseline output")
                        error = (repeated.float() - ref.float()).abs().max().item()
                        torch.testing.assert_close(repeated, ref, rtol=1e-4 if dtype == torch.float32 else 1e-2,
                                                   atol=1e-5 if dtype == torch.float32 else 1e-3)
                        del ref, repeated
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        for round_id in range(args.rounds):
                            for _ in range(args.warmup):
                                fn()
                            torch.cuda.synchronize()
                            for trial in range(args.samples):
                                wall_start = time.perf_counter_ns()
                                start.record()
                                output = fn()
                                end.record()
                                end.synchronize()
                                wall_ms = (time.perf_counter_ns() - wall_start) / 1e6
                                writer.writerow(dict(scope=scope, dtype=args.dtype, batch=batch, sequence=sequence,
                                                     round=round_id, trial=trial, gpu_ms=start.elapsed_time(end),
                                                     wall_ms=wall_ms, repeat_max_abs=error))
                            stream.flush()
                        if args.profile:
                            with ffn_ranges(model), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                                   torch.profiler.ProfilerActivity.CUDA],
                                                        record_shapes=True, profile_memory=True,
                                                        with_stack=True) as profiler:
                                for _ in range(3):
                                    with torch.profiler.record_function(f"bert_{scope}"):
                                        output = fn()
                                    profiler.step()
                                torch.cuda.synchronize()
                            name = f"{scope}-{args.dtype}-b{batch}-s{sequence}"
                            trace_path = args.out / f"{name}.trace.json"
                            profiler.export_chrome_trace(str(trace_path))
                            trace = json.loads(trace_path.read_text(encoding="utf-8"))
                            kernels = sum("kernel" in str(event.get("cat", "")).lower()
                                          for event in trace.get("traceEvents", []))
                            metadata.setdefault("profile_cuda_kernel_events", {})[name] = kernels
                            if not kernels:
                                raise RuntimeError("Profiler trace contains no CUDA kernel events")
                            (args.out / f"{name}.kernels.json").write_text(
                                json.dumps(kernel_summary(trace), ensure_ascii=False, indent=2), encoding="utf-8")
                            (args.out / f"{name}.profiler.txt").write_text(
                                profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=80), encoding="utf-8")
                            (args.out / f"{name}.operators.json").write_text(
                                json.dumps(operator_summary(profiler), ensure_ascii=False, indent=2), encoding="utf-8")
                        print(f"Completed {scope}: B={batch} S={sequence} {args.dtype}", flush=True)
                        del output
                    del hidden, ids, mask
        metadata["status"] = "completed"
        metadata["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        metadata["environment_end"] = collect()
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error_type"] = type(exc).__name__
        raise
    finally:
        save_meta()


if __name__ == "__main__":
    run(parse_args())
