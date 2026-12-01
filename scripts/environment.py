"""Collect reproducibility metadata without credentials or user files."""
import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return {"returncode": p.returncode, "stdout": p.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False}


def collect():
    data = {"python": sys.version, "platform": platform.platform(), "packages": {}}
    for package in ("torch", "transformers", "safetensors"):
        try:
            data["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            data["packages"][package] = None
    data["nvidia_smi"] = command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    data["gpu_runtime_state"] = command(["nvidia-smi", "--query-gpu=pstate,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks.sm,clocks.mem", "--format=csv"])
    data["nvcc"] = command(["nvcc", "--version"]) if shutil.which("nvcc") else {"available": False}
    if data["packages"]["torch"]:
        import torch
        data["torch_cuda_build"] = torch.version.cuda
        data["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            data["gpus"] = [{"name": torch.cuda.get_device_name(i), "capability": list(torch.cuda.get_device_capability(i))} for i in range(torch.cuda.device_count())]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(collect(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Environment report saved: {args.out}")
