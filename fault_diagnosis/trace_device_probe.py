"""Small TorchScript device experiment; not a historical incident reproduction."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import torch


class DeviceFactory(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)

    def forward(self, value):
        return value + self.bias + torch.ones(value.size(), device=value.device)


def run(out: Path) -> dict:
    if out.exists():
        raise ValueError('Use a fresh output directory to preserve prior measurements')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no substitute CPU result')
    out.mkdir(parents=True)
    before = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu',
                                      '--format=csv,noheader,nounits'], text=True)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    cpu_input = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    gpu_input = cpu_input.to('cuda')
    expected = gpu_input + 1
    model = DeviceFactory().eval()
    cpu_path, gpu_path = out / 'cpu_traced.pt', out / 'gpu_traced.pt'
    with torch.inference_mode():
        cpu_trace = torch.jit.trace(model, cpu_input, check_trace=True)
        cpu_ok = torch.equal(cpu_trace(cpu_input), cpu_input + 1)
        cpu_trace.save(str(cpu_path))
        migrated = torch.jit.load(str(cpu_path), map_location='cuda')
        migration_error = None
        try:
            migrated(gpu_input)
            torch.cuda.synchronize()
        except RuntimeError as error:
            migration_error = str(error)
        model = model.to('cuda')
        eager_ok = torch.equal(model(gpu_input), expected)
        gpu_trace = torch.jit.trace(model, gpu_input, check_trace=True)
        gpu_trace.save(str(gpu_path))
        restored = torch.jit.load(str(gpu_path), map_location='cuda')
        fixed_output = restored(gpu_input)
        torch.cuda.synchronize()
        fixed_ok = torch.equal(fixed_output, expected)
    (out / 'cpu_graph.txt').write_text(str(cpu_trace.graph), encoding='utf-8')
    (out / 'gpu_graph.txt').write_text(str(gpu_trace.graph), encoding='utf-8')
    result = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), torch_version=torch.__version__,
                  cuda_runtime=torch.version.cuda, gpu=torch.cuda.get_device_name(), nvidia_smi_before=before.strip(),
                  cpu_trace_cpu_input_equal=cpu_ok, eager_cuda_equal=eager_ok,
                  cpu_trace_loaded_to_cuda_error=migration_error,
                  device_mismatch_observed=bool(migration_error and 'same device' in migration_error and 'cpu' in migration_error and 'cuda' in migration_error),
                  gpu_trace_loaded_to_cuda_equal=fixed_ok,
                  input_shape=[2, 4], expected_value_rule='input + 1',
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='Authored minimal device-factory mechanism probe on current environment, not original ALBEF model or historical PyTorch',
                  diagnosis_model_runs=0, training_steps=0, performance_claim=False)
    result['expected_pattern_passed'] = all([cpu_ok, eager_ok, result['device_mismatch_observed'], fixed_ok])
    (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out)
    print(json.dumps({k: v for k, v in result.items() if k != 'cpu_trace_loaded_to_cuda_error'}, ensure_ascii=False))
    if not result['expected_pattern_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
