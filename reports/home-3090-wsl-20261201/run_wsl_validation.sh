#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
run="${BERT_RUN_DIR:-results/home-3090-wsl-reproduction}"
.venv/bin/python - <<'PY'
import hashlib,pathlib,torch
p=pathlib.Path('models/bert-base-uncased/model.safetensors')
h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert h=='68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3'
print('Model SHA256 verified',h)
print('torch',torch.__version__,'CUDA',torch.version.cuda,'GPU',torch.cuda.get_device_name())
print('supported profiler activities',torch.profiler.supported_activities())
assert torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities()
PY
.venv/bin/python scripts/environment.py --out "$run/environment.json"
~/.local/bin/uv pip freeze --python .venv/bin/python > "$run/requirements-observed.txt"
.venv/bin/python -m unittest discover -s tests -v
common=(--model models/bert-base-uncased --local-files-only --require-gpu-name 3090)
.venv/bin/python scripts/benchmark.py "${common[@]}" --batches 1 --lengths 32 --warmup 5 --samples 10 --rounds 1 --scopes ffn --out "$run/smoke"
.venv/bin/python scripts/benchmark.py "${common[@]}" --batches 1 --lengths 128 --samples 10 --rounds 1 --profile --out "$run/profile"
.venv/bin/python scripts/summarize.py "$run/profile/raw.csv" --out "$run/profile/summary.csv"
.venv/bin/python scripts/validate_run.py "$run/profile"
.venv/bin/python scripts/benchmark.py "${common[@]}" --out "$run/fp32"
.venv/bin/python scripts/benchmark.py "${common[@]}" --dtype float16 --out "$run/fp16"
for scope in smoke fp32 fp16; do
 .venv/bin/python scripts/summarize.py "$run/$scope/raw.csv" --out "$run/$scope/summary.csv"
 .venv/bin/python scripts/validate_run.py "$run/$scope"
 .venv/bin/python scripts/check_run.py "$run/$scope"
done
