"""Record environment and pin model metadata without downloading weights."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import requests

from .data_audit import digest, write_json


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=30)
        return dict(command=args, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(command=args, error=str(exc))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    env = dict(captured_at_utc=datetime.now(timezone.utc).isoformat(), system=platform.platform(),
               python=sys.version, executable=sys.executable, packages=packages,
               disks={drive: shutil.disk_usage(drive)._asdict() for drive in ('C:/', 'D:/', 'E:/')},
               gpu=command(['nvidia-smi']), git=command(['git', 'rev-parse', 'HEAD']),
               branch=command(['git', 'branch', '--show-current']))
    write_json(args.out / 'environment.json', env)
    model = 'Qwen/Qwen2.5-3B-Instruct'
    response = requests.get('https://huggingface.co/api/models/' + model, timeout=45)
    response.raise_for_status()
    info = response.json()
    revision = info['sha']
    root = args.out / 'model-metadata'
    root.mkdir(exist_ok=True)
    (root / 'api-info.json').write_bytes(response.content)
    files = []
    # No model tensor or tokenizer vocabulary is fetched at this stage.
    for name in ('config.json', 'tokenizer_config.json', 'generation_config.json', 'LICENSE', 'README.md'):
        url = f'https://huggingface.co/{model}/resolve/{revision}/{name}'
        response = requests.get(url, timeout=45)
        response.raise_for_status()
        (root / name).write_bytes(response.content)
        files.append(dict(path=name, url=url, bytes=len(response.content), sha256=digest(response.content)))
    config = json.loads((root / 'config.json').read_bytes())
    write_json(args.out / 'model_manifest.json', dict(
        model=model, revision=revision, tokenizer_revision=revision,
        license_metadata=info.get('cardData', {}).get('license'),
        license_name=(root / 'LICENSE').read_text(encoding='utf-8').splitlines()[0],
        estimated_bf16_tensor_bytes=2 * info.get('safetensors', {}).get('total', 0),
        safetensors=info.get('safetensors'), repository_files=[x['rfilename'] for x in info['siblings']],
        downloaded_metadata=files, downloaded_weights=False, config=config,
        fp16_kv_bytes_per_token=2 * config['num_hidden_layers'] * config['num_key_value_heads'] *
        (config['hidden_size'] // config['num_attention_heads']) * 2))
    print('environment saved; model revision', revision, 'metadata only', flush=True)


if __name__ == '__main__':
    main()
