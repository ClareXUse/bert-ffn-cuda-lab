"""Fetch the published inference candidate pool, preserving prior pilot bytes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from .collect_pilot import Fetcher
from .data_audit import read_jsonl, write_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed-cache', type=Path)
    a = p.parse_args()
    rows = [r for r in read_jsonl(a.index) if r['source'] == 'LLM-Inference-Bugs']
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate IDs')
    a.out.mkdir(parents=True, exist_ok=True)
    if a.seed_cache:
        (a.out / 'raw').mkdir(exist_ok=True)
        for source in (a.seed_cache / 'raw').glob('*.json'):
            target = a.out / 'raw' / source.name
            if not target.exists():
                shutil.copyfile(source, target)
    write_jsonl(a.out / 'selected_index.jsonl', rows)
    fetcher = Fetcher(a.out)
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record in pool.map(fetcher.github, rows):
            results.append(record)
            if len(results) % 25 == 0:
                write_jsonl(a.out / 'snapshots.jsonl', results)
                print('Pool progress', len(results), '/', len(rows), flush=True)
    write_jsonl(a.out / 'snapshots.jsonl', results)


if __name__ == '__main__':
    main()
