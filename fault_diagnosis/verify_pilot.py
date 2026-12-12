"""Offline verification of all raw bytes, selected IDs and published taxonomy."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .data_audit import canonical_repo, digest, read_jsonl, write_json


def verify(root, taxonomy, reviews):
    root = Path(root).resolve()
    rows = read_jsonl(root / 'snapshots.jsonl')
    selected = json.loads((root / 'selection.json').read_text(encoding='utf-8'))
    if len({r['id'] for r in rows}) != len(rows) or set(selected['ids']) != {r['id'] for r in rows}:
        raise ValueError('Snapshot IDs do not match frozen selection')
    checked = {}
    for row in rows:
        for artifact in row.get('raw_artifacts', []):
            path = (root / artifact['path']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Artifact path outside snapshot root')
            if digest(path.read_bytes()) != artifact['sha256']:
                raise ValueError('Raw artifact hash mismatch: ' + artifact['path'])
            checked[artifact['path']] = artifact['sha256']
    with Path(taxonomy).open(encoding='utf-8-sig', newline='') as stream:
        published = list(csv.DictReader(stream))
    labels = {}
    for item in published:
        repo, number = item['URL'].split('github.com/')[1].split('/issues/')
        labels[canonical_repo(repo) + '#' + number] = item['Root Cause(s)']
    count = 0
    for row in rows:
        if row['source'] == 'LLM-Inference-Bugs':
            if labels[row['id']] != row['root_cause_original']:
                raise ValueError('Taxonomy differs: ' + row['id'])
            count += 1
    review_rows = read_jsonl(reviews)
    if len(review_rows) != len(rows) or {r['id'] for r in review_rows} != {r['id'] for r in rows}:
        raise ValueError('Reviews must cover each selected ID exactly once')
    for review in review_rows:
        if review['training_approved'] or review['state'] == 'usable':
            raise ValueError('This pilot has no training-approved records')
        for ref in review['evidence_refs']:
            if checked.get(ref['path']) != ref['sha256']:
                raise ValueError('Review refers to unverified bytes')
            value = json.loads((root / ref['path']).read_bytes())
            for part in ref['pointer'].lstrip('/').split('/'):
                key = part.replace('~1', '/').replace('~0', '~')
                value = value[int(key)] if isinstance(value, list) else value[key]
            if not isinstance(value, (str, type(None))):
                raise ValueError('Review pointer must locate a text body')
    return dict(records=len(rows), unique_verified_raw_files=len(checked),
                raw_files=checked, published_taxonomy_rows=len(published), matched_taxonomy_rows=count,
                taxonomy_sha256=digest(Path(taxonomy).read_bytes()),
                snapshot_sha256=digest((root / 'snapshots.jsonl').read_bytes()),
                reviews_sha256=digest(Path(reviews).read_bytes()),
                review_states=dict(Counter(r['state'] for r in review_rows)),
                review_scopes=dict(Counter(r['review_scope'] for r in review_rows)),
                downloaded=dict(Counter(r['download_status'] for r in rows)), training_approved=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--taxonomy', type=Path, required=True)
    p.add_argument('--reviews', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = verify(args.root, args.taxonomy, args.reviews)
    write_json(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'raw_files'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
