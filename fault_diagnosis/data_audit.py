"""Deterministic pilot selection and conservative, reproducible intake checks.

This module does not approve data or infer gold labels from model outputs.
Raw bodies, comments and answers belong in a private data directory.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

SEED = 'fault-diagnosis-d1-20261212-v1'
ENGINES = ('nvidia/tensorrt-llm', 'deepspeedai/deepspeed', 'mlc-ai/mlc-llm',
           'vllm-project/vllm', 'ggml-org/llama.cpp')
FIX = re.compile(r'(?im)^\s*(?:#{1,6}\s*)?(?:solution|resolution|root cause|workaround|potential fix|fixed by|solved)\s*[:\n]|\b(?:this (?:was|is) (?:fixed|resolved)|i (?:fixed|solved) (?:it|this))\b')
REPAIR_HINT = re.compile(r'\b(?:fix(?:es|ed) (?:the|this) (?:issue|problem)|may solve the issue|needs to be pinned)\b', re.I)
GPU = re.compile(r'cuda|\bgpu\b|cudnn|cublas|nccl|tensorrt|device-side|\.cu\b', re.I)
LINK = re.compile(r'https://github\.com/([\w.-]+/[\w.-]+)/(?:issues|pull)/(\d+)')
LOCAL_LINK = re.compile(r'(?<![\w/])#(\d+)\b')


def canonical_repo(repo):
    repo = repo.lower()
    return {'ggerganov/llama.cpp': 'ggml-org/llama.cpp',
            'microsoft/deepspeed': 'deepspeedai/deepspeed'}.get(repo, repo)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows), encoding='utf-8')


def select_pilot(rows):
    """14 per engine plus 15 CUDA and 15 PyTorch URL strata, fixed before fetch."""
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate candidate IDs')
    buckets = defaultdict(list)
    for row in rows:
        if row['source'] == 'LLM-Inference-Bugs':
            key = canonical_repo(row['id'].rsplit('#', 1)[0])
            # The historical ggerganov repository now redirects to ggml-org.
        else:
            url = row.get('source_url', '').lower()
            key = 'qa-pytorch' if 'pytorch' in url else 'qa-cuda' if 'cuda' in url else 'qa-other'
        buckets[key].append(row)
    selected = []
    for key, count in [(e, 14) for e in ENGINES] + [('qa-pytorch', 15), ('qa-cuda', 15)]:
        values = sorted(buckets[key], key=lambda r: digest((SEED + '\0' + r['id']).encode()))
        if len(values) < count:
            raise ValueError(f'Not enough candidates for {key}: {len(values)} < {count}')
        selected.extend(dict(r, review_stratum=key) for r in values[:count])
    return selected


def parse_root_causes(raw):
    return sorted({x.strip() for x in raw.split('@@') if x.strip()})


def inspect_case(record):
    """Mechanical checks only; these never promote records to usable."""
    body = record.get('body', '')
    title = record.get('title', '')
    flags = []
    if record['download_status'] != 'downloaded':
        flags.append('download_incomplete')
    if not body:
        flags.append('empty_body')
    if not GPU.search(title + '\n' + body):
        flags.append('no_gpu_signal')
    if FIX.search(body):
        flags.append('possible_answer_in_input')
    if REPAIR_HINT.search(body):
        flags.append('input_contains_repair_hint')
    if record.get('is_pull_request'):
        flags.append('pull_request_not_incident_input')
    if record.get('comments_complete') is False:
        flags.append('incomplete_target_discussion')
    if record.get('body_history_verified') is not True:
        flags.append('initial_body_unverified')
    if record.get('rights_status') != 'reviewed':
        flags.append('rights_not_reviewed')
    all_text = body + '\n' + record.get('target_text', '')
    links = {canonical_repo(repo) + '#' + number for repo, number in LINK.findall(all_text)}
    if '#' in record['id']:
        repo = canonical_repo(record['id'].rsplit('#', 1)[0])
        links.update(repo + '#' + number for number in LOCAL_LINK.findall(all_text))
    return {
        'id': record['id'], 'source_url': record['source_url'],
        'review_stratum': record['review_stratum'],
        'raw_artifacts': record.get('raw_artifacts', []),
        'input_sha256': digest((title + '\n' + body).encode()),
        'input_chars': len(title + '\n' + body),
        'created_at': record.get('created_at'), 'updated_at': record.get('updated_at'),
        'root_causes': parse_root_causes(record.get('root_cause_original', '')),
        'root_cause_original': record.get('root_cause_original'),
        'related_problem_ids': sorted(links),
        'quality_flags': flags, 'state': 'pending', 'training_approved': False,
        'rights_status': record.get('rights_status', 'unreviewed'),
        'license_metadata': record.get('license_metadata', {}),
        'label_evidence_status': 'requires_individual_review',
        'reviewer': 'deterministic_intake_checks_not_human_review',
    }


def connected_groups(manifest):
    """Conservatively merge identical input and explicit issue/fix links, including shared external links."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    for row in manifest:
        key = row['id'].lower()
        find(key)
        if row.get('input_chars', 2) > 1:
            union(key, 'input:' + row['input_sha256'])
        for linked in row['related_problem_ids']:
            union(key, linked)
    members = defaultdict(list)
    for row in manifest:
        members[find(row['id'].lower())].append(row['id'])
    return [sorted(ids) for ids in sorted(members.values(), key=lambda ids: sorted(ids)[0])]


def audit(records, out):
    out = Path(out)
    manifest = [inspect_case(row) for row in records]
    if len({r['id'] for r in manifest}) != len(manifest):
        raise ValueError('Duplicate snapshot IDs')
    write_jsonl(out / 'dataset_manifest.jsonl', manifest)
    groups = connected_groups(manifest)
    write_json(out / 'split_manifest.json', {
        'status': 'blocked_before_split', 'reason': 'rights, initial input and label support pending; no approved records',
        'train': [], 'dev': [], 'test': [], 'cross_engine': [],
        'provisional_link_groups': groups, 'near_duplicate_review_complete': False,
        'training_approved': False,
    })
    summary = {
        'records': len(manifest), 'download_status': dict(Counter(r['download_status'] for r in records)),
        'strata': dict(Counter(r['review_stratum'] for r in manifest)),
        'flags': dict(Counter(f for r in manifest for f in r['quality_flags'])),
        'root_label_counts': dict(Counter(l for r in manifest for l in r['root_causes'])),
        'provisional_link_groups': len(groups), 'usable_records': 0,
        'human_reviewed_records': 0, 'training_approved': False,
        'scope': '100-case pilot intake; not full 1698-candidate validation',
    }
    write_json(out / 'intake_summary.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--snapshots', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(audit(read_jsonl(args.snapshots), args.out), ensure_ascii=False))


if __name__ == '__main__':
    main()
