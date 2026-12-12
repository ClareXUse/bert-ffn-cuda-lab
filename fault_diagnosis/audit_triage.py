"""Offline provenance and exposure audit; never approves a training split.

Config paths are resolved relative to the config file. Raw source text remains
local; outputs contain identifiers, decisions and cryptographic receipts only.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from .data_audit import digest, read_jsonl, write_json
from .exposure_graph import exposure_graph
from .freeze_dataset import checked_json
from .triage_review import validate_review


def verify_snapshot(root, row):
    """Bind both REST and normalized-connector snapshots to their saved payloads."""
    payloads = []
    for artifact in row['raw_artifacts']:
        obj = checked_json(root, artifact['path'], artifact['sha256'])
        if (root / artifact['path']).stat().st_size != artifact['bytes']:
            raise ValueError('Raw byte size mismatch: ' + row['id'])
        payloads.append(obj)
    if not payloads:
        raise ValueError('Missing raw source: ' + row['id'])
    if 'results' in payloads[0]:
        results = payloads[0]['results']
        if len(results) != 2 or any(r['status'] != 'fulfilled' or r['value'].get('isError') for r in results):
            raise ValueError('Failed connector acquisition')
        issue = results[0]['value']['structuredContent']['issue']
        comments = results[1]['value']['structuredContent']['comments']
        number = issue['issue_number']
    else:
        issue = payloads[0]
        comments = [c for page in payloads[1:] for c in page]
        number = issue['number']
    if int(row['id'].rsplit('#', 1)[1]) != number or (issue.get('body') or '') != row['body']:
        raise ValueError('Snapshot issue/body mismatch: ' + row['id'])
    if comments != row['comments'] or len(comments) != issue['comments']:
        raise ValueError('Snapshot comment mismatch: ' + row['id'])
    if row.get('target_text', '') != '\n'.join(c.get('body') or '' for c in comments):
        raise ValueError('Snapshot discussion mismatch: ' + row['id'])


def verify_history(root, history, row):
    raw = checked_json(root, history['raw_path'], history['raw_sha256'])
    obj = raw
    for part in history['pointer'].strip('/').split('/'):
        obj = obj[part]
    if history['status'] == 'unedited_body':
        if (obj['lastEditedAt'] is not None or obj['userContentEdits']['totalCount'] != 0 or
                obj['body'] != history['original_body'] or
                (row['download_status'] == 'downloaded' and obj['body'] != row['body']) or
                digest(obj['body'].encode()) != history['original_body_sha256']):
            raise ValueError('Unedited history mismatch: ' + row['id'])


def audit(config_path, out):
    config_path, out = Path(config_path), Path(out)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    base = config_path.parent
    receipts = {config_path.name:dict(bytes=config_path.stat().st_size,sha256=digest(config_path.read_bytes()))}
    def path(value):
        return (base / value).resolve()
    def bind(value):
        p = path(value)
        receipts[value] = dict(bytes=p.stat().st_size, sha256=digest(p.read_bytes()))
        return p
    def read(value):
        return json.loads(bind(value).read_text(encoding='utf-8'))
    snapshots, latest, histories = [], {}, {}
    source_summary = []
    author_labels = defaultdict(set)
    for source in config['sources']:
        source_path = bind(source['snapshots'])
        rows = read_jsonl(source_path)
        hist_path = bind(source['history'])
        hist = {r['id']: r for r in read_jsonl(hist_path)}
        for row in rows:
            if row['download_status'] == 'downloaded' and row.get('comments_complete'):
                verify_snapshot(source_path.parent, row)
            if row['id'] in hist:
                verify_history(hist_path.parent, hist[row['id']], row)
            snapshots.append(row)
            latest[row['id']] = row
            histories[row['id']] = hist.get(row['id'])
            if row.get('root_cause_original') not in (None, '', 'unlabeled'):
                author_labels[row['id']].add(row['root_cause_original'])
        source_summary.append(dict(name=source['name'],records=len(rows),
            history=dict(Counter(r['status'] for r in hist.values()))))
    prior, merges = [], []
    for folder in config['prior_datasets']:
        freeze = read(folder + '/freeze.json')
        for name, sha in freeze['sha256'].items():
            if digest(bind(folder + '/' + name).read_bytes()) != sha:
                raise ValueError('Prior frozen artifact changed: ' + name)
        prior.append(read_jsonl(path(folder + '/dataset.jsonl')))
        merges.extend(read(folder + '/dedup_review.json')['manual_merge_pairs'])
    reviews = [r for name in config['reviews'] for r in read(name)]
    if len({r['id'] for r in reviews}) != len(reviews):
        raise ValueError('Duplicate full review would inflate counts')
    revisits = [r for name in config.get('rereviews', []) for r in read(name)]
    if not {r['id'] for r in revisits} <= {r['id'] for r in reviews}:
        raise ValueError('Revisit must reference a prior full review')
    graph = exposure_graph(snapshots, prior, reviews, merges, config['extra_exposed'])
    rights_summary = []
    for name in config['rights']:
        values = read(name)
        for right in values:
            for field in ('current_receipt', 'historical_receipt', 'commit_receipt', 'change_receipt'):
                receipt = right[field]
                checked_json(path(name).parent, receipt['path'], receipt['sha256'])
                if (path(name).parent / receipt['path']).stat().st_size != receipt['bytes']:
                    raise ValueError('Rights byte size mismatch')
            for change in right['change_licenses']:
                receipt = change['receipt']
                checked_json(path(name).parent, receipt['path'], receipt['sha256'])
            rights_summary.append(dict(repo=right['repo'],historical_license_spdx=right['historical_license_spdx'],
                current_license_spdx=right['current_license_spdx'],earliest_candidate=right['earliest_candidate'],
                latest_candidate=right['latest_candidate'],reviewed_for_local_research=right.get('reviewed_for_local_research',False)))
    candidates = []
    adjudications = read(config['adjudications'])
    if len({r['id'] for r in adjudications}) != len(adjudications):
        raise ValueError('Duplicate candidate adjudication')
    for review in adjudications:
        key = review['id']
        candidate = validate_review(latest[key], histories[key], review)
        candidate['review_status'] = candidate['status']
        candidate.update(graph[key])
        candidate['original_author_labels_all_sources'] = sorted(author_labels[key])
        candidate['source_url'] = latest[key]['source_url']
        candidate['local_research_rights_covered'] = any(
            right['repo'] == key.split('#')[0] and right['reviewed_for_local_research'] and
            right['earliest_candidate'] <= latest[key]['created_at'] <= right['latest_candidate']
            for right in rights_summary)
        candidates.append(candidate)
    current_reviews = {r['id']:r for r in reviews}
    current_reviews.update({r['id']:r for r in revisits})
    summary = dict(source_summary=source_summary,snapshot_versions=len(snapshots),unique_cases=len(latest),
        unique_full_reviews=len(reviews),rereviews=len(revisits),
        review_states_as_first_recorded=dict(Counter(r['state'] for r in reviews)),
        current_review_states=dict(Counter(r['state'] for r in current_reviews.values())),
        exposure_cases=dict(Counter(r['status'] for r in graph.values())),
        exposure_groups=dict(Counter(r['status'] for r in {r['group']:r for r in graph.values()}.values())),
        abstention_candidates=len(candidates),abstention_types=dict(Counter(r['abstention_type'] for r in candidates)),
        abstention_exposure=dict(Counter(r['status'] for r in candidates)),
        training_approved=False,near_duplicate_review_complete=False,new_model_runs=0,
        limitations=['Assistant adjudication, not independent expert labels',
                    'Keyword and short-thread enriched discovery, not prevalence estimation',
                    'Explicit relation graph is not a complete semantic duplicate review',
                    'Insufficient evidence is conditional on initial_body_only text input'])
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'summary.json',summary)
    write_json(out/'candidates.json',candidates)
    write_json(out/'exposure_graph.json',graph)
    write_json(out/'rights_summary.json',rights_summary)
    write_json(out/'source_receipts.json',receipts)
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(audit(args.config,args.out),ensure_ascii=False))


if __name__=='__main__':main()
