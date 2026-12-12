"""Build a research split only from individually reviewed, traceable records."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from .data_audit import read_jsonl, write_json, write_jsonl, digest, parse_root_causes, canonical_repo, LINK, LOCAL_LINK, connected_groups

COMPATIBILITY = {'Incompatible Backend', 'Incompatible Model', 'Incompatible Version'}
IMPLEMENTATION = {'Incorrect Algorithm Implementation', 'Incorrect Conditional Logic', 'Incorrect Assignment',
                  'Incorrect Type', 'Concurrency Issue', 'Incorrect Cache Management', 'Incorrect Exception Handling',
                  'Incorrect Multi-device Management', 'Incorrect Request Parsing', 'Incorrect Formatting',
                  'Incorrect Resource Allocation', 'Incorrect Tokenization', 'Incorrect Detokenization',
                  'Incorrect Character Encoding', 'Incorrect Synchronization', 'Incorrect Job Context Management'}


def mapped_category(raw):
    labels = set(parse_root_causes(raw))
    if labels and labels <= COMPATIBILITY:
        return 'compatibility'
    if labels and labels <= IMPLEMENTATION:
        return 'implementation'
    raise ValueError('Outside registered mapping: ' + raw)


def checked_json(root, path, sha):
    p = (root / path).resolve()
    if root.resolve() not in p.parents or digest(p.read_bytes()) != sha:
        raise ValueError('Invalid raw artifact: ' + path)
    return json.loads(p.read_bytes())


def admitted_snapshot_matches(snapshots, admitted, sha):
    raw = ('\n'.join(json.dumps(r, ensure_ascii=False) for r in snapshots if r['id'] in admitted) + '\n').encode('utf-8')
    # Review packets were saved by native text writers on Linux or Windows.
    # Only JSONL delimiters differ; embedded newlines are JSON-escaped.
    return sha in {digest(raw), digest(raw.replace(b'\n', b'\r\n'))}


def build(args):
    snapshots = read_jsonl(args.snapshots / 'snapshots.jsonl')
    histories = {r['id']: r for r in read_jsonl(args.history / 'github-history.jsonl')}
    reviews = json.loads(args.reviews.read_text(encoding='utf-8'))
    rights = {r['repo']: r for r in json.loads(args.rights.read_text(encoding='utf-8'))}
    dedup = json.loads(args.dedup_review.read_text(encoding='utf-8'))
    if not dedup['review_complete'] or dedup['review_sha256'] != digest(args.reviews.read_bytes()):
        raise ValueError('Stale or incomplete near-duplicate review')
    admitted = {r['id']: r for r in reviews if r['state'] == 'usable'}
    if len({r['id'] for r in reviews}) != len(reviews):
        raise ValueError('Duplicate reviews')
    if not admitted_snapshot_matches(snapshots, admitted, dedup['snapshot_sha256']):
        raise ValueError('Near-duplicate review does not match admitted snapshot bytes')
    rows = []
    all_links = []
    for r in snapshots:
        text = r.get('body', '') + '\n' + r.get('target_text', '')
        repo = canonical_repo(r['id'].split('#')[0])
        links = {canonical_repo(p) + '#' + n for p, n in LINK.findall(text)}
        links.update(repo + '#' + n for n in LOCAL_LINK.findall(text))
        links.update('commit:' + canonical_repo(p) + '/' + sha.lower() for p, sha in re.findall(r'https://github.com/([\w.-]+/[\w.-]+)/commit/([0-9a-fA-F]{7,40})', text))
        if r['id'] in admitted:
            links.add('family:' + admitted[r['id']]['family'])
        for a,b in dedup['manual_merge_pairs']:
            if r['id']==a:links.add(b)
        all_links.append(dict(id=r['id'], related_problem_ids=sorted(links), input_sha256=digest(r.get('body','').encode()), input_chars=len(r.get('body',''))))
        if r['id'] not in admitted:
            continue
        review = admitted[r['id']]
        h = histories[r['id']]
        if h['status'] != 'unedited_body' or h['original_body'] != r['body']:
            raise ValueError('Initial input unavailable or snapshot mismatch: ' + r['id'])
        if r['download_status'] != 'downloaded' or not r['comments_complete'] or r.get('is_pull_request'):
            raise ValueError('Incomplete issue: ' + r['id'])
        for artifact in r['raw_artifacts']:
            checked_json(args.snapshots, artifact['path'], artifact['sha256'])
        checked_json(args.history, h['raw_path'], h['raw_sha256'])
        evidence = r['body'] if review['support_comment'] == -1 else r['comments'][review['support_comment']]['body']
        if review['quote'] not in evidence:
            raise ValueError('Unsupported quote: ' + r['id'])
        if repo not in rights:
            raise ValueError('Missing source rights: ' + repo)
        if r['created_at'] < rights[repo]['earliest_candidate']:
            raise ValueError('License record too recent: ' + repo)
        right=rights[repo]
        if not right.get('reviewed_for_local_research') or r['created_at'] > right['latest_candidate']:
            raise ValueError('Rights review missing or out of range')
        licenses=[right['historical_license_spdx']]+[c['spdx'] for c in right['change_licenses']]
        if not set(licenses)<={'MIT','Apache-2.0'}:
            raise ValueError('Unreviewed license')
        for name in ('current_receipt','historical_receipt','commit_receipt','change_receipt'):
            receipt=right[name]
            checked_json(args.rights.parent,receipt['path'],receipt['sha256'])
        for change in right['change_licenses']:
            receipt=change['receipt']
            checked_json(args.rights.parent,receipt['path'],receipt['sha256'])
        rows.append(dict(id=r['id'], source_url=r['source_url'], engine=repo, input=r['body'],
                         category=mapped_category(r['root_cause_original']), original_labels=parse_root_causes(r['root_cause_original']),
                         created_at=r['created_at'], input_sha256=digest(r['body'].encode()),
                         raw_artifacts=r['raw_artifacts'], history=h, review=review,
                         rights=rights[repo], training_approved=True, target_certainty='author_category_hypothesis_not_confirmed'))
    if len(rows) != len(admitted):
        raise ValueError('Admitted IDs missing from snapshots')
    groups = connected_groups(all_links)
    group_id = {case: 'g-' + digest('\n'.join(members).encode())[:16] for members in groups for case in members}
    # Holdout is group-wide: connected non-holdout cases cannot enter train or dev.
    cross = {group_id[r['id']] for r in rows if r['engine'] == args.holdout}
    regular = defaultdict(list)
    for r in rows:
        r['group'] = group_id[r['id']]
        regular[r['group']].append(r)
    split_groups = defaultdict(list)
    for group, members in regular.items():
        if group in cross:
            split_groups['cross_engine'].append(group)
        else:
            split_groups['remaining'].append(group)
    # Deterministic per-category allocation, selecting by hash, never model performance.
    buckets = defaultdict(list)
    for group in split_groups.pop('remaining', []):
        categories = '+'.join(sorted({r['category'] for r in regular[group]}))
        buckets[categories].append(group)
    for key, values in buckets.items():
        values.sort(key=lambda g: digest(('fault-diagnosis-binary-v1\0' + g).encode()))
        n = len(values)
        if n < 5:
            # Mixed-label or rare group strata remain in train, with disclosed counts.
            split_groups['train'].extend(values)
            continue
        n_test = max(1, round(n * .2)); n_dev = max(1, round(n * .2))
        split_groups['test'].extend(values[:n_test])
        split_groups['dev'].extend(values[n_test:n_test+n_dev])
        split_groups['train'].extend(values[n_test+n_dev:])
    split_of = {g:s for s, values in split_groups.items() for g in values}
    quarantine = []
    if getattr(args, 'previous', None):
        previous_freeze = json.loads((args.previous / 'freeze.json').read_text(encoding='utf-8'))
        for name, sha in previous_freeze['sha256'].items():
            if digest((args.previous / name).read_bytes()) != sha:
                raise ValueError('Prior frozen artifact changed: ' + name)
        previous = read_jsonl(args.previous / 'dataset.jsonl')
        prior = defaultdict(set)
        for old in previous:
            prior[group_id[old['id']]].add(old['split'])
        split_groups = defaultdict(list)
        buckets = defaultdict(list)
        for group, members in regular.items():
            seen = prior[group]
            if seen & {'test', 'cross_engine'}:
                quarantine.extend(members)
            elif seen:
                # A newly merged old train/dev family stays development-only.
                split_groups['train' if 'train' in seen else 'dev'].append(group)
            elif group in cross:
                split_groups['cross_engine'].append(group)
            else:
                buckets['+'.join(sorted({r['category'] for r in members}))].append(group)
        for key, values in buckets.items():
            values.sort(key=lambda g: digest(('fault-diagnosis-binary-v2\0' + g).encode()))
            n = len(values)
            if n < 3:
                split_groups['train'].extend(values)
                continue
            n_test = max(1, round(n * .25)); n_dev = max(1, round(n * .25))
            split_groups['test'].extend(values[:n_test])
            split_groups['dev'].extend(values[n_test:n_test+n_dev])
            split_groups['train'].extend(values[n_test+n_dev:])
        split_of = {g:s for s, values in split_groups.items() for g in values}
        rows = [r for r in rows if r['group'] in split_of]
    for r in rows:
        r['split'] = split_of[r['group']]
    for split in ('train','dev','test','cross_engine'):
        if {r['category'] for r in rows if r['split']==split} != {'compatibility','implementation'}:
            raise ValueError('Both categories required in '+split)
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / 'dataset.jsonl', rows)
    if getattr(args, 'previous', None):
        write_json(args.out / 'quarantine.json', [dict(id=r['id'], group=r['group']) for r in quarantine])
        write_json(args.out / 'previous_binding.json', dict(dataset_sha256=digest((args.previous/'dataset.jsonl').read_bytes()),
                   freeze_sha256=digest((args.previous/'freeze.json').read_bytes()), quarantined=len(quarantine)))
    write_json(args.out / 'split_manifest.json', dict(holdout=args.holdout, groups=split_groups,
               counts={s:dict(Counter(r['category'] for r in rows if r['split']==s)) for s in split_groups},
               local_frozen_evaluation_not_blind=True))
    write_json(args.out / 'case_review.json', reviews)
    write_json(args.out / 'dedup_review.json', dedup)
    write_json(args.out / 'freeze.json', dict(sha256={p.name:digest(p.read_bytes()) for p in args.out.iterdir() if p.is_file()},
               sources=dict(snapshots=digest((args.snapshots/'snapshots.jsonl').read_bytes()),
                            history=digest((args.history/'github-history.jsonl').read_bytes()),
                            reviews=digest(args.reviews.read_bytes()), rights=digest(args.rights.read_bytes()),
                            dedup_review=digest(args.dedup_review.read_bytes())),
               categories=['compatibility','implementation'], groups=len({r['group'] for r in rows}), cases=len(rows),
               mapping=dict(compatibility=sorted(COMPATIBILITY),implementation=sorted(IMPLEMENTATION))))
    print(json.dumps(dict(cases=len(rows),groups=len({r['group'] for r in rows}),splits={s:len(v) for s,v in split_groups.items()})), flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--snapshots',type=Path,required=True)
    p.add_argument('--history',type=Path,required=True)
    p.add_argument('--reviews',type=Path,required=True)
    p.add_argument('--rights',type=Path,required=True)
    p.add_argument('--dedup-review',type=Path,required=True)
    p.add_argument('--holdout',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--previous',type=Path,help='Prior frozen iteration; quarantine all exposed test families')
    build(p.parse_args())


if __name__=='__main__':
    main()
