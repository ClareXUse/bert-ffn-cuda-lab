"""Extend a frozen exposure graph with archived Q&A without splitting old families.

Links are conservative isolation evidence, not proof of identical root causes.
All discussion versions participate, including excluded/non-training records.
"""
from collections import defaultdict
import html
import re

from .data_audit import canonical_repo, connected_groups, digest, LOCAL_LINK
from .exposure_graph import canonical_id

GH = re.compile(r'https?://(?:www\.)?github\.com/([\w.-]+/[\w.-]+)/(?:issues|pull)/(\d+)', re.I)
COMMIT = re.compile(r'https?://(?:www\.)?github\.com/([\w.-]+/[\w.-]+)/commit/([0-9a-f]{7,40})\b', re.I)
QUESTION = re.compile(r'https?://(?:www\.)?stackoverflow\.com/(?:questions|q)/(\d+)', re.I)
ANSWER = re.compile(r'https?://(?:www\.)?stackoverflow\.com/(?:a|answers)/(\d+)', re.I)
RANK = {'unexposed': 0, 'development_only': 1, 'quarantined': 2}


def question_texts(row):
    """Keep answer text for isolation only; this is never model input."""
    if row.get('status') != 'downloaded':
        return []
    texts = [row['question'].get('title', ''), row['question']['body']]
    texts += [r.get('body', '') for r in row['question_revisions']]
    texts += [r.get('title', '') for r in row['question_revisions']]
    texts += [a['body'] for a in row['answers']]
    texts += [c['body'] for cc in row['comments'].values() for c in cc]
    return texts


def extend_graph(github_snapshots, threads, prior):
    entries, aliases, commits = {}, {}, defaultdict(set)
    provenance = defaultdict(set)

    def entry(key):
        return entries.setdefault(key, dict(id=key, related_problem_ids=set(), input_chars=0))

    def link(key, target, kind):
        entry(key)['related_problem_ids'].add(target)
        provenance[key, target].add(kind)

    def scan(key, texts, repo=None):
        for text in texts:
            text = html.unescape(text)
            for owner, number in GH.findall(text):
                link(key, canonical_repo(owner) + '#' + number, 'github_issue_or_pull')
            if repo:
                for number in LOCAL_LINK.findall(text):
                    link(key, repo + '#' + number, 'github_local_reference')
            for number in QUESTION.findall(text):
                link(key, 'so-' + number, 'stackoverflow_question')
            for number in ANSWER.findall(text):
                link(key, aliases.get(number, 'so-answer-' + number), 'stackoverflow_answer')
            for owner, sha in COMMIT.findall(text):
                owner, sha = canonical_repo(owner), sha.lower()
                commits[owner].add(sha)
                link(key, 'commit:' + owner + '/' + sha, 'github_commit')

    thread_ids = [r['id'] for r in threads]
    if len(thread_ids) != len(set(thread_ids)):
        raise ValueError('Duplicate question threads')
    for row in threads:
        key = row['id']
        if not re.fullmatch(r'so-[1-9]\d*', key):
            raise ValueError('Invalid Q&A identity')
        entry(key)
        if row.get('status') == 'downloaded':
            if key != 'so-' + str(row['question']['question_id']):
                raise ValueError('Question identity mismatch')
            for answer in row['answers']:
                aid = str(answer['answer_id'])
                if aid in aliases or answer['question_id'] != row['question']['question_id']:
                    raise ValueError('Duplicate or foreign answer')
                aliases[aid] = key
    for row in github_snapshots:
        key = canonical_id(row['id'])
        entry(key)
        scan(key, [row.get('title', ''), row.get('body', ''), row.get('target_text', '')] +
             [c.get('body', '') for c in row.get('comments', [])], key.split('#')[0])
        if len(row.get('body', '')) > 1:
            link(key, 'input:' + digest(row['body'].encode()), 'exact_body_version')
    for row in threads:
        scan(row['id'], question_texts(row))
        if row.get('status') == 'downloaded':
            for body in [row['question']['body']] + [r['body'] for r in row['question_revisions'] if 'body' in r]:
                if len(body) > 1:
                    link(row['id'], 'input:' + digest(body.encode()), 'exact_body_version')
    for key, value in entries.items():
        for token in list(value['related_problem_ids']):
            if token.startswith('commit:'):
                owner, sha = token[7:].rsplit('/', 1)
                for other in commits[owner]:
                    if sha.startswith(other) or other.startswith(sha):
                        link(key, 'commit:' + owner + '/' + other, 'commit_prefix')

    if not set(prior) <= set(entries):
        raise ValueError('Missing prior cases; graph cannot discard old exposure')
    prior_groups = defaultdict(list)
    for key, value in prior.items():
        if value['status'] not in RANK:
            raise ValueError('Unknown prior exposure status')
        prior_groups[value['group']].append(key)
    for group, members in prior_groups.items():
        members = sorted(members)
        statuses = {prior[k]['status'] for k in members}
        if len(statuses) != 1 or any(prior[k]['family_members'] != members for k in members):
            raise ValueError('Inconsistent frozen family membership or exposure')
        for key in members:
            link(key, 'prior-family:' + group, 'frozen_family')
    graph = {}
    for members in connected_groups(list(entries.values())):
        inherited = [prior[k] for k in members if k in prior]
        status = max([v['status'] for v in inherited] or ['unexposed'], key=RANK.get)
        group = 'g-' + digest('\n'.join(members).encode())[:16]
        old_exposed = sorted({x for v in inherited for x in v['exposed_members']})
        splits = sorted({x for v in inherited for x in v['prior_splits']})
        carriers = sorted(k for k in members if k in prior and prior[k]['status'] != 'unexposed')
        for key in members:
            graph[key] = dict(group=group, status=status, exposed_members=old_exposed,
                              prior_splits=splits, family_members=members, prior_status_carriers=carriers)
    for key, value in prior.items():
        if RANK[graph[key]['status']] < RANK[value['status']] or not set(value['family_members']) <= set(graph[key]['family_members']):
            raise AssertionError('Prior exposure/family was lost')
    edges = [dict(source=k, target=t, kinds=sorted(kinds)) for (k, t), kinds in sorted(provenance.items())]
    return dict(graph=graph, relation_edges=edges, answer_aliases={'so-answer-' + a: q for a, q in sorted(aliases.items())},
                limitation='Conservative explicit-link and exact-body graph, not complete semantic or hardware deduplication',
                training_approved=False)


def main():
    import argparse
    import json
    from pathlib import Path
    from .stackexchange_history import verify_threads
    from .stackexchange_intake import save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--github-snapshots', type=Path, action='append', required=True)
    parser.add_argument('--threads', type=Path, required=True, help='Archived intake directory')
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('Use a fresh graph directory')
    snapshots = [json.loads(s) for p in args.github_snapshots for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
    threads = verify_threads(args.threads)
    prior = json.loads(args.prior.read_text(encoding='utf-8'))
    result = extend_graph(snapshots, threads, prior)
    if result != extend_graph(snapshots[::-1], threads[::-1], prior):
        raise AssertionError('Graph depends on snapshot order')
    args.out.mkdir(parents=True)
    save(args.out / 'cross_source_graph.json', result.pop('graph'))
    result['source_bindings'] = {str(p): dict(bytes=p.stat().st_size, sha256=digest(p.read_bytes()))
                               for p in args.github_snapshots + [args.prior, args.threads / 'snapshots.jsonl']}
    save(args.out / 'graph_evidence.json', result)
    print(json.dumps(dict(events=len({canonical_id(r['id']) for r in snapshots}) + len(threads),
                          order_replay_equal=True, network_calls=0, training_approved=False)))


if __name__ == '__main__':
    main()
