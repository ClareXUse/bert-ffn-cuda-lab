"""Carry every prior exposed family across iterations and snapshot versions."""
from collections import defaultdict
import re
from .data_audit import canonical_repo, connected_groups, digest, LINK, LOCAL_LINK

COMMIT = re.compile(r'https://github.com/([\w.-]+/[\w.-]+)/commit/([0-9a-fA-F]{7,40})')


def canonical_id(value):
    repo, number = value.lower().rsplit('#', 1)
    return canonical_repo(repo) + '#' + number


def exposure_graph(snapshots, prior_datasets=(), families=(), manual_merge_pairs=(), extra_exposed=()):
    entries = {}
    commits = defaultdict(set)
    for row in snapshots:
        key = canonical_id(row['id'])
        repo = canonical_repo(key.split('#')[0])
        entry = entries.setdefault(key, dict(id=key, related_problem_ids=set(), input_chars=0))
        text = '\n'.join([row.get('body', ''), row.get('target_text', '')] +
                         [c.get('body', '') for c in row.get('comments', [])])
        links = entry['related_problem_ids']
        links.update(canonical_repo(p) + '#' + n for p, n in LINK.findall(text))
        links.update(repo + '#' + n for n in LOCAL_LINK.findall(text))
        for owner, sha in COMMIT.findall(text):
            owner, sha = canonical_repo(owner), sha.lower()
            commits[owner].add(sha)
            links.add('commit:' + owner + '/' + sha)
        body = row.get('body', '')
        if len(body) > 1:
            # Retain hashes of every observed version; do not overwrite old links.
            links.add('input:' + digest(body.encode()))
    for entry in entries.values():
        linked = entry['related_problem_ids']
        for token in list(linked):
            if token.startswith('commit:'):
                owner, short = token[7:].rsplit('/', 1)
                # Ambiguous prefixes conservatively join all matching known commits.
                linked.update('commit:' + owner + '/' + sha for sha in commits[owner]
                              if sha.startswith(short) or short.startswith(sha))
    for row in families:
        key = canonical_id(row['id'])
        if row.get('family') and key in entries:
            entries[key]['related_problem_ids'].add('family:' + row['family'])
    for a, b in manual_merge_pairs:
        a, b = canonical_id(a), canonical_id(b)
        if a in entries:
            entries[a]['related_problem_ids'].add(b)
        elif b in entries:
            entries[b]['related_problem_ids'].add(a)
    exposed = {canonical_id(x) for x in extra_exposed}
    seen = defaultdict(set)
    for index, dataset in enumerate(prior_datasets):
        for row in dataset:
            key = canonical_id(row['id'])
            if key not in entries:
                raise ValueError('Prior case missing from full graph: ' + key)
            if row['split'] not in {'train', 'dev', 'test', 'cross_engine', 'calibration'}:
                raise ValueError('Unknown prior split: ' + row['split'])
            seen[key].add(row['split'])
            entries[key]['related_problem_ids'].add(f'prior:{index}:' + row['group'])
            if row['split'] in {'test', 'cross_engine', 'calibration'}:
                exposed.add(key)
    if not exposed <= entries.keys():
        raise ValueError('Exposed cases missing from full graph')
    result = {}
    groups = connected_groups(list(entries.values()))
    for members in groups:
        prior_splits = sorted({s for key in members for s in seen[key]})
        tainted = sorted(set(members) & exposed)
        status = 'quarantined' if tainted else 'development_only' if prior_splits else 'unexposed'
        group = 'g-' + digest('\n'.join(members).encode())[:16]
        for key in members:
            result[key] = dict(group=group, status=status, exposed_members=tainted,
                               prior_splits=prior_splits, family_members=members)
    return result
