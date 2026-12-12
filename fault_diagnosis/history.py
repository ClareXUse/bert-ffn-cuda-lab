"""Recover diagnostic-time text from provider edit history; never infer missing edits."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import requests
from .collect_pilot import Fetcher
from .data_audit import read_jsonl, write_json, write_jsonl, digest


def github_history(fetcher, rows):
    results = []
    for start in range(0, len(rows), 15):
        chunk = rows[start:start + 15]
        query = []
        for i, row in enumerate(chunk):
            repo, number = row['id'].rsplit('#', 1)
            owner, name = repo.split('/')
            query.append(f'r{i}: repository(owner:{json.dumps(owner)},name:{json.dumps(name)}){{issue(number:{number}){{id title body createdAt lastEditedAt userContentEdits(first:100){{totalCount nodes{{editedAt deletedAt diff}} pageInfo{{hasNextPage endCursor}}}}}}}}')
        request = {'query': 'query {' + ' '.join(query) + '}'}
        key = 'graphql-' + digest(json.dumps(request, sort_keys=True).encode())[:20]
        path = fetcher.raw / (key + '.json')
        if not path.exists():
            response = requests.post('https://api.github.com/graphql', json=request, headers=fetcher.headers, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
            write_json(path.with_suffix('.receipt.json'), dict(sha256=digest(response.content),
                       request=request, fetched_at_utc=datetime.now(timezone.utc).isoformat()))
        receipt = json.loads(path.with_suffix('.receipt.json').read_text(encoding='utf-8'))
        if digest(path.read_bytes()) != receipt['sha256']:
            raise ValueError('History cache hash mismatch')
        data = json.loads(path.read_bytes())
        if data.get('errors'):
            raise ValueError('GraphQL errors: ' + str(data['errors']))
        for i, row in enumerate(chunk):
            obj = (data['data'].get(f'r{i}') or {}).get('issue')
            record = dict(id=row['id'], raw_path=path.relative_to(fetcher.root).as_posix(),
                          raw_sha256=receipt['sha256'], pointer=f'/data/r{i}/issue', status='missing')
            if obj:
                edits = obj['userContentEdits']
                record.update(created_at=obj['createdAt'], last_edited_at=obj['lastEditedAt'],
                              edits_count=edits['totalCount'], current_body=obj['body'])
                if obj['lastEditedAt'] is None and edits['totalCount'] == 0:
                    record.update(status='unedited_body', original_body=obj['body'],
                                  original_body_sha256=digest(obj['body'].encode()))
                else:
                    record['status'] = 'edited_requires_diff_reconstruction'
            results.append(record)
        write_jsonl(fetcher.root / 'github-history.jsonl', results)
        print('GitHub history', len(results), dict(Counter(x['status'] for x in results)), flush=True)
    return results


def so_history(fetcher, rows):
    revisions = []
    ids = sorted(r['id'][3:] for r in rows)
    for page in range(1, 100):
        obj, receipt = fetcher.get('https://api.stackexchange.com/2.3/posts/' + ';'.join(ids) + '/revisions',
                                   f'so-revisions-{page}', {'site': 'stackoverflow', 'filter': 'withbody', 'pagesize': 100, 'page': page})
        revisions.extend((r, receipt, i) for i, r in enumerate(obj['items']))
        if not obj.get('has_more'):
            break
    else:
        raise ValueError('SO revision pagination limit reached')
    result = []
    for row in rows:
        matches = [(r, meta, i) for r, meta, i in revisions if r['post_id'] == int(row['id'][3:]) and r.get('revision_number') == 1 and r.get('body')]
        record = dict(id=row['id'], status='initial_revision_missing')
        if len(matches) == 1:
            rev, meta, i = matches[0]
            record.update(status='initial_revision_recovered', original_body=rev['body'],
                          original_title=rev.get('title'), created_at=rev['creation_date'],
                          original_body_sha256=digest(rev['body'].encode()),
                          license=rev.get('content_license'), author=rev.get('user'),
                          raw_path=meta['path'], raw_sha256=meta['sha256'], pointer=f'/items/{i}')
        result.append(record)
    write_jsonl(fetcher.root / 'so-history.jsonl', result)
    print('SO history', dict(Counter(x['status'] for x in result)), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    rows = read_jsonl(a.index)
    f = Fetcher(a.out)
    github = [r for r in rows if r['source'] == 'LLM-Inference-Bugs']
    so = [r for r in rows if r['source'] == 'StackOverflow-GPU']
    if github:
        github_history(f, github)
    if so:
        so_history(f, so)


if __name__ == '__main__':
    main()
