"""Re-fetch a frozen 100-record pilot. No training, no downloaded code execution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import requests

from .data_audit import SEED, audit, digest, read_jsonl, select_pilot, write_json, write_jsonl


class Fetcher:
    def __init__(self, root):
        self.root = Path(root)
        self.raw = self.root / 'raw'
        self.raw.mkdir(parents=True, exist_ok=True)
        self.headers = {}
        result = subprocess.run(['git', '-c', 'credential.interactive=never', 'credential', 'fill'],
                                input='protocol=https\nhost=github.com\n\n', text=True,
                                capture_output=True, timeout=30)
        if result.returncode == 0:
            credential = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
            if credential.get('password'):
                self.headers['Authorization'] = 'Bearer ' + credential['password']

    def get(self, url, key, params=None):
        path = self.raw / (key + '.json')
        receipt = path.with_suffix('.receipt.json')
        if path.exists():
            meta = json.loads(receipt.read_text(encoding='utf-8'))
            if digest(path.read_bytes()) != meta['sha256']:
                raise ValueError('Cached raw hash mismatch: ' + key)
            if meta['url'] != url or meta['params'] != params:
                raise ValueError('Cache key reused for another request: ' + key)
        else:
            headers = self.headers if url.startswith('https://api.github.com/') else {}
            response = requests.get(url, params=params, headers=headers, timeout=(15, 45))
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict) and data.get('error_id'):
                raise RuntimeError('API error: ' + str(data.get('error_name')))
            # Preserve response bytes. Do not persist request/authorization headers.
            path.write_bytes(response.content)
            meta = {'path': path.relative_to(self.root).as_posix(), 'sha256': digest(response.content),
                    'bytes': len(response.content), 'url': url, 'params': params,
                    'fetched_at_utc': datetime.now(timezone.utc).isoformat()}
            write_json(receipt, meta)
            if isinstance(data, dict) and data.get('backoff'):
                # Honour the full server duration; no capped early retry.
                print('Stack Exchange backoff seconds:', data['backoff'], flush=True)
                time.sleep(data['backoff'])
        return json.loads(path.read_bytes()), meta

    def github(self, row):
        base = dict(row, download_status='failed', raw_artifacts=[], body_history_verified=False,
                    rights_status='third_party_discussion_terms_unreviewed')
        repo, number = row['id'].rsplit('#', 1)
        key = repo.replace('/', '__') + '__' + number
        try:
            obj, receipt = self.get(f'https://api.github.com/repos/{repo}/issues/{number}', key)
            base['raw_artifacts'].append(receipt)
            if obj.get('number') != int(number):
                raise ValueError('Issue number mismatch')
            base.update(title=obj['title'], body=obj.get('body') or '',
                        created_at=obj['created_at'], updated_at=obj['updated_at'],
                        is_pull_request='pull_request' in obj,
                        canonical_url=obj['html_url'])
            comments = []
            if obj.get('comments', 0):
                for page in range(1, 101):
                    batch, receipt = self.get(obj['comments_url'], key + f'__comments_{page}',
                                              {'per_page': 100, 'page': page})
                    base['raw_artifacts'].append(receipt)
                    if not isinstance(batch, list):
                        raise ValueError('Comments response is not an array')
                    comments.extend(batch)
                    if len(batch) < 100:
                        break
                else:
                    raise ValueError('Comment pagination exceeded 100 pages')
            base.update(comments=comments, comments_complete=len(comments) == obj.get('comments', 0),
                        target_text='\n'.join(c.get('body') or '' for c in comments),
                        download_status='downloaded')
        except Exception as exc:
            base['error'] = type(exc).__name__ + ': ' + str(exc)
        print(row['id'], base['download_status'], flush=True)
        return base

    def stackoverflow(self, rows):
        ids = sorted(r['id'][3:] for r in rows)
        common = {'site': 'stackoverflow', 'pagesize': 100, 'filter': 'withbody'}
        questions, qr = self.get('https://api.stackexchange.com/2.3/questions/' + ';'.join(ids),
                                  'so_questions', common)
        questions = {str(q['question_id']): q for q in questions['items']}
        answer_ids = sorted({str(q['accepted_answer_id']) for q in questions.values() if q.get('accepted_answer_id')})
        answers, ar = self.get('https://api.stackexchange.com/2.3/answers/' + ';'.join(answer_ids),
                                'so_answers', common)
        answers = {a['answer_id']: a for a in answers['items']}
        result = []
        for row in rows:
            base = dict(row, download_status='failed', raw_artifacts=[qr, ar], body_history_verified=False,
                        rights_status='attributed_license_metadata_requires_review')
            q = questions.get(row['id'][3:])
            a = answers.get(q.get('accepted_answer_id')) if q else None
            if q and a:
                base.update(download_status='downloaded', title=q['title'], body=q['body'],
                            question=q, accepted_answer=a, target_text=a['body'],
                            created_at=q['creation_date'], updated_at=q.get('last_edit_date'),
                            license_metadata={'question': q.get('content_license'), 'answer': a.get('content_license')},
                            attribution={'question_author': q.get('owner'), 'answer_author': a.get('owner'),
                                         'answer_url': 'https://stackoverflow.com/a/' + str(a['answer_id'])})
            else:
                base['error'] = 'Missing question or accepted answer in API response'
            result.append(base)
        return result


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--index', type=Path, help='Full candidate pool; select 100 deterministically')
    source.add_argument('--selected-index', type=Path, help='Already frozen 100-case index; preserve selection')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    index = args.index or args.selected_index
    selected = select_pilot(read_jsonl(index)) if args.index else read_jsonl(index)
    if len(selected) != 100 or len({r['id'] for r in selected}) != 100:
        raise ValueError('Pilot must contain 100 unique IDs')
    if any(r['source'] not in ('LLM-Inference-Bugs', 'StackOverflow-GPU') for r in selected):
        raise ValueError('Unsupported pilot source')
    selection = {'seed': SEED, 'index_sha256': digest(index.read_bytes()),
                 'count': len(selected), 'ids': [r['id'] for r in selected]}
    existing = args.out / 'selection.json'
    if existing.exists() and json.loads(existing.read_text(encoding='utf-8')) != selection:
        raise ValueError('Use a new snapshot directory for a different selection')
    write_json(existing, selection)
    write_jsonl(args.out / 'selected_index.jsonl', selected)
    fetcher = Fetcher(args.out)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetcher.github, [r for r in selected if r['source'] == 'LLM-Inference-Bugs']))
    write_jsonl(args.out / 'github_snapshots.jsonl', records)
    try:
        records.extend(fetcher.stackoverflow([r for r in selected if r['source'] == 'StackOverflow-GPU']))
    except Exception as exc:
        records.extend(dict(r, download_status='failed', error=type(exc).__name__ + ': ' + str(exc))
                       for r in selected if r['source'] == 'StackOverflow-GPU')
    records.sort(key=lambda r: r['id'])
    write_jsonl(args.out / 'snapshots.jsonl', records)
    print(json.dumps(audit(records, args.out / 'audit'), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
