"""Archive a fixed question-index sample and its public review context.

No diagnosis labels or training approval are inferred from acceptance or votes.
Response files contain third-party text and must stay outside the repository.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time

import requests

API = 'https://api.stackexchange.com/2.3'
BLOCK_TAGS = {'p', 'div', 'pre', 'blockquote', 'ul', 'ol', 'li', 'h1', 'h2', 'h3', 'hr', 'br'}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, value) -> None:
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


class BodyTokens(HTMLParser):
    """Ignore renderer-only link rel attributes and inter-block whitespace.

    Preserve code whitespace, semantic tags, link targets and other attributes.
    This is an equality aid, never a reconstruction of absent historical content.
    """
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tokens = []
        self.pre = 0
        self.code = 0

    def handle_starttag(self, tag, attrs):
        self.tokens.append(('start', tag, tuple(sorted((k, v) for k, v in attrs if not (tag == 'a' and k == 'rel')))))
        if tag == 'pre':
            self.pre += 1
        if tag == 'code':
            self.code += 1

    def handle_endtag(self, tag):
        if not self.pre and not self.code and tag in BLOCK_TAGS and self.tokens and self.tokens[-1][0] == 'data':
            value = self.tokens.pop()[1].rstrip()
            if value:
                self.tokens.append(('data', value))
        self.tokens.append(('end', tag))
        if tag == 'pre':
            self.pre = max(0, self.pre - 1)
        if tag == 'code':
            self.code = max(0, self.code - 1)

    def handle_data(self, data):
        if self.pre or self.code:
            self.tokens.append(('data', data.replace('\r\n', '\n')))
        elif data.strip():
            value = re.sub(r'\s+', ' ', data)
            if self.tokens and self.tokens[-1][0] == 'start' and self.tokens[-1][1] in BLOCK_TAGS:
                value = value.lstrip()
            self.tokens.append(('data', value))
        elif self.tokens:
            previous = self.tokens[-1]
            if previous[0] not in {'start', 'end'} or previous[1] not in BLOCK_TAGS:
                self.tokens.append(('data', ' '))


def body_tokens(body: str) -> list:
    parser = BodyTokens()
    parser.feed(body)
    parser.close()
    return parser.tokens


def select(index: Path, count: int, seed: str) -> dict:
    records = [json.loads(line) for line in index.read_text(encoding='utf-8').splitlines() if line.strip()]
    candidates = [r for r in records if r.get('source') == 'StackOverflow-GPU']
    ids = [r['id'] for r in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate question ids in source index')
    if count < 1 or count > len(ids):
        raise ValueError('Sample count outside indexed population')
    chosen = sorted(candidates, key=lambda r: (digest((seed + '|' + r['id']).encode()), r['id']))[:count]
    if any(not r['id'].startswith('so-') or not r['id'][3:].isdigit() for r in chosen):
        raise ValueError('Invalid indexed question id')
    return dict(index_sha256=digest(index.read_bytes()), index_bytes=index.stat().st_size,
                indexed_population=len(candidates), method='SHA256(seed|id) ascending, without replacement',
                seed=seed, count=count, selected=chosen, training_approved=False)


def history_status(question: dict, revisions: list[dict]) -> dict:
    """Conservatively distinguish API evidence from assumed original text."""
    bodies = [r for r in revisions if r.get('post_id') == question['question_id'] and 'body' in r]
    initial = [r for r in bodies if r.get('revision_number') == 1]
    status = 'initial_revision_missing_or_ambiguous'
    if not question.get('body') or any(not r.get('body') for r in initial):
        status = 'body_missing_or_empty'
    elif len(initial) == 1 and initial[0].get('creation_date') == question.get('creation_date'):
        if all(r['body'] == question['body'] for r in bodies):
            status = 'unedited_body'
        elif all(body_tokens(r['body']) == body_tokens(question['body']) for r in bodies):
            status = 'render_equivalent_body_history'
        elif len(bodies) == 1:
            status = 'single_revision_current_mismatch_requires_review'
        else:
            status = 'edited_requires_diff_reconstruction'
    elif initial:
        status = 'initial_timestamp_mismatch'
    return dict(status=status, body_revisions=len(bodies),
                current_body_sha256=digest(question.get('body', '').encode()),
                initial_body_sha256=digest(initial[0]['body'].encode()) if len(initial) == 1 else None,
                initial_revision_guid=initial[0].get('revision_guid') if len(initial) == 1 else None,
                limitation='API may collapse multiple edits into one revision; full text still needs leakage review')


class Archive:
    def __init__(self, root: Path, allow_network: bool = True):
        self.root = root
        self.raw = root / 'raw'
        self.raw.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.next_call = 0.0
        self.allow_network = allow_network

    def call(self, endpoint: str, params: dict) -> dict:
        params = {'site': 'stackoverflow', 'pagesize': 100, 'filter': 'withbody', **params}
        request = dict(endpoint=endpoint, params=params)
        key = digest(json.dumps(request, sort_keys=True).encode())
        body_path = self.raw / (key + '.json')
        receipt_path = self.raw / (key + '.receipt.json')
        if body_path.exists() and receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            raw = body_path.read_bytes()
            if receipt['request'] != request or receipt['sha256'] != digest(raw) or receipt['bytes'] != len(raw):
                raise ValueError('Cached response binding mismatch')
            data = json.loads(raw)
            # A restart must honor a pending server backoff too.
            until = receipt.get('retry_not_before_epoch', 0)
            self.next_call = max(self.next_call, until)
            if receipt['status_code'] != 200 or data.get('error_id'):
                raise RuntimeError('Archived failed request; use a new collection directory after diagnosing it')
            return data
        if body_path.exists() or receipt_path.exists():
            raise RuntimeError('Incomplete archive pair; preserve and inspect before resuming')
        if not self.allow_network:
            raise RuntimeError('Required archived response is missing; offline verification cannot fetch it')
        delay = self.next_call - time.time()
        while delay > 0:
            print(json.dumps(dict(waiting_for_api_backoff_seconds=round(delay, 1))), flush=True)
            time.sleep(min(delay, 30))
            delay = self.next_call - time.time()
        response = self.session.get(API + endpoint, params=params, timeout=45)
        raw = response.content  # Decoded HTTP payload bytes, not wire/compressed bytes.
        body_path.write_bytes(raw)
        try:
            data = response.json()
        except ValueError:
            data = {}
        retry_after = response.headers.get('Retry-After', '')
        wait = max(float(data.get('backoff', 0)), float(retry_after) if retry_after.isdigit() else 0, 0.25)
        self.next_call = time.time() + wait
        save(receipt_path, dict(request=request, url=response.url, status_code=response.status_code,
                               fetched_at_utc=datetime.now(timezone.utc).isoformat(),
                               bytes=len(raw), sha256=digest(raw), payload_encoding='requests decoded HTTP response.content',
                               content_type=response.headers.get('Content-Type'),
                               retry_not_before_epoch=self.next_call))
        response.raise_for_status()
        if data.get('error_id'):
            raise RuntimeError('Stack Exchange API returned error ' + str(data['error_id']))
        print(json.dumps(dict(endpoint=endpoint.split('/')[1], items=len(data.get('items', [])),
                              page=params.get('page'), quota_remaining=data.get('quota_remaining'))), flush=True)
        return data

    def pages(self, endpoint: str) -> list[dict]:
        records = []
        for page in range(1, 1001):
            data = self.call(endpoint, {'page': page})
            records.extend(data.get('items', []))
            if not data.get('has_more'):
                return records
            if data.get('quota_remaining', 1) < 1:
                raise RuntimeError('Quota exhausted before completing pagination')
        raise RuntimeError('Pagination safety limit reached; collection incomplete')


def batches(ids, size=100):
    ids = sorted(set(ids))
    for i in range(0, len(ids), size):
        yield ';'.join(map(str, ids[i:i + size]))


def collect(index: Path, out: Path, count: int, seed: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'snapshots.jsonl').exists() or (out / 'summary.json').exists():
        raise ValueError('Completed collection is immutable; replay cached raw files in a fresh directory')
    scope = select(index, count, seed)
    scope_path = out / 'selection.json'
    if scope_path.exists() and json.loads(scope_path.read_text(encoding='utf-8')) != scope:
        raise ValueError('Existing selection differs; use a fresh output directory')
    save(scope_path, scope)  # Fixed before reading questions or answers.
    archive = Archive(out)
    ids = [int(r['id'][3:]) for r in scope['selected']]
    questions, answers, revisions, comments = [], [], [], []
    for batch in batches(ids):
        questions.extend(archive.pages('/questions/' + batch))
        answers.extend(archive.pages('/questions/' + batch + '/answers'))
        revisions.extend(archive.pages('/posts/' + batch + '/revisions'))
    posts = ids + [r['answer_id'] for r in answers]
    for batch in batches(posts):
        comments.extend(archive.pages('/posts/' + batch + '/comments'))
    qmap = {r['question_id']: r for r in questions}
    if len(qmap) != len(questions) or not set(qmap) <= set(ids):
        raise ValueError('Duplicate or unexpected question response')
    if len({r['answer_id'] for r in answers}) != len(answers):
        raise ValueError('Duplicate answer response')
    if len({r['comment_id'] for r in comments}) != len(comments):
        raise ValueError('Duplicate comment response')
    am = defaultdict(list); rm = defaultdict(list); cm = defaultdict(list)
    for r in answers:
        if r['question_id'] not in ids:
            raise ValueError('Unexpected answer question')
        am[r['question_id']].append(r)
    for r in revisions:
        if r['post_id'] not in ids:
            raise ValueError('Unexpected revision post')
        rm[r['post_id']].append(r)
    for r in comments:
        if r['post_id'] not in posts:
            raise ValueError('Unexpected comment post')
        cm[r['post_id']].append(r)
    rows = []
    for qid in ids:
        if qid not in qmap:
            rows.append(dict(id='so-' + str(qid), status='question_unavailable', training_approved=False))
            continue
        q = qmap[qid]; aa = sorted(am[qid], key=lambda r: (r['creation_date'], r['answer_id']))
        accepted = q.get('accepted_answer_id')
        answer_complete = len(aa) == q.get('answer_count') and any(a['answer_id'] == accepted for a in aa)
        rows.append(dict(id='so-' + str(qid), status='downloaded', question=q, answers=aa,
                         question_revisions=rm[qid], history=history_status(q, rm[qid]),
                         comments={str(pid): sorted(cm[pid], key=lambda r: (r['creation_date'], r['comment_id']))
                                   for pid in [qid] + [a['answer_id'] for a in aa]},
                         visible_comments_pagination_complete=True, answers_complete=answer_complete,
                         deleted_or_moderator_only_content_observable=False,
                         accepted_answer_is_not_expert_root_cause=True, training_approved=False))
    (out / 'snapshots.jsonl').write_bytes(('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n').encode())
    summary = dict(selected=count, downloaded=len(qmap), unavailable=count - len(qmap),
                   answers=len(answers), comments=len(comments), question_revisions=len(revisions),
                   history=dict(Counter(r['history']['status'] for r in rows if r['status'] == 'downloaded')),
                   incomplete_answer_threads=[r['id'] for r in rows if r['status'] == 'downloaded' and not r['answers_complete']],
                   full_text_reviews=0, training_approved=False, new_model_runs=0,
                   limitations=['Previously keyword/answer-score selected index; not population-representative',
                                'Accepted answers are not independently verified causal labels',
                                'Revisions may collapse early edits; historical answer leakage needs review',
                                'Deleted/private content and linked attachments not collected'])
    save(out / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--count', type=int, default=32)
    parser.add_argument('--seed', default='third-iteration-so-intake-42')
    args = parser.parse_args()
    print(json.dumps(collect(args.index, args.out, args.count, args.seed), ensure_ascii=False))


if __name__ == '__main__':
    main()
