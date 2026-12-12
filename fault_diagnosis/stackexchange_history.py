"""Verify archived discussion bindings and recover the API's earliest body.

Reconstruction is not a label, training approval, or proof against edits collapsed
by the upstream platform. Later text remains available for review and grouping.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .stackexchange_intake import Archive, batches, digest, save


def verify_threads(root: Path) -> list[dict]:
    root = Path(root)
    scope = json.loads((root / 'selection.json').read_text(encoding='utf-8'))
    rows = [json.loads(s) for s in (root / 'snapshots.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    ids = [int(r['id'][3:]) for r in scope['selected']]
    if len(ids) != len(set(ids)) or len(rows) != len(ids) or [r['id'] for r in rows] != ['so-' + str(i) for i in ids]:
        raise ValueError('Selection and snapshot identity mismatch')
    archive = Archive(root, allow_network=False)
    qmap, amap, rmap, cmap = {}, defaultdict(list), defaultdict(list), defaultdict(list)
    for batch in batches(ids):
        for q in archive.pages('/questions/' + batch):
            if q['question_id'] in qmap:
                raise ValueError('Duplicate archived question')
            qmap[q['question_id']] = q
        for a in archive.pages('/questions/' + batch + '/answers'):
            amap[a['question_id']].append(a)
        for revision in archive.pages('/posts/' + batch + '/revisions'):
            rmap[revision['post_id']].append(revision)
    posts = ids + [a['answer_id'] for aa in amap.values() for a in aa]
    for batch in batches(posts):
        for comment in archive.pages('/posts/' + batch + '/comments'):
            cmap[comment['post_id']].append(comment)
    if not set(qmap) <= set(ids) or not set(amap) <= set(ids) or not set(rmap) <= set(ids) or not set(cmap) <= set(posts):
        raise ValueError('Unexpected archived post')
    answer_ids = [a['answer_id'] for aa in amap.values() for a in aa]
    comment_ids = [c['comment_id'] for cc in cmap.values() for c in cc]
    if len(set(answer_ids)) != len(answer_ids) or len(set(comment_ids)) != len(comment_ids):
        raise ValueError('Duplicate archived answer or comment')
    for row, qid in zip(rows, ids):
        if qid not in qmap:
            if row.get('status') != 'question_unavailable':
                raise ValueError('Unavailable question promoted')
            continue
        q = qmap[qid]
        answers = sorted(amap[qid], key=lambda a: (a['creation_date'], a['answer_id']))
        comments = {str(pid): sorted(cmap[pid], key=lambda c: (c['creation_date'], c['comment_id']))
                    for pid in [qid] + [a['answer_id'] for a in answers]}
        complete = len(answers) == q.get('answer_count') and any(a['answer_id'] == q.get('accepted_answer_id') for a in answers)
        if (row.get('status') != 'downloaded' or row.get('question') != q or row.get('answers') != answers or
                row.get('comments') != comments or row.get('question_revisions') != rmap[qid] or
                row.get('answers_complete') != complete or not row.get('visible_comments_pagination_complete')):
            raise ValueError('Snapshot text or completeness differs from archived responses: ' + row['id'])
    return rows


def reconstruct(row: dict) -> dict:
    """Return only revision-1 content, never fill holes from the current body."""
    key = row['id']
    if row.get('status') != 'downloaded' or not row.get('answers_complete') or not row.get('visible_comments_pagination_complete'):
        return dict(id=key, status='discussion_incomplete', training_approved=False)
    q = row['question']
    if key != 'so-' + str(q['question_id']):
        raise ValueError('Question id mismatch')
    revisions = row['question_revisions']
    if any(r.get('post_id') != q['question_id'] for r in revisions):
        raise ValueError('Foreign revision in question history')
    initial = [r for r in revisions if r.get('revision_number') == 1 and r.get('revision_type') == 'single_user']
    if len(initial) != 1:
        return dict(id=key, status='initial_revision_missing_or_ambiguous', training_approved=False)
    first = initial[0]
    required = ['body', 'title', 'revision_guid', 'content_license', 'creation_date']
    if any(not first.get(k) for k in required):
        return dict(id=key, status='initial_revision_fields_missing', training_approved=False)
    if first['creation_date'] != q['creation_date']:
        return dict(id=key, status='initial_timestamp_mismatch', training_approved=False)
    first_answer = min(a['creation_date'] for a in row['answers'])
    if first_answer <= first['creation_date']:
        return dict(id=key, status='initial_not_strictly_before_answer', training_approved=False)
    return dict(id=key, status='initial_revision_reconstructed_pending_text_review',
                input_view='api_revision_1_question_body', input_body_html=first['body'],
                initial_title=first['title'], input_sha256=digest(first['body'].encode()),
                current_body_sha256=digest(q['body'].encode()), revision_guid=first['revision_guid'],
                revision_number=1, created_at=first['creation_date'], first_answer_at=first_answer,
                initial_content_license=first['content_license'],
                later_body_versions=[dict(revision_number=r.get('revision_number'), revision_guid=r.get('revision_guid'),
                                          sha256=digest(r['body'].encode())) for r in revisions if 'body' in r and r is not first],
                source_url=q['link'], training_approved=False,
                limitation='API can collapse edits; reconstruction still requires leakage and evidence review')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('Use a fresh reconstruction directory')
    rows = verify_threads(args.source)
    recovered = [reconstruct(r) for r in rows]
    args.out.mkdir(parents=True)
    (args.out / 'inputs.jsonl').write_bytes(('\n'.join(json.dumps(r, ensure_ascii=False) for r in recovered) + '\n').encode())
    public = [{k: v for k, v in r.items() if k not in {'input_body_html', 'initial_title'}} for r in recovered]
    save(args.out / 'input_index.json', public)
    save(args.out / 'source_binding.json', {name: dict(bytes=(args.source / name).stat().st_size,
                                                     sha256=digest((args.source / name).read_bytes()))
                                          for name in ['selection.json', 'snapshots.jsonl']})
    print(json.dumps(dict(records=len(rows), reconstructed=sum('input_body_html' in r for r in recovered),
                          training_approved=False, network_calls=0)))


if __name__ == '__main__':
    main()
