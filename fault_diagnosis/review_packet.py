"""Print an explicitly partial review packet; never call this full-text review."""
import argparse
import html
import json
import re
from .data_audit import read_jsonl


def excerpts(text, limit):
    # Keep beginning, symptom/error section and ending. Offsets refer to raw text.
    anchors = [0]
    match = re.search(r'(?:Describe the bug|actual behavior|What happened\?|RuntimeError|Traceback)', text, re.I)
    if match and match.start() >= limit:
        anchors.append(match.start())
    anchors.append(max(0, len(text) - limit))
    return [dict(start=i, end=min(i + limit, len(text)), text=text[i:i + limit]) for i in sorted(set(anchors))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--snapshots', required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=100)
    p.add_argument('--chars', type=int, default=350)
    args = p.parse_args()
    for i, row in enumerate(read_jsonl(args.snapshots)[args.start:args.end], args.start):
        print(json.dumps(dict(index=i, id=row['id'], title=html.unescape(row['title']),
                              labels=row.get('root_cause_original'),
                              body_excerpt=excerpts(row.get('body', ''), args.chars),
                              target_excerpt=excerpts(row.get('target_text', ''), args.chars),
                              scope='partial_excerpts_only'), ensure_ascii=False))


if __name__ == '__main__':
    main()
