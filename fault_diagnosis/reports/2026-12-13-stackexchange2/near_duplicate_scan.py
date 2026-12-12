from collections import Counter,defaultdict
import hashlib,json,re
from html.parser import HTMLParser
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Reproduce the fixed cross-source candidate lexical scan; raw source root stays local.')
parser.add_argument('--source',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
root=args.source;base=root.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
class Text(HTMLParser):
 def __init__(self):super().__init__();self.parts=[]
 def handle_data(self,x):self.parts.append(x)
 def handle_starttag(self,t,a):
  if t in {'p','pre','br','li','h1','h2','blockquote'}:self.parts.append('\n')
 def handle_endtag(self,t):
  if t in {'p','pre','li','blockquote'}:self.parts.append('\n')
def plain(body):
 p=Text();p.feed(body);return ''.join(p.parts)
paths=[base/'2026-12-12/inference-pool-v1/snapshots.jsonl',base/'2026-12-13-data-expansion/external/snapshots.jsonl',base/'2026-12-13-stackexchange/intake-verification/snapshots.jsonl',root/'reconstruction/inputs.jsonl',base/'2026-12-13-stackexchange/candidate_proposals.json',root/'candidate_proposals.json']
versions=[dict(id=r['id'],body=r.get('body','')) for p in paths[:2] for r in lines(p)]
threads=lines(paths[2])
for r in threads:
 for body in [r['question']['body']]+[v['body'] for v in r['question_revisions'] if 'body' in v]:
  versions.append(dict(id=r['id'],body=plain(body)))
# Count repeated lines across unique events, not many revisions of one event.
eventlines=defaultdict(set)
for r in versions:eventlines[r['id']].update(r['body'].lower().splitlines())
linecounts=Counter(line for values in eventlines.values() for line in values)
def shingles(body):
 words=re.findall(r'[a-z_][a-z_0-9]+','\n'.join(l for l in body.lower().splitlines() if linecounts[l]<3))
 return {tuple(words[i:i+5]) for i in range(len(words)-4)}
sets=[(r['id'],shingles(r['body'])) for r in versions if r['body']]
initial={r['id']:r for r in lines(paths[3])}
keys=sorted({r['id'] for p in paths[4:] for r in read(p)})
pairs={};counts={}
for a in keys:
 sa=shingles(plain(initial[a]['input_body_html']));counts[a]=len(sa)
 for b,sb in sets:
  if a==b:continue
  score=len(sa&sb)/max(1,len(sa|sb))
  if score>=.08:
   pair=tuple(sorted((a,b)))
   if pair not in pairs or pairs[pair]['score']<score:pairs[pair]=dict(a=pair[0],b=pair[1],score=score)
result=dict(method='Initial revision body (HTML to text for Q&A) 5-word Jaccard; remove exact lines in >=3 unique cases; compare every nonempty current/historical question body and GitHub snapshot version. Answers excluded from this lexical scan but included in explicit relation graph.',
 threshold=.08,candidate_ids=keys,unique_comparison_cases=len(eventlines),body_versions=len(sets),candidate_5gram_counts=counts,
 pairs=sorted(pairs.values(),key=lambda x:(-x['score'],x['a'],x['b'])),semantic_duplicate_completeness_claimed=False,
 source_receipts=[dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])
out=args.out;assert not out.exists();out.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
print(json.dumps({k:v for k,v in result.items() if k not in ['source_receipts','method']},ensure_ascii=False))
