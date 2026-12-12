from collections import Counter
import hashlib,json,re
from pathlib import Path
root=Path(__file__).resolve().parent;base=root.parent
paths=[base/'2026-12-12/inference-pool-v1/snapshots.jsonl',base/'2026-12-13-data-expansion/external/snapshots.jsonl']
versions=[r for p in paths for r in map(json.loads,p.read_text(encoding='utf-8').splitlines()) if r.get('body')]
rows={r['id']:r for r in versions}
linecounts=Counter(line for r in rows.values() for line in set(r['body'].lower().splitlines()))
sets=[]
for r in versions:
 words=re.findall(r'[a-z_][a-z_0-9]+','\n'.join(line for line in r['body'].lower().splitlines() if linecounts[line]<3))
 sets.append((r['id'],{tuple(words[i:i+5]) for i in range(len(words)-4)}))
adjudications=[r for name in ('abstention_adjudications.json','known_adjudications.json') for r in json.loads((root/name).read_text(encoding='utf-8'))]
old_ids={r['id'] for r in json.loads((base/'2026-12-13-data-expansion/abstention_adjudications.json').read_text(encoding='utf-8'))}
keys={r['id'] for r in adjudications}-old_ids
current={key:s for key,s in sets};pairs={}
for a in keys:
 sa=current[a]
 for b,sb in sets:
  if a==b:continue
  score=len(sa&sb)/max(1,len(sa|sb))
  if score>=.08:
   key=tuple(sorted((a,b)))
   if key not in pairs or pairs[key]['score']<score:pairs[key]=dict(a=key[0],b=key[1],score=score)
result=dict(method='Same corpus exact-line removal and 5-gram Jaccard as prior registered scan; new 2 abstention and 3 corrected known candidates vs all snapshot versions.',
 threshold=.08,new_candidate_ids=sorted(keys),pairs=sorted(pairs.values(),key=lambda x:-x['score']),reviewed=False,
 semantic_duplicate_completeness_claimed=False,source_receipts=[dict(path=p.relative_to(base).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])
out=root/'new_near_duplicate_candidates.json';assert not out.exists()
out.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
print(json.dumps(dict(new_candidates=len(keys),pairs=len(pairs),pair_ids=[[p['a'],p['b']] for p in result['pairs']]),ensure_ascii=False))
