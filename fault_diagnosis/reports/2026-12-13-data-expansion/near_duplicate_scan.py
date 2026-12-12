from collections import Counter
import hashlib,json,re
from pathlib import Path
root=Path(__file__).resolve().parent
paths=[root.parent/'2026-12-12/inference-pool-v1/snapshots.jsonl',root/'external/snapshots.jsonl']
versions=[r for p in paths for r in map(json.loads,p.read_text(encoding='utf-8').splitlines()) if r.get('body')]
rows={r['id']:r for r in versions}
linecounts=Counter(line for r in rows.values() for line in set(r['body'].lower().splitlines()))
sets=[]
for r in versions:
 words=re.findall(r'[a-z_][a-z_0-9]+','\n'.join(line for line in r['body'].lower().splitlines() if linecounts[line]<3))
 sets.append((r['id'],{tuple(words[i:i+5]) for i in range(len(words)-4)}))
candidates=json.loads((root/'abstention_adjudications.json').read_text(encoding='utf-8'))
current={case:s for case,s in sets}
pairs={}
for c in candidates:
 a=c['id'];sa=current[a]
 for b,sb in sets:
  if a==b:continue
  score=len(sa&sb)/max(1,len(sa|sb))
  if score>=.08:
   key=tuple(sorted((a,b)))
   if key not in pairs or pairs[key]['score']<score:pairs[key]=dict(a=key[0],b=key[1],score=score)
result=dict(method='Initial-body 5-gram Jaccard, corpus repeated exact lines in >=3 unique issues removed; threshold .08; each new abstention candidate vs all snapshot versions.',
 threshold=.08,candidate_count=len(candidates),unique_comparison_cases=len(rows),snapshot_versions_with_body=len(versions),
 pairs=sorted(pairs.values(),key=lambda x:-x['score']),
 candidate_5gram_counts={c['id']:len(current[c['id']]) for c in candidates},
 reviewed=False,semantic_duplicate_completeness_claimed=False,
 source_receipts=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in paths])
out=root/'near_duplicate_candidates.json';assert not out.exists()
out.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
print(json.dumps({k:v for k,v in result.items() if k!='source_receipts'},ensure_ascii=False,indent=2))
