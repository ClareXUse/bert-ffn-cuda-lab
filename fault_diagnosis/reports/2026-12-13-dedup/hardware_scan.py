from collections import defaultdict
import hashlib,json,re
from pathlib import Path
root=Path(__file__).resolve().parent;base=root.parent
sources=[base/'2026-12-12/inference-pool-v1',base/'2026-12-13-data-expansion/external']
groups=defaultdict(dict);reviewed=0
for source in sources:
 for row in map(json.loads,(source/'snapshots.jsonl').read_text(encoding='utf-8').splitlines()):
  if row.get('download_status')!='downloaded':continue
  raw=json.loads((source/row['raw_artifacts'][0]['path']).read_bytes())
  obj=raw['results'][0]['value']['structuredContent']['issue'] if 'results' in raw else raw
  author=obj.get('user',obj.get('author'))
  author=author.get('login') if isinstance(author,dict) else author
  if not author:continue
  body=row['body'].replace('\r','')
  end=re.search(r'(?im)^### [^\n]*Describe the bug',body)
  if not end:continue
  env=body[:end.start()]
  gpus=re.findall(r'(?m)^GPU (\d+):\s*([^\n]+)',env)
  cpu=re.search(r'(?m)^Model name:\s*([^\n]+)',env)
  ncpu=re.search(r'(?m)^CPU\(s\):\s*(\d+)',env)
  kernel=re.search(r'(?m)^Python platform:\s*(Linux-[^\n]+?)(?:-with-|\n|$)',env)
  driver=re.search(r'(?m)^Nvidia driver version:\s*([^\n]+)',env)
  if not gpus or not cpu or not ncpu:continue
  gpu_counts=tuple(sorted(x[1].strip().lower() for x in gpus))
  key=(author.lower(),gpu_counts,cpu[1].strip().lower(),ncpu[1])
  reviewed+=1
  groups[key][row['id']]=dict(id=row['id'],kernel=kernel[1].strip() if kernel else None,
   driver=driver[1].strip() if driver else None,body_sha256=hashlib.sha256(row['body'].encode()).hexdigest(),
   created_at=row['created_at'],raw_artifact=row['raw_artifacts'][0])
result=[]
for key,members in groups.items():
 if len(members)<2:continue
 author,gpus,cpu,ncpu=key
 result.append(dict(reporter_sha256=hashlib.sha256(author.encode()).hexdigest(),gpus=gpus,cpu=cpu,cpu_threads=int(ncpu),
  members=list(members.values()),reviewed=False,interpretation='possible shared hardware, not proof of identical incident or server'))
obj=dict(eligible_snapshot_versions=reviewed,groups=result,scope='Candidate discovery only; same reporter plus exact GPU multiset and CPU descriptor. Does not prove server identity.',reviewed=False)
out=root/'hardware_candidates.json';assert not out.exists()
out.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode())
print(json.dumps(dict(eligible_snapshot_versions=reviewed,groups=len(result),members=sum(len(x['members']) for x in result),group_ids=[[m['id'] for m in x['members']] for x in result]),ensure_ascii=False,indent=2))
