"""Validate the separate tail-case Nsight smoke (1 prepare + 3 warmup + 5 samples)."""
import argparse
import json
import sqlite3
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument("sqlite",type=Path)
p.add_argument("mode",choices=("base","candidate"))
p.add_argument("out",type=Path)
a=p.parse_args()
db=sqlite3.connect(a.sqlite.as_uri()+"?mode=ro",uri=True)
rows=db.execute("SELECT r.start,r.end,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id ORDER BY r.start").fetchall()
def matching(name): return [r for r in rows if r[2].split('_v')[0]==name]
events=matching("cudaEventRecord"); allocations=matching("cudaMalloc"); copies=matching("cudaMemcpy")
launches=matching("cudaLaunchKernel")
assert len(events)==10 and len(copies)==5
assert len(allocations)==(4 if a.mode=="base" else 3)
assert len(launches)==(18 if a.mode=="base" else 9)
assert all(r[1]<events[0][0] for r in allocations)
assert all(r[1]<events[0][0] or r[0]>events[-1][1] for r in copies)
result=dict(mode=a.mode,cuda_malloc_calls=len(allocations),event_record_calls=len(events),
            cuda_launch_calls=len(launches),allocations_before_first_event=True,copies_outside_event_span=True)
a.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result))
