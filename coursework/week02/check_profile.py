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
if len(events)!=10 or len(copies)!=5: raise ValueError('Event/copy count mismatch')
if len(allocations)!=(4 if a.mode=="base" else 3): raise ValueError('Allocation count mismatch')
if len(launches)!=(18 if a.mode=="base" else 9): raise ValueError('Launch count mismatch')
if not all(r[1]<events[0][0] for r in allocations): raise ValueError('Allocation enters sampling interval')
if not all(r[1]<events[0][0] or r[0]>events[-1][1] for r in copies): raise ValueError('Copy enters sampling interval')
kernel_counts=dict(db.execute("SELECT s.value,count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id GROUP BY s.value"))
expected_kernels={'add_bias':9,'relu':9} if a.mode=='base' else {'bias_relu':9}
if kernel_counts!=expected_kernels: raise ValueError('Executed GPU kernel count/name mismatch: '+repr(kernel_counts))
result=dict(mode=a.mode,cuda_malloc_calls=len(allocations),event_record_calls=len(events),
            cuda_launch_calls=len(launches),executed_kernel_counts=kernel_counts,
            allocations_before_first_event=True,copies_outside_event_span=True)
a.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result))
