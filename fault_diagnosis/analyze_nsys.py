"""Summarize an Nsight Systems SQLite export without exporting host/environment tables."""
import argparse
import sqlite3
from pathlib import Path

from .data_audit import write_json


def analyze(path):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True) as db:
        db.row_factory=sqlite3.Row
        kernels=list(db.execute('SELECT start,end,correlationId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL'))
        runtime={r['correlationId']:r for r in db.execute('SELECT correlationId,start,globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME')}
        ranges=list(db.execute("SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE text IN ('prefill','decode')"))
        names={r[0]:r[1] for r in db.execute('SELECT id,value FROM StringIds')}
        phases={}
        for name in ('prefill','decode'):
            spans=[r for r in ranges if r['text']==name]
            selected=[]
            for kernel in kernels:
                call=runtime.get(kernel['correlationId'])
                if call is not None and any(r['start']<=call['start']<=r['end'] and r['globalTid']==call['globalTid'] for r in spans):
                    selected.append(kernel)
            phases[name]=dict(nvtx_ranges=len(spans),cpu_range_ns=sum(r['end']-r['start'] for r in spans),
                kernel_count=len(selected),kernel_duration_sum_ns=sum(k['end']-k['start'] for k in selected))
        total=sum(k['end']-k['start'] for k in kernels)
        matrix=sum(k['end']-k['start'] for k in kernels if any(t in names[k['demangledName']].lower() for t in ('gemm','gemv')))
        return dict(kernel_count=len(kernels),kernel_duration_sum_ns=total,matrix_kernel_ns=matrix,
            matrix_fraction=matrix/total if total else None,
            memcpy_count=db.execute('SELECT count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY').fetchone()[0],phases=phases,
            note='Kernel durations are sums, not wall time; NVTX ranges are CPU launch scope. Correlate launch API to phases. Profiler overhead excluded from benchmark.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sqlite',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error('Output must be a new file')
    write_json(a.out,analyze(a.sqlite))


if __name__=='__main__':main()
