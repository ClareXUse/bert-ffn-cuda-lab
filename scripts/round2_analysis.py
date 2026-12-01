"""Statistics for independent-process timing and trace diagnostics."""
import csv
import json
import math
from pathlib import Path
try:
    from .summarize import percentile
except ImportError:
    from summarize import percentile


def timing_summary(rows):
    if not rows or sorted(int(r['trial']) for r in rows) != list(range(len(rows))):
        raise ValueError('Need one contiguous set of distinct trial IDs')
    gpu = [float(r['gpu_ms']) for r in rows]
    wall = [float(r['wall_ms']) for r in rows]
    if any(not math.isfinite(v) or v <= 0 for v in gpu + wall):
        raise ValueError('Non-positive or non-finite timing')
    gaps = [w-g for w,g in zip(wall,gpu)]
    p50 = percentile(gpu,.5)
    return {'samples':len(rows),'gpu_p50_ms':p50,'gpu_p95_ms':percentile(gpu,.95),
            'gpu_min_ms':min(gpu),'gpu_max_ms':max(gpu),
            'wall_p50_ms':percentile(wall,.5),'wall_p95_ms':percentile(wall,.95),
            # Clock differences are signed, unlike latency. Keep anomalies visible.
            'paired_wall_minus_event_p50_ms':sorted(gaps)[math.ceil(len(gaps)*.5)-1],
            'p95_over_p50':percentile(gpu,.95)/p50,
            'event_exceeds_wall_by_0_1ms':sum(g>w+.1 for g,w in zip(gpu,wall))}


def trace_gaps(trace):
    events=[e for e in trace.get('traceEvents',[]) if 'kernel' in str(e.get('cat','')).lower()
            and e.get('ph')=='X' and 'ts' in e and 'dur' in e]
    if not events:
        raise ValueError('No CUDA kernel intervals')
    devices={e.get('args',{}).get('device') for e in events}
    if len(devices)>1:
        raise ValueError('Single-device analysis only')
    intervals=sorted((float(e['ts']),float(e['ts'])+float(e['dur'])) for e in events)
    start,end=intervals[0]
    busy=0.; gaps=[]
    for a,b in intervals[1:]:
        if a>end:
            busy += end-start
            gaps.append(a-end)
            start,end=a,b
        else:
            end=max(end,b)
    busy += end-start
    span=max(b for a,b in intervals)-intervals[0][0]
    return {'kernel_events':len(events),'kernel_span_us':span,'kernel_union_us':busy,
            'gaps_within_kernel_span_us':span-busy,
            'largest_gaps_us':sorted(gaps,reverse=True)[:10],
            'note':'Union of kernel intervals on one device; not total GPU utilization. '
                   'Gaps can include between-call intervals and other activity; no cause is inferred.'}


def load_probe(path):
    path=Path(path)
    meta=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
    if meta['status']!='completed':
        raise ValueError('Incomplete probe')
    with (path/'raw.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=meta['args']['samples']:
        raise ValueError('Sample count mismatch')
    return timing_summary(rows)
