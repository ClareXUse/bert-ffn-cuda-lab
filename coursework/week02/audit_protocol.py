"""Strict measurements and process-level paired summaries (standard library only)."""
import csv
import hashlib
import io
import json
import math
import random
import statistics
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SHAPES={'decode':(1,768),'prefill':(64,768),'long':(256,1024),'tail':(7,769)}

def quantile(values,p):
    if not values or not 0<p<=1 or any(not math.isfinite(v) for v in values):
        raise ValueError('invalid quantile input')
    return sorted(values)[math.ceil(len(values)*p)-1]

def validate_csv(text,kind,count):
    if kind not in ('cpu','gpu') or type(count) is not int or count<1:
        raise ValueError('invalid measurement kind/count')
    reader=csv.DictReader(io.StringIO(text))
    fields=['trial','us','max_abs'] if kind=='cpu' else ['trial','device_us','host_wall_us','process_max_abs']
    if reader.fieldnames!=fields: raise ValueError('CSV schema mismatch')
    rows=list(reader)
    if len(rows)!=count: raise ValueError('sample count mismatch')
    if any(set(r)!=set(fields) or any(r[f] is None for f in fields) for r in rows):
        raise ValueError('malformed CSV row')
    if [int(r['trial']) for r in rows]!=list(range(count)): raise ValueError('trial sequence mismatch')
    error_field=fields[-1]
    for row in rows:
        if set(row)!=set(fields) or any(row[f] is None for f in fields): raise ValueError('malformed CSV row')
        for field in fields[1:]:
            value=float(row[field])
            if not math.isfinite(value): raise ValueError('nonfinite '+field)
            if field==error_field:
                if not 0<=value<=1e-6: raise ValueError('correctness failure')
            elif value<=0: raise ValueError('nonpositive latency')
    if kind=='gpu' and len({r[error_field] for r in rows})!=1:
        raise ValueError('inconsistent process-level error')
    return rows

def validate_build(exe,receipt,root=ROOT):
    if hashlib.sha256(exe.read_bytes()).hexdigest()!=receipt['binary_sha256']:
        raise ValueError('executable differs from build receipt')
    digest=hashlib.sha256(json.dumps(receipt['sources'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if digest!=receipt['source_digest']: raise ValueError('source digest mismatch')
    for name,expected in receipt['sources'].items():
        data=(root/name).read_bytes()
        committed=subprocess.check_output(['git','show',receipt['source_commit']+':'+name],cwd=root)
        if data!=committed or hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError('source differs from compiled version: '+name)
    if receipt['kind']=='gpu':
        info=json.loads(subprocess.check_output([str(exe.resolve()),'--build-info'],text=True))
        if info!={'source_commit':receipt['source_commit'],'source_digest':digest}:
            raise ValueError('embedded build identity mismatch')

def plan(repeats,seed):
    if repeats<2 or repeats%2: raise ValueError('Use an even number of repeats for AB/BA balance')
    rng=random.Random(seed);tasks=[]
    for repeat in range(repeats):
        cases=list(SHAPES);rng.shuffle(cases)
        for case in cases:
            modes=('base','candidate') if repeat%2==0 else ('candidate','base')
            tasks.extend(dict(case=case,mode=mode,repeat=repeat) for mode in modes)
    return tasks

def validate_plan(tasks,repeats):
    if type(repeats) is not int or repeats<2 or repeats%2:
        raise ValueError('balanced design requires a positive even number of pairs')
    expected={(c,m,r) for c in SHAPES for m in ('base','candidate') for r in range(repeats)}
    actual=[(t['case'],t['mode'],t['repeat']) for t in tasks]
    if len(actual)!=len(expected) or set(actual)!=expected: raise ValueError('condition coverage mismatch')
    for i in range(0,len(tasks),2):
        a,b=tasks[i:i+2]
        if a['case']!=b['case'] or a['repeat']!=b['repeat']: raise ValueError('pair adjacency mismatch')
        modes=('base','candidate') if a['repeat']%2==0 else ('candidate','base')
        if (a['mode'],b['mode'])!=modes: raise ValueError('AB/BA ordering mismatch')

def validate_protocol(config):
    """Check the protocol actually implemented by the two benchmark programs."""
    kind=config.get('kind')
    if kind not in ('cpu','gpu'):raise ValueError('unknown measurement kind')
    if config.get('state')!='completed':raise ValueError('run incomplete')
    for key in ('warmup','samples','batch_ops','repeats','seed'):
        if type(config.get(key)) is not int:raise ValueError('integer protocol field required: '+key)
    expected=(10,50) if kind=='cpu' else (100,200)
    if (config['warmup'],config['samples'])!=expected:
        raise ValueError('warmup/sample metadata differs from the implemented audit protocol')
    if config['batch_ops'] not in ((1,) if kind=='cpu' else (1,64)):
        raise ValueError('invalid operation count for this benchmark')
    validate_plan(config['order'],config['repeats'])
    if config['order']!=plan(config['repeats'],config['seed']):
        raise ValueError('recorded seed does not reproduce the execution order')

def summarize_records(records,kind,repeats,seed):
    validate_plan([dict(case=r['case'],mode=r['mode'],repeat=r['repeat']) for r in records],repeats)
    clocks=['us'] if kind=='cpu' else ['device_us','host_wall_us']
    comparisons=[]
    for case in SHAPES:
        for clock in clocks:
            groups={m:[r for r in records if r['case']==case and r['mode']==m] for m in ('base','candidate')}
            keyed={m:{r['repeat']:r[clock+'_p50'] for r in group} for m,group in groups.items()}
            ratios=[keyed['base'][i]/keyed['candidate'][i] for i in range(repeats)]
            # Resample paired independent processes, never the within-process trials.
            logs=[math.log(v) for v in ratios];rng=random.Random(seed)
            boot=[math.exp(statistics.mean(rng.choices(logs,k=len(logs)))) for _ in range(10000)]
            row=dict(case=case,clock=clock,independent_pairs=repeats,
                     paired_geomean_speedup=math.exp(statistics.mean(logs)),
                     paired_bootstrap95_low=quantile(boot,.025),paired_bootstrap95_high=quantile(boot,.975),
                     paired_speedup_min=min(ratios),paired_speedup_max=max(ratios))
            for mode,group in groups.items():
                p50=[r[clock+'_p50'] for r in group]
                row[mode+'_p50_median']=statistics.median(p50)
                row[mode+'_p50_min']=min(p50);row[mode+'_p50_max']=max(p50)
                row[mode+'_p95_median']=statistics.median(r[clock+'_p95'] for r in group)
            comparisons.append(row)
    return comparisons
