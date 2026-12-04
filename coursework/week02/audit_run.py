"""Balanced repeated CPU/GPU measurements with immutable evidence and provenance."""
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import zipfile
from datetime import datetime,timezone
from pathlib import Path
from audit_protocol import SHAPES,plan,quantile,validate_build,validate_csv,validate_plan,validate_protocol,summarize_records

def dump(path,value): path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def gpu_snapshot():
    # Strip application paths. C+G processes remain possible GPU competitors.
    raw=subprocess.check_output(['nvidia-smi'],text=True)
    processes=[]
    for line in raw.splitlines():
        match=re.match(r'\|\s+\d+\s+N/A\s+N/A\s+(\d+)\s+(C\+G|C|G)\s+(.*?)\s+(?:N/A|\d+MiB)\s*\|',line)
        if match:
            pid,kind,name=match.groups()
            processes.append(dict(pid=int(pid),type=kind,name=name.replace('\\','/').split('/')[-1]))
    if not processes: raise RuntimeError('Could not parse GPU process inventory; inspect manually')
    compute=[p for p in processes if p['type']=='C' or re.search(r'python|ollama|llama|embedding|comfy',p['name'],re.I)]
    state=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,temperature.gpu,utilization.gpu,memory.used,power.draw','--format=csv'],text=True)
    return dict(time_utc=datetime.now(timezone.utc).isoformat(),processes=processes,
                suspected_compute_processes=compute,gpu=list(csv.DictReader(state.splitlines())),
                limitation='Snapshots cannot establish exclusivity. WDDM display/C+G activity remains.')

def check_table(path,expected):
    """Check every derived cell without rewriting the submitted table."""
    with path.open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=list(expected[0]):raise ValueError('summary schema mismatch: '+path.name)
        actual=list(reader)
    if len(actual)!=len(expected):raise ValueError('summary row count mismatch: '+path.name)
    for index,(got,want) in enumerate(zip(actual,expected)):
        if set(got)!=set(want):raise ValueError('malformed summary row: '+path.name)
        for key,value in want.items():
            if isinstance(value,float):
                try: number=float(got[key])
                except (TypeError,ValueError):raise ValueError(f'invalid summary number: {path.name}:{index}:{key}')
                # Allow insignificant floating-point differences between Python versions.
                agrees=math.isfinite(number) and math.isclose(number,value,rel_tol=1e-12,abs_tol=1e-12)
            else:agrees=got[key]==str(value)
            if not agrees:raise ValueError(f'summary differs from raw data: {path.name}:{index}:{key}')

def summarize(directory,check=False):
    config=json.loads((directory/'protocol.json').read_text(encoding='utf-8'))
    validate_protocol(config)
    build=json.loads((directory/'build-receipt.json').read_text(encoding='utf-8'))
    if any(config[k]!=build[k] for k in ('kind','source_commit','binary_sha256')):raise ValueError('build/protocol mismatch')
    validate_plan(config['order'],config['repeats'])
    records=[]
    archive=directory/'raw-processes.zip'
    if archive.exists():
        from package_audit import verify
        verify(directory)
    def read_raw(name):
        if archive.exists():
            with zipfile.ZipFile(archive) as z:return z.read(name)
        return (directory/name).read_bytes()
    for index,task in enumerate(config['order']):
        stem=f"{index:03}-{task['case']}-{task['mode']}-p{task['repeat']}"
        raw=read_raw(stem+'.csv')
        rows=validate_csv(raw.decode('utf-8'),config['kind'],config['samples'])
        receipt=json.loads(read_raw(stem+'.json').decode('utf-8'))
        if receipt['exit_code']!=0 or receipt['csv_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('process receipt mismatch')
        expected=[build['binary'],task['mode'],*map(str,SHAPES[task['case']])]
        if config['kind']=='gpu':expected.extend([str(config['warmup']),str(config['samples']),str(config['batch_ops'])])
        if receipt['command']!=expected:raise ValueError('process command does not match the planned condition')
        if config['kind']=='gpu':
            errors=[receipt['before_max_abs'],receipt['after_max_abs']]
            if receipt.get('correctness_checks')!=2 or any(not math.isfinite(v) or not 0<=v<=1e-6 for v in errors):
                raise ValueError('invalid process correctness checks')
            if any(float(r['process_max_abs'])!=max(errors) for r in rows):raise ValueError('CSV/process correctness mismatch')
        error='max_abs' if config['kind']=='cpu' else 'process_max_abs'
        record=dict(**task,samples=len(rows),batch_ops=config['batch_ops'],max_abs=max(float(r[error]) for r in rows))
        for field in (['us'] if config['kind']=='cpu' else ['device_us','host_wall_us']):
            times=[float(r[field])/config['batch_ops'] for r in rows]
            record[field+'_p50']=quantile(times,.5);record[field+'_p95']=quantile(times,.95)
        records.append(record)
    comparisons=summarize_records(records,config['kind'],config['repeats'],config['seed'])
    operation=check_table if check else write_csv
    operation(directory/'process-summary.csv',records)
    operation(directory/'comparison.csv',comparisons)
    print(f"{'Read-only recheck' if check else 'Summarized'}: {len(records)} independent processes ({config['repeats']} pairs per shape)")

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    run=sub.add_parser('run');run.add_argument('exe',type=Path);run.add_argument('receipt',type=Path);run.add_argument('out',type=Path)
    run.add_argument('--repeats',type=int,default=10);run.add_argument('--batch-ops',type=int,choices=(1,64),default=1)
    summ=sub.add_parser('summarize');summ.add_argument('out',type=Path);summ.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.action=='summarize':return summarize(a.out,check=a.check)
    receipt=json.loads(a.receipt.read_text(encoding='utf-8'));kind=receipt['kind']
    if kind not in ('cpu','gpu'):raise ValueError('benchmark receipt required')
    if kind=='cpu' and a.batch_ops!=1:raise ValueError('instructor CPU protocol is unbatched')
    validate_build(a.exe,receipt)
    order=plan(a.repeats,20261204);validate_plan(order,a.repeats)
    a.out.mkdir(parents=True,exist_ok=False)
    dump(a.out/'build-receipt.json',receipt)
    config=dict(state='running',kind=kind,seed=20261204,repeats=a.repeats,order=order,
                samples=50 if kind=='cpu' else 200,warmup=10 if kind=='cpu' else 100,batch_ops=a.batch_ops,
                source_commit=receipt['source_commit'],binary_sha256=receipt['binary_sha256'],
                start_utc=datetime.now(timezone.utc).isoformat(),
                correctness_scope='CPU checks every sample; GPU compares before and after each process, separately from latency samples',
                batch_scope='batch=1 isolated operation; batch=64 amortized repeated same-buffer operations, not isolated latency')
    dump(a.out/'protocol.json',config)
    try:
        for index,task in enumerate(order):
            stem=f"{index:03}-{task['case']}-{task['mode']}-p{task['repeat']}"
            if kind=='gpu':
                state=gpu_snapshot();dump(a.out/(stem+'.device.json'),state)
                if state['suspected_compute_processes']:raise RuntimeError('Other compute workload observed; stopped without terminating it')
            cmd=[str(a.exe.resolve()),task['mode'],*map(str,SHAPES[task['case']])]
            if kind=='gpu':cmd.extend(['100','200',str(a.batch_ops)])
            started=datetime.now(timezone.utc).isoformat()
            result=subprocess.run(cmd,capture_output=True)
            (a.out/(stem+'.csv')).write_bytes(result.stdout);(a.out/(stem+'.log')).write_bytes(result.stderr)
            detail=dict(command=[a.exe.name,*cmd[1:]],exit_code=result.returncode,start_utc=started,
                        end_utc=datetime.now(timezone.utc).isoformat(),csv_sha256=hashlib.sha256(result.stdout).hexdigest())
            dump(a.out/(stem+'.json'),detail)
            result.check_returncode();validate_csv(result.stdout.decode(),kind,config['samples'])
            if kind=='gpu':
                if b'device=NVIDIA GeForce RTX 3090 ' not in result.stderr:
                    raise ValueError('This protocol requires RTX 3090')
                match=re.search(rb'verification_before_max_abs=(\S+) verification_after_max_abs=(\S+) verification_checks=2 batch_ops=(\d+)',result.stderr)
                if not match or int(match[3])!=a.batch_ops:raise ValueError('GPU verification metadata missing')
                errors=[float(match[1]),float(match[2])]
                if any(not math.isfinite(v) or not 0<=v<=1e-6 for v in errors):raise ValueError('GPU verification failed')
                detail['correctness_checks']=2;detail['before_max_abs']=errors[0];detail['after_max_abs']=errors[1];dump(a.out/(stem+'.json'),detail)
            print(stem,flush=True)
        config['state']='completed';config['end_utc']=datetime.now(timezone.utc).isoformat()
    except Exception as error:
        config['state']='failed';config['error']=str(error);raise
    finally:dump(a.out/'protocol.json',config)
    summarize(a.out)

if __name__=='__main__':main()
