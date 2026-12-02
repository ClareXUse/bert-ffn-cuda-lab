"""Sequential, randomized fresh-process experiments. Never overwrites a run."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from round2_analysis import load_probe
from timing_protocol import CASES as CONTROLLED_CASES, PROTOCOL

CASES={
    'encoder-b1-s512':('encoder',1,512,'float32'),
    'encoder-b8-s32':('encoder',8,32,'float32'),
    'ffn-b8-s512':('ffn',8,512,'float32'),
    'ffn-b1-s128':('ffn',1,128,'float32'),
    'encoder-b1-s128-fp16':('encoder',1,128,'float16'),
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--local-files-only',action='store_true')
    p.add_argument('--require-gpu-name',required=True)
    p.add_argument('--cases',nargs='+',choices=CASES)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--samples',type=int,default=200)
    p.add_argument('--warmups',type=int,nargs='+')
    p.add_argument('--controlled-timing',action='store_true',help='Run the fixed P00 retest matrix')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--skip-profile',action='store_true')
    p.add_argument('--skip-precision',action='store_true')
    p.add_argument('--idle-threshold',type=float,default=20.)
    p.add_argument('--allow-busy',action='store_true',help='Explicitly label this as a background-load diagnostic')
    a=p.parse_args()
    if a.controlled_timing and (a.cases or a.warmups or a.allow_busy or
                                a.samples != 200 or a.repeats != 3 or a.idle_threshold != 20):
        p.error('P00 uses the fixed retest matrix and idle gate')
    a.cases = a.cases or list(CONTROLLED_CASES if a.controlled_timing else CASES)
    a.warmups = a.warmups or ([100] if a.controlled_timing else [10,100])
    if min([a.repeats,a.samples]+a.warmups)<1 or not 0<=a.idle_threshold<=100:p.error('Invalid counts or idle threshold')
    if len(set(a.cases))!=len(a.cases) or len(set(a.warmups))!=len(a.warmups):p.error('No duplicate cases or warmups')
    if a.out.exists() and any(a.out.iterdir()):p.error('Choose a new run directory')
    a.out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    jobs=[]
    for case in a.cases:
        for repetition in range(a.repeats):
            for warmup in a.warmups:
                jobs.append(dict(case=case,mode='eager',warmup=warmup,repetition=repetition))
            jobs.append(dict(case=case,mode='graph',warmup=max(a.warmups),repetition=repetition))
    rng = random.Random(2026)
    if a.controlled_timing:
        ordered = []
        for repetition in range(a.repeats):
            block = [job for job in jobs if job['repetition'] == repetition]
            rng.shuffle(block)
            ordered.extend(block)
        jobs = ordered
    else:
        rng.shuffle(jobs)
        for case in a.cases:
            if not a.skip_precision:jobs.append(dict(case=case,mode='precision',warmup=max(a.warmups),repetition=0))
            if not a.skip_profile:jobs.append(dict(case=case,mode='profile',warmup=max(a.warmups),repetition=0))
    for i,job in enumerate(jobs):job['directory']=f'{i:03d}-{job["case"]}-{job["mode"]}-w{job["warmup"]}-p{job["repetition"]}'
    plan={'status':'running','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
          'gpu_requirement':a.require_gpu_name,'samples':a.samples,'repeats':a.repeats,'seed':2026,'jobs':jobs,
          'allow_busy':a.allow_busy,'idle_threshold_percent':a.idle_threshold,
          'started_unix':time.time(),'note':'Each job is a new process; jobs run serially. Profile/correctness are separate.'}
    if a.controlled_timing:
        plan['timing_protocol'] = PROTOCOL
    def save():
        (a.out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    save()
    observations=[]
    try:
        for _ in range(3):
            result=subprocess.run(['nvidia-smi','-i','0','--query-gpu=name,utilization.gpu,memory.used',
                                   '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15,check=True)
            name,util,memory=next(csv.reader(result.stdout.splitlines(),skipinitialspace=True))
            if a.require_gpu_name.lower() not in name.lower():raise ValueError('Unexpected GPU')
            observations.append({'unix':time.time(),'gpu':name,'utilization_percent':float(util),
                                 'memory_used_mib':float(memory)})
            time.sleep(1)
    except (OSError,subprocess.SubprocessError,ValueError,StopIteration) as exc:
        plan.update(status='not_started_preflight_unavailable',preflight=observations,preflight_error=str(exc))
        save()
        raise SystemExit('Preflight unavailable; no GPU experiment launched. See plan.json.')
    plan['preflight']=observations
    if max(x['utilization_percent'] for x in observations)>a.idle_threshold and not a.allow_busy:
        plan['status']='not_started_gpu_busy'
        save()
        raise SystemExit('GPU busy; no experiment launched. Preserve this run directory and retry later with a new run ID.')
    save()
    telemetry=None
    try:
        # One-second observations are coarse context, not per-kernel causal evidence.
        telemetry_file=(a.out/'gpu-telemetry.csv').open('w',encoding='utf-8')
        try:
            telemetry=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,name,pstate,temperature.gpu,power.draw,utilization.gpu,clocks.sm,clocks.mem',
                                        '--format=csv','--loop=1'],stdout=telemetry_file,stderr=subprocess.DEVNULL)
        except OSError:
            plan['telemetry_note']='nvidia-smi unavailable; environment snapshots retained'
        for index,job in enumerate(jobs):
            scope,batch,seq,dtype=CASES[job['case']]
            folder=a.out/job['directory']
            cmd=[sys.executable,str(root/'scripts/round2_probe.py'),'--model',a.model,
                 '--require-gpu-name',a.require_gpu_name,'--mode',job['mode'],'--scope',scope,
                 '--batch',str(batch),'--sequence',str(seq),'--dtype',dtype,
                 '--samples',str(a.samples),'--warmup',str(job['warmup']),'--out',str(folder)]
            if a.local_files_only:cmd.append('--local-files-only')
            if a.controlled_timing:cmd.append('--controlled-timing')
            job['command']=cmd
            job['started_unix']=time.time()
            print(f'[{index+1}/{len(jobs)}] {job["directory"]}',flush=True)
            # Preserve stderr and failed output; continue so one unsupported graph does not hide other evidence.
            with (a.out/(job['directory']+'.log')).open('w',encoding='utf-8') as log:
                result=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT)
            job['returncode']=result.returncode
            job['finished_unix']=time.time()
            if not result.returncode and job['mode'] in ['eager','graph']:
                job['summary']=load_probe(folder)
            save()
        plan['status']='completed' if all(j.get('returncode')==0 for j in jobs) else 'needs_review'
        plan['finished_unix']=time.time()
        save()
        print(json.dumps({'status':plan['status'],'jobs':len(jobs),'failed':sum(j.get('returncode')!=0 for j in jobs)}),flush=True)
    finally:
        if telemetry is not None:
            telemetry.terminate()
            try:telemetry.wait(timeout=5)
            except subprocess.TimeoutExpired:
                telemetry.kill()
                telemetry.wait(timeout=5)
        telemetry_file.close()
    if plan['status']!='completed':raise SystemExit(1)


if __name__=='__main__':main()
