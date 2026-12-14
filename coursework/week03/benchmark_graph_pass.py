"""CPU pass-time comparison against an explicitly supplied frozen old source.

Subprocesses are the repetition unit. Timing includes validate, deepcopy,
index/scan, rewrite, and final validate; no JSON I/O or output checks inside it.
No device kernel or model latency is measured.
"""
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from graph_pass import rewrite


def graph(pairs, visible):
    nodes=[];outputs=[]
    for i in range(pairs):
        nodes.extend([[f't{i}','Add','x','b'],[f'y{i}','Relu',f't{i}']])
        outputs.append(f'y{i}')
        if visible:outputs.append(f't{i}')
    return {'id':'scale','nodes':nodes,'outputs':outputs}


class CountedNodes(list):
    def __init__(self,values):super().__init__(values);self.visits=0
    def __iter__(self):
        for node in super().__iter__():self.visits+=1;yield node
    def __deepcopy__(self,memo):return [copy.deepcopy(n,memo) for n in self]


class CountedOutputs(list):
    def __init__(self,values):super().__init__(values);self.comparisons=0
    def __contains__(self,value):
        for item in self:
            self.comparisons+=1
            if item==value:return True
        return False


def load_baseline(path):
    spec=importlib.util.spec_from_file_location('frozen_legacy_pass',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.rewrite


def worker(args):
    old=load_baseline(args.baseline); rows=[]
    for visible in [False,True]:
        for pairs in [128,512,2048]:
            g=graph(pairs,visible); reference=old(g)
            assert rewrite(g)==reference
            modes=[('legacy',old),('indexed',rewrite)]
            if args.worker%2:modes.reverse()
            for mode,fn in modes:
                fn(g)  # one untimed warmup, per prepared mode
                for trial in range(3):
                    start=time.perf_counter_ns();result=fn(g);ns=time.perf_counter_ns()-start
                    assert result==reference  # outside the timed interval
                    assert g==graph(pairs,visible)
                    rows.append({'process':args.worker,'family':'visible' if visible else 'fusable',
                                 'pairs':pairs,'nodes':len(g['nodes']),'mode':mode,'trial':trial,'elapsed_ns':ns})
    print(json.dumps(rows))


def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--out',type=Path);p.add_argument('--worker',type=int)
    a=p.parse_args()
    if a.worker is not None:worker(a);return
    if a.out is None:p.error('--out is required')
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for process in range(5):
        run=subprocess.run([sys.executable,__file__,'--baseline',str(a.baseline),'--worker',str(process)],
                           check=True,text=True,capture_output=True)
        rows.extend(json.loads(run.stdout))
    with (a.out/'pass-timing.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[];visits=[]
    old=load_baseline(a.baseline)
    for family,visible in [('fusable',False),('visible',True)]:
        for pairs in [128,512,2048]:
            item={'family':family,'pairs':pairs,'nodes':2*pairs}
            for mode,fn in [('legacy',old),('indexed',rewrite)]:
                medians=[statistics.median(r['elapsed_ns']/1e6 for r in rows if
                    (r['family'],r['pairs'],r['mode'],r['process'])==(family,pairs,mode,proc)) for proc in range(5)]
                item[mode+'_process_p50_ms']=medians
                item[mode+'_median_ms']=statistics.median(medians)
                g=graph(pairs,visible);g['nodes']=CountedNodes(g['nodes']);g['outputs']=CountedOutputs(g['outputs'])
                fn(g)
                visits.append({'family':family,'pairs':pairs,'nodes':2*pairs,'mode':mode,
                               'source_node_visits':g['nodes'].visits,
                               'output_membership_comparisons':g['outputs'].comparisons})
            summary.append(item)
    result={'python':sys.version,'platform':platform.platform(),'independent_processes':5,
            'raw_timing_rows':len(rows),'warmups_per_mode_shape':1,'samples_per_process_mode_shape':3,
            'order':'legacy/indexed in even processes; indexed/legacy in odd processes',
            'estimator':'median of 5 per-process medians; milliseconds',
            'scope':'whole Python rewrite call; synthetic graph; no GPU/model latency',
            'baseline_sha256':hashlib.sha256(a.baseline.read_bytes()).hexdigest(),
            'summary':summary,'work_counts':visits}
    (a.out/'pass-scaling.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
