"""Record a fresh revision run without replacing the initial week-three data."""
import csv
import argparse
import datetime
import hashlib
import importlib.util
import io
import json
import platform
import random
import subprocess
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/week03/graph-index-validation-20261213'
sys.path.insert(0,str(ROOT/'coursework/week03'))
from graph_pass import rewrite
import test_week03


def run(command,log):
    result=subprocess.run([sys.executable,'-X','utf8',*command],cwd=ROOT,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
    (OUT/log).write_text(result.stdout,encoding='utf-8',newline='\n')
    if result.returncode:raise RuntimeError(f'{log}: {result.returncode}')
    return {'command':['${PYTHON}',*command],'log':log,'exit_code':result.returncode}


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='new directory; existing data are never overwritten')
    args=parser.parse_args()
    OUT=args.out.resolve()
    if OUT.exists():parser.error('--out must not already exist')
    OUT.mkdir(parents=True)
    commands=[]
    commands.append(run(['coursework/week03/graph_pass.py','coursework/输入/图样例.json',
        str(OUT/'rewritten-graphs.json'),'--audit',str(OUT/'graph-audit.json')],'graph-pass.log'))
    commands.append(run(['coursework/工具/lab.py','graph',str(OUT/'rewritten-graphs.json')],'original-lab.log'))
    commands.append(run(['coursework/week03/precision.py','--shapes','coursework/输入/形状.csv',
        '--out',str(OUT)],'precision-run.log'))
    commands.append(run(['-m','unittest','discover','-s','coursework/week03','-p','test_week03.py','-v'],'tests.log'))
    commands.append(run(['coursework/week03/verify_results.py',str(OUT)],'independent-recalculation.json'))
    baseline=ROOT/'reports/week03/graph-index-validation-20261213/legacy-graph-pass.py'
    spec=importlib.util.spec_from_file_location('legacy_rewrite',baseline)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    # Demonstrate that the new regressions actually expose the original defects.
    test_week03.rewrite=old.rewrite
    suite=unittest.TestSuite(test_week03.GraphTests(name) for name in [
        'test_result_mutation_does_not_change_original',
        'test_original_mutation_does_not_change_result',
        'test_source_node_visits_have_linear_bound'])
    stream=io.StringIO();legacy_result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUT/'legacy-regression-failures.log').write_text(stream.getvalue(),encoding='utf-8',newline='\n')
    test_week03.rewrite=rewrite
    assert len(legacy_result.failures)==3 and not legacy_result.errors
    rng=random.Random(20261213);compared=0
    for trial in range(64):
        nodes=[];outputs=[]
        for i in range(20):
            t,y=f't{i}',f'y{i}';kind=rng.randrange(7)
            nodes.append([t,'Add',*(['b','x'] if kind==3 else ['x','b'])])
            if kind==4:outputs.append('x');continue
            if kind in [5,6]:
                nodes.append([f'u{i}','Add',t,t if kind==6 else 'b'])
                nodes.append([y,'Relu',f'u{i}'])
            else:nodes.append([y,'Relu',t])
            outputs.append(y)
            if kind==1:
                nodes.append([f'z{i}','Relu',t]);outputs.append(f'z{i}')
            if kind==2:outputs.append(t)
        graph={'id':f'seeded-{trial}','nodes':nodes,'outputs':outputs}
        changed,audit=rewrite(graph);assert (changed,audit)==old.rewrite(graph)
        for shift in [-17,0,11]:
            x=[((i*7+shift)%31-15)/8 for i in range(18)]
            assert test_week03.lab.evaluate(graph,x,[-.25,0,.5])==test_week03.lab.evaluate(changed,x,[-.25,0,.5])
            compared+=1
        assert rewrite(changed)[0]==changed and rewrite(changed)[1]['fusions']==0
    initial=ROOT/'reports/week03/local-validation-20261212'
    assert list(csv.DictReader((OUT/'precision.csv').open(encoding='utf-8')))==list(csv.DictReader((initial/'precision.csv').open(encoding='utf-8')))
    for name in ['rewritten-graphs.json','graph-audit.json','error-diagnostics.json']:
        assert json.loads((OUT/name).read_text(encoding='utf-8'))==json.loads((initial/name).read_text(encoding='utf-8'))
    checks={'status':'passed','unit_tests':15,'legacy_defect_regressions_fail_as_expected':3,
            'seeded_graphs_old_new_exact_structure_and_audit':64,'seeded_visible_output_comparisons':compared,
            'precision_rows_identical_to_original':12,'original_graphs_audits_diagnostics_identical':True}
    (OUT/'regression-check.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8',newline='\n')
    commands.append(run(['coursework/week03/benchmark_graph_pass.py','--baseline',str(baseline),'--out',str(OUT)],'benchmark-run.log'))
    timing=list(csv.DictReader((OUT/'pass-timing.csv').open(encoding='utf-8')))
    summary=json.loads((OUT/'pass-scaling.json').read_text(encoding='utf-8'))
    import statistics
    assert len(timing)==180
    for s in summary['summary']:
        for mode in ['legacy','indexed']:
            per_process=[]
            for process in range(5):
                samples=[int(r['elapsed_ns'])/1e6 for r in timing if
                    (r['family'],int(r['pairs']),r['mode'],int(r['process']))==(s['family'],s['pairs'],mode,process)]
                assert len(samples)==3 and all(x>0 for x in samples)
                per_process.append(statistics.median(samples))
            assert per_process==s[mode+'_process_p50_ms']
            assert statistics.median(per_process)==s[mode+'_median_ms']
    for c in summary['work_counts']:
        assert c['source_node_visits']==(4*c['nodes'] if c['mode']=='indexed' else c['nodes']*(c['pairs']+5))
        if c['mode']=='indexed':assert c['output_membership_comparisons']==0
    sources=list((ROOT/'coursework/week03').glob('*.py'))+[ROOT/'coursework/输入/图样例.json',ROOT/'coursework/输入/形状.csv',ROOT/'coursework/核对基准/边界.csv',ROOT/'coursework/工具/lab.py',Path(__file__),baseline]
    meta={'executed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'baseline_commit':'e3f1bdcd27291589849e2673fdb64b98118fac07','python':sys.version,'platform':platform.platform(),
          'scope':'Current client CPU; desktop background load not isolated; no new GPU measurements.',
          'commands':commands,'timing_recalculation':'180 rows, six groups, five process medians each verified',
          'sources':[{'path':p.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources]}
    (OUT/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(checks));print('timing rows and work counts checked: 180')


if __name__=='__main__':main()
