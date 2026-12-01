"""Summarize fresh-process contrasts without pooling away process variation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
from round2_analysis import load_probe


def analyze(run):
    plan=json.loads((run/'plan.json').read_text(encoding='utf-8'))
    groups=defaultdict(list)
    precision=[]
    profiles=[]
    issues=[]
    expected={}
    for job in plan['jobs']:
        key=(job['case'],job['mode'],job['warmup'])
        if job['mode'] in ['eager','graph']:
            expected.setdefault(key,set()).add(job['repetition'])
        folder=run/job['directory']
        if job.get('returncode')!=0:
            issues.append({'job':job['directory'],'issue':'failed or not executed'})
            continue
        meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        if meta['status']!='completed' or meta['args']['mode']!=job['mode'] or meta['args']['warmup']!=job['warmup']:
            raise ValueError('Job/metadata mismatch: '+job['directory'])
        if job['mode'] in ['eager','graph']:
            result=load_probe(folder)
            if result['event_exceeds_wall_by_0_1ms']:
                issues.append({'job':job['directory'],'issue':'cross-clock anomaly'})
            groups[key].append({'repetition':job['repetition'],**result})
        elif job['mode']=='precision':
            precision.append({'case':job['case'],**json.loads((folder/'precision.json').read_text())})
        elif job['mode']=='profile':
            profiles.append({'case':job['case'],**json.loads((folder/'gaps.json').read_text())})
    aggregates=[]
    for (case,mode,warmup),items in sorted(groups.items()):
        reps={x['repetition'] for x in items}
        if reps!=expected[(case,mode,warmup)]:
            issues.append({'case':case,'mode':mode,'issue':'missing repetition'})
        p50=[x['gpu_p50_ms'] for x in items]
        aggregates.append({'case':case,'mode':mode,'warmup':warmup,'processes':len(items),
                           'total_samples':sum(x['samples'] for x in items),
                           'median_of_process_p50_ms':statistics.median(p50),
                           'min_process_p50_ms':min(p50),'max_process_p50_ms':max(p50),
                           'p50_range_over_median':(max(p50)-min(p50))/statistics.median(p50),
                           'process_summaries':items})
    return {'status':'review_required' if issues or plan['status']!='completed' else 'completed',
            'source_commit':plan['source_commit'],'gpu_requirement':plan['gpu_requirement'],
            'timing':aggregates,'precision':precision,'profiles':profiles,'issues':issues,
            'interpretation':'Process medians are not pooled. Graph replay is a submission-path diagnostic. '
                             'No causal assignment, candidate speedup, or statistical significance is asserted.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=analyze(a.run)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'timing_groups':len(result['timing']),
                      'precision_groups':len(result['precision']),'profile_groups':len(result['profiles']),
                      'issues':len(result['issues'])}))
