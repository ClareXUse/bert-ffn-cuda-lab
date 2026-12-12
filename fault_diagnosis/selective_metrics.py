"""Tie-aware selective prediction; no answer is never reported as zero risk."""
import math


def checked_records(records):
    records=list(records)
    if not records:
        raise ValueError('At least one record required')
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('Duplicate case id')
    for r in records:
        if type(r['correct']) is not bool or type(r.get('eligible',True)) is not bool:
            raise ValueError('Correctness and eligibility must be explicit booleans')
        if not math.isfinite(r['score']):
            raise ValueError('Scores must be finite')
    return records


def operating_point(records, threshold):
    rows=checked_records(records)
    if not math.isfinite(threshold):
        raise ValueError('Threshold must be finite')
    accepted=[r for r in rows if r.get('eligible',True) and r['score']>=threshold]
    errors=sum(not r['correct'] for r in accepted)
    return dict(n=len(rows),accepted=len(accepted),errors=errors,coverage=len(accepted)/len(rows),
                selective_risk=errors/len(accepted) if accepted else None)


def risk_coverage(records):
    rows=checked_records(records)
    eligible=sorted((r for r in rows if r.get('eligible',True)),key=lambda r:-r['score'])
    points=[dict(threshold=None,accepted=0,errors=0,coverage=0.0,selective_risk=None)]
    accepted=errors=0;area=0.0;offset=0
    while offset<len(eligible):
        score=eligible[offset]['score'];end=offset+1
        while end<len(eligible) and eligible[end]['score']==score:end+=1
        group=eligible[offset:end];m=len(group);e=sum(not r['correct'] for r in group)
        # Expected prefix risk under uniform random ordering within a score tie.
        # Ground truth is used to measure errors, never to order tied examples.
        area+=sum((errors+j*e/m)/(accepted+j) for j in range(1,m+1))
        accepted+=m;errors+=e
        points.append(dict(threshold=score,accepted=accepted,errors=errors,
                           coverage=accepted/len(rows),selective_risk=errors/accepted))
        offset=end
    return dict(n=len(rows),candidate_count=len(eligible),maximum_coverage=len(eligible)/len(rows),
                attainable_threshold_points=points,
                aurc_candidate_normalized=area/len(eligible) if eligible else None,
                aurc_definition='Expected prefix-risk mean over eligible candidates; uniform random tie order. Compare at matched coverage; native abstentions reduce maximum coverage.')


def rejection_metrics(records):
    """Unknown/nonfailure references are separate from candidate correctness."""
    rows=list(records)
    if not rows:raise ValueError('At least one record required')
    for r in rows:
        if type(r['should_abstain']) is not bool or type(r['abstained']) is not bool:
            raise ValueError('Explicit abstention booleans required')
    tp=sum(r['should_abstain'] and r['abstained'] for r in rows)
    fp=sum(not r['should_abstain'] and r['abstained'] for r in rows)
    fn=sum(r['should_abstain'] and not r['abstained'] for r in rows)
    known=sum(not r['should_abstain'] for r in rows)
    return dict(n=len(rows),abstention_precision=tp/(tp+fp) if tp+fp else None,
                abstention_recall=tp/(tp+fn) if tp+fn else None,
                known_false_rejection_rate=fp/known if known else None,
                coverage=sum(not r['abstained'] for r in rows)/len(rows),
                counts=dict(true_rejection=tp,false_rejection=fp,missed_rejection=fn,known=known))


def calibrate_fixed_grid(records, thresholds, target_risk=.1, alpha=.05):
    """Explore a preregistered grid on independent one-case-per-group calibration data.

    Simultaneous one-sided Clopper-Pearson bounds use Bonferroni over the fixed
    grid. Their distributional interpretation requires IID calibration/deployment
    groups and a model/grid fixed before calibration. Cross-engine shifts invalidate
    that interpretation; this function does not certify production safety.
    """
    from scipy.stats import beta
    rows=checked_records(records);grid=list(thresholds)
    if not 0<target_risk<1 or not 0<alpha<1:
        raise ValueError('Risk and alpha must lie inside (0,1)')
    if not grid or len(grid)!=len(set(grid)) or any(not math.isfinite(t) for t in grid):
        raise ValueError('Provide a unique finite preregistered threshold grid')
    if any(r.get('split')!='calibration' or not r.get('group') for r in rows):
        raise ValueError('Only explicitly independent calibration records allowed')
    if len({r['group'] for r in rows})!=len(rows):
        raise ValueError('Binomial calibration requires one record per independent group')
    points=[]
    for threshold in sorted(grid):
        point=operating_point(rows,threshold);n=point['accepted'];e=point['errors']
        upper=None if not n else 1.0 if e==n else float(beta.ppf(1-alpha/len(grid),e+1,n-e))
        points.append(dict(threshold=threshold,**point,risk_upper=upper,
                           qualifies=upper is not None and upper<=target_risk))
    passing=[p for p in points if p['qualifies']]
    chosen=max(passing,key=lambda p:(p['accepted'],p['threshold'])) if passing else None
    return dict(status='threshold_selected' if chosen else 'no_supported_operating_point',selected=chosen,
                target_risk=target_risk,alpha=alpha,grid_size=len(grid),points=points,
                required_assumptions='Model/grid fixed before calibration; independent representative groups. No guarantee under dataset shift.')
