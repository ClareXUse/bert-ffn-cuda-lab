"""Validate additive isolation decisions; never split existing groups or label cases."""
from .data_audit import digest


def validated_merges(review, snapshots, scan):
    if review.get('pair_decisions_complete') is not True or review.get('training_approved') is not False:
        raise ValueError('Incomplete relation review or unauthorized training approval')
    rows = {r['id']:r for r in snapshots}
    expected = {tuple(sorted((p['a'],p['b']))) for p in scan['pairs']}
    observed = set()
    justified = set()
    for pair in review['pairs']:
        key = tuple(sorted((pair['a'],pair['b'])))
        if key in observed or key not in expected:
            raise ValueError('Duplicate or unregistered pair')
        observed.add(key)
        if pair['decision'] not in {'merge_for_isolation','no_additional_merge'} or not pair.get('finding'):
            raise ValueError('Missing pair decision and evidence explanation')
        if {v['id'] for v in pair['views']} != set(key) or len(pair['views']) != 2:
            raise ValueError('Both comparison views required')
        for view in pair['views']:
            text=rows[view['id']]['body']
            if view['body_sha256'] != digest(text.encode()):
                raise ValueError('Stale comparison input')
            if not 0 <= view['start'] < view['end'] <= len(text):
                raise ValueError('Invalid comparison span')
            if digest(text[view['start']:view['end']].encode()) != view['view_sha256']:
                raise ValueError('Comparison span mismatch')
        if pair['decision']=='merge_for_isolation':justified.add(key)
    if observed != expected:
        raise ValueError('Not all registered pairs were reviewed')
    for group in review['hardware_groups']:
        members=group['members']
        if group['decision']!='merge_for_isolation' or len(set(members))!=len(members) or len(members)<2:
            raise ValueError('Invalid conservative hardware group')
        if not group.get('finding') or not group.get('reporter_sha256'):
            raise ValueError('Hardware proxy evidence missing')
        justified.update(tuple(sorted((members[0],key))) for key in members[1:])
    declared={tuple(sorted(pair)) for pair in review['manual_merge_pairs']}
    if declared != justified or len(declared)!=len(review['manual_merge_pairs']):
        raise ValueError('Merge edges lack review support or are duplicated')
    for pair in declared:
        for key in pair:
            if key not in rows or review['bound_inputs'].get(key)!=digest(rows[key]['body'].encode()):
                raise ValueError('Stale or missing merge input')
    return sorted(declared)
